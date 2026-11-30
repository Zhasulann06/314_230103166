"""OpenMP parallel programming lab, run locally with Python, NumPy and Numba."""

import os

os.environ["NUMBA_THREADING_LAYER"] = "omp"

import hashlib
import heapq
import json
import math
from pathlib import Path
import time

import numba as nb
import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange, set_num_threads, types
from numba.extending import intrinsic

STUDENT_NAME = "Anuarbek Zhasulan"
STUDENT_ID = 230103166

THREAD_COUNTS = (1, 2, 4, 8)
N_T1 = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1 = 48 + STUDENT_ID % 17
ITERS_T2 = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8
ROWS_T3 = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD = 37 + STUDENT_ID % 19
GRID_H = 384 + (STUDENT_ID % 4) * 32
GRID_W = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)
SOR_ITERATIONS = 600

DIAGNOSIS_T1 = (
    "The buggy code reads, changes, and writes the same bin from several threads. "
    "When two threads read the same old value, one of their updates can be lost. "
    "Protecting integer counts alone would still leave the weight updates exposed. "
    "Even with atomic weight updates, a different order of float64 additions can "
    "change the final bits because every addition rounds. "
    "The private buffers keep the weights as exact binary integers until the final conversion."
)
DIAGNOSIS_T2 = (
    "Threads update different slots, but several unpadded slots can share a cache line. "
    "Under MESI, a store that needs exclusive ownership can invalidate the other cores' "
    "copies of that line. Repeating this across cores creates line transfers even though "
    "the threads never use each other's values. Padding separates the active slots "
    "while both kernels keep the store inside the iteration loop."
)
DIAGNOSIS_T3 = (
    "The work count repeats every SKEW_MOD rows, so full packets of that size cost the same. "
    "Workers claim packets from a shared atomic cursor, then process each packet without "
    "synchronizing on individual rows. Each worker has the same packet quota to keep the "
    "work distribution even. The leftover rows are assigned in decreasing cost order "
    "to the worker with the least assigned leftover work."
)


@njit(parallel=True)
def _omp_probe():
    acc = 0
    for i in prange(64):
        acc += get_thread_id() + 1
    return acc


def timed_call(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - start


def show_participation(worker_hits):
    assert len(worker_hits) == get_num_threads()
    assert np.all(worker_hits > 0), f"Some OpenMP workers had no work: {worker_hits.tolist()}"
    print(f"  worker hits = {worker_hits.tolist()}")


# Task 1 - Histogram and weighted sums
@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in prange(indices.shape[0]):
        b = indices[i]
        hist[b] += 1
        w_sums[b] += weights[i]
    return hist, w_sums


@njit(parallel=True)
def safe_hist_omp(indices, weights, num_bins):
    n_threads = get_num_threads()
    counts = np.zeros((n_threads, num_bins), dtype=np.int64)
    high_parts = np.zeros((n_threads, num_bins), dtype=np.int64)
    low_parts = np.zeros((n_threads, num_bins), dtype=np.int64)
    hits = np.zeros((n_threads, PAD_STRIDE), dtype=np.int64)
    radix = 1 << 28
    for i in prange(indices.size):
        tid = get_thread_id()
        b = indices[i]
        # All seeded weights in [0.25, 2.50] are exact multiples of 2**-54.
        units = np.int64(weights[i] * (2.0 ** 54))
        counts[tid, b] += 1
        high_parts[tid, b] += units >> 28
        low_parts[tid, b] += units & (radix - 1)
        hits[tid, 0] += 1

    hist = np.zeros(num_bins, dtype=np.int64)
    weighted = np.empty(num_bins, dtype=np.float64)
    for b in range(num_bins):
        high = np.int64(0)
        low = np.int64(0)
        for tid in range(n_threads):
            hist[b] += counts[tid, b]
            high += high_parts[tid, b]
            low += low_parts[tid, b]
        high += low >> 28
        low &= radix - 1
        # Both pieces in this lab fit exactly in float64 before the final addition.
        weighted[b] = high * (2.0 ** -26) + low * (2.0 ** -54)
    return hist, weighted, hits[:, 0].copy()


def run_task1(data, weights):
    print("\nTask 1 - Histogram")
    set_num_threads(1)
    ref_counts, ref_weights = buggy_hist_omp(data, weights, BINS_T1)
    assert int(ref_counts.sum()) == N_T1

    set_num_threads(8)
    for run in range(1, 11):
        (counts, weighted), elapsed = timed_call(buggy_hist_omp, data, weights, BINS_T1)
        count_error = int(np.max(np.abs(counts - ref_counts)))
        weight_error = float(np.max(np.abs(weighted - ref_weights)))
        print(f"  buggy run {run:2d}: lost={N_T1 - counts.sum():,}, "
              f"max count difference={count_error:,}, "
              f"max weight difference={weight_error:.6g}, {elapsed:.4f} s")

    exact_reference = None
    for threads in THREAD_COUNTS:
        set_num_threads(threads)
        safe_hist_omp(data[:1024], weights[:1024], BINS_T1)
        (hist, weighted, hits), elapsed = timed_call(safe_hist_omp, data, weights, BINS_T1)
        assert np.array_equal(hist, ref_counts)
        assert np.allclose(weighted, ref_weights, rtol=1e-12, atol=1e-9)
        assert int(hits.sum()) == N_T1
        if exact_reference is None:
            exact_reference = weighted
        assert np.array_equal(weighted.view(np.uint64), exact_reference.view(np.uint64))
        print(f"  safe threads={threads}: {elapsed:.4f} s")
        show_participation(hits)
    return hist, weighted


# Task 2 - Cache-line layout
@intrinsic
def update_state_slot(typing_context, state, index, value):
    if state != types.int64[::1] or index != types.int64 or value != types.int64:
        return None

    def codegen(context, builder, signature, args):
        array = context.make_array(signature.args[0])(context, builder, args[0])
        pointer = builder.gep(array.data, [args[1]])
        old_value = builder.load_atomic(pointer, "monotonic", 8)
        updated = builder.xor(old_value, args[2])
        builder.store_atomic(updated, pointer, "monotonic", 8)
        return context.get_dummy_value()

    return types.void(state, index, value), codegen


@njit(inline="always")
def advance_state(x):
    return ((x * np.int64(6364136223846793005) + np.int64(1442695040888963407))
            & np.int64(0x7FFFFFFFFFFFFFFF))


@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    hits = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for _ in range(iters):
            x = advance_state(x)
            update_state_slot(state, np.int64(tid), x >> 17)
        hits[tid] = iters
    return state, hits


@njit(parallel=True)
def padded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros((n_threads, PAD_STRIDE), dtype=np.int64)
    flat_state = state.reshape(n_threads * PAD_STRIDE)
    hits = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        slot = np.int64(tid * PAD_STRIDE)
        x = np.int64(seed_val + tid * 1315423911)
        for _ in range(iters):
            x = advance_state(x)
            update_state_slot(flat_state, slot, x >> 17)
        hits[tid] = iters
    return state, hits


def run_task2():
    print("\nTask 2 - Cache-line padding")
    for threads in THREAD_COUNTS:
        set_num_threads(threads)
        unpadded_state_omp(ITERS_T2, STUDENT_ID)
        padded_state_omp(ITERS_T2, STUDENT_ID)
        (plain, plain_hits), plain_time = timed_call(unpadded_state_omp, ITERS_T2, STUDENT_ID)
        (padded, padded_hits), padded_time = timed_call(padded_state_omp, ITERS_T2, STUDENT_ID)
        assert np.array_equal(plain, padded[:, 0])
        assert np.array_equal(plain_hits, padded_hits)
        assert int(plain_hits.sum()) == threads * ITERS_T2
        print(f"  threads={threads}: unpadded={plain_time:.4f} s, "
              f"padded={padded_time:.4f} s, ratio={plain_time / padded_time:.3f}x")
        show_participation(plain_hits)
    return padded[:, 0].copy()


# Task 3 - Dynamic distribution of equal-cost packets
@intrinsic
def claim_packet(typing_context, cursor):
    if cursor != types.int64[::1]:
        return None

    def codegen(context, builder, signature, args):
        array = context.make_array(signature.args[0])(context, builder, args[0])
        one = context.get_constant(types.int64, 1)
        return builder.atomic_rmw("add", array.data, one, "monotonic")

    return types.int64(cursor), codegen


@njit(inline="always")
def score_row(row, steps):
    score = 0.0
    for step in range(steps):
        x = (row + 1) * 0.001 + step * 0.01
        score += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
    return score


@njit(parallel=True)
def static_skew_omp(work_units):
    out = np.empty(work_units.size, dtype=np.float64)
    worker_ops = np.zeros((get_num_threads(), PAD_STRIDE), dtype=np.int64)
    for row in prange(work_units.size):
        tid = get_thread_id()
        count = work_units[row]
        out[row] = score_row(row, count)
        worker_ops[tid, 0] += count
    return out, worker_ops[:, 0].copy()


def plan_packets(work_units, threads):
    quota = (work_units.size // SKEW_MOD) // threads
    tail_start = quota * threads * SKEW_MOD
    heap = [(0, tid) for tid in range(threads)]
    tail_by_worker = [[] for _ in range(threads)]
    tail_rows = sorted(range(tail_start, work_units.size), key=work_units.__getitem__, reverse=True)
    for row in tail_rows:
        assigned, tid = heapq.heappop(heap)
        tail_by_worker[tid].append(row)
        heapq.heappush(heap, (assigned + int(work_units[row]), tid))

    offsets = [0]
    flat_rows = []
    for rows in tail_by_worker:
        flat_rows.extend(rows)
        offsets.append(len(flat_rows))
    return quota, np.array(offsets, dtype=np.int64), np.array(flat_rows, dtype=np.int64)


@njit(parallel=True)
def balanced_skew_omp(work_units, quota, tail_offsets, tail_rows):
    out = np.empty(work_units.size, dtype=np.float64)
    cursor = np.zeros(1, dtype=np.int64)
    worker_ops = np.zeros((get_num_threads(), PAD_STRIDE), dtype=np.int64)
    for worker in prange(get_num_threads()):
        tid = get_thread_id()
        total = np.int64(0)
        for _ in range(quota):
            start = claim_packet(cursor) * SKEW_MOD
            for row in range(start, start + SKEW_MOD):
                count = work_units[row]
                out[row] = score_row(row, count)
                total += count

        for i in range(tail_offsets[worker], tail_offsets[worker + 1]):
            row = tail_rows[i]
            count = work_units[row]
            out[row] = score_row(row, count)
            total += count
        worker_ops[tid, 0] += total
    return out, worker_ops[:, 0].copy()


def imbalance(operations):
    active = operations[operations > 0]
    return float(active.max() / active.min())


def run_task3():
    print("\nTask 3 - Work distribution")
    rows = np.arange(ROWS_T3, dtype=np.int64)
    work_units = 40 + ((rows * 7919 + STUDENT_ID) % SKEW_MOD) ** 2
    total = int(work_units.sum())
    for threads in THREAD_COUNTS:
        set_num_threads(threads)
        quota, offsets, tail = plan_packets(work_units, threads)
        static_skew_omp(work_units)
        balanced_skew_omp(work_units, quota, offsets, tail)
        (static, static_ops), static_time = timed_call(static_skew_omp, work_units)
        (balanced, balanced_ops), balanced_time = timed_call(
            balanced_skew_omp, work_units, quota, offsets, tail
        )
        assert int(static_ops.sum()) == total == int(balanced_ops.sum())
        error = float(np.max(np.abs(static - balanced)))
        assert error < 1e-11, f"Task 3 max difference is {error}"
        spread = imbalance(balanced_ops)
        if threads == 8:
            assert spread < 1.15, f"Task 3 imbalance is {spread}"
        print(f"  threads={threads}: static={static_time:.4f} s, "
              f"balanced={balanced_time:.4f} s, max difference={error:.3g}")
        print(f"  imbalance: static={imbalance(static_ops):.4f}, balanced={spread:.4f}")
        show_participation(static_ops)
        show_participation(balanced_ops)
    return balanced


# Task 4 - Checkerboard SOR
@njit(parallel=True)
def sor_red_black_step(grid, omega, thread_delta, row_hits):
    height, width = grid.shape
    for tid in range(thread_delta.shape[0]):
        thread_delta[tid, 0] = 0.0

    for row in prange(1, height - 1):
        tid = get_thread_id()
        row_max = 0.0
        for col in range(1 + ((row + 1) & 1), width - 1, 2):
            old = grid[row, col]
            new = (1.0 - omega) * old + 0.25 * omega * (
                grid[row - 1, col] + grid[row + 1, col]
                + grid[row, col - 1] + grid[row, col + 1]
            )
            grid[row, col] = new
            row_max = max(row_max, abs(new - old))
        thread_delta[tid, 0] = max(thread_delta[tid, 0], row_max)
        row_hits[tid, 0] += 1

    for row in prange(1, height - 1):
        tid = get_thread_id()
        row_max = 0.0
        for col in range(1 + (row & 1), width - 1, 2):
            old = grid[row, col]
            new = (1.0 - omega) * old + 0.25 * omega * (
                grid[row - 1, col] + grid[row + 1, col]
                + grid[row, col - 1] + grid[row, col + 1]
            )
            grid[row, col] = new
            row_max = max(row_max, abs(new - old))
        thread_delta[tid, 0] = max(thread_delta[tid, 0], row_max)
        row_hits[tid, 0] += 1

    max_delta = 0.0
    for tid in range(thread_delta.shape[0]):
        max_delta = max(max_delta, thread_delta[tid, 0])
    return max_delta


@njit
def solve_pde_omp(initial, omega, iterations):
    grid = initial.copy()
    thread_delta = np.zeros((get_num_threads(), PAD_STRIDE), dtype=np.float64)
    row_hits = np.zeros((get_num_threads(), PAD_STRIDE), dtype=np.int64)
    residuals = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        residuals[iteration] = sor_red_black_step(grid, omega, thread_delta, row_hits)
    return grid, residuals, row_hits[:, 0].copy()


def run_task4():
    print("\nTask 4 - Red-black SOR")
    initial = np.zeros((GRID_H, GRID_W), dtype=np.float64)
    initial[0, :] = 100.0
    initial[-1, :] = -50.0
    initial[:, 0] = 25.0 * np.sin(np.linspace(0, np.pi, GRID_H))
    initial[:, -1] = 75.0 * np.cos(np.linspace(0, np.pi / 2, GRID_H))
    for threads in THREAD_COUNTS:
        set_num_threads(threads)
        solve_pde_omp(initial, OMEGA_SOR, 1)
        (grid, residuals, hits), elapsed = timed_call(
            solve_pde_omp, initial, OMEGA_SOR, SOR_ITERATIONS
        )
        if threads == 1:
            reference = grid
            baseline_time = elapsed
        error = float(np.max(np.abs(grid - reference)))
        assert error < 1e-9, f"Task 4 max difference is {error}"
        assert int(hits.sum()) == 2 * SOR_ITERATIONS * (GRID_H - 2)
        assert np.isfinite(residuals).all()
        assert np.array_equal(grid[[0, -1], :], initial[[0, -1], :])
        assert np.array_equal(grid[:, [0, -1]], initial[:, [0, -1]])
        print(f"  threads={threads}: {elapsed:.4f} s, {baseline_time / elapsed:.3f}x, "
              f"max difference={error:.3g}, final max delta={residuals[-1]:.6g}")
        show_participation(hits)
    return grid


def main():
    assert isinstance(STUDENT_ID, int) and STUDENT_ID > 0, "Set a valid numeric STUDENT_ID!"
    logical_cores = os.cpu_count() or 1
    assert logical_cores >= 4, "A local CPU with at least four logical cores is required."
    if nb.config.NUMBA_NUM_THREADS < 8:
        raise RuntimeError("This lab needs eight available Numba/OpenMP threads.")
    _omp_probe()
    assert nb.threading_layer() == "omp", f"Expected omp, got {nb.threading_layer()}"
    rng = np.random.default_rng(STUDENT_ID)
    data_t1 = rng.integers(0, BINS_T1, size=N_T1, dtype=np.int32)
    weights_t1 = rng.uniform(0.25, 2.50, size=N_T1).astype(np.float64)
    print(f"Backend: {nb.threading_layer()} | Logical Cores: {logical_cores} | Student: {STUDENT_ID}")

    hist_t1, wsums_t1 = run_task1(data_t1, weights_t1)
    state_t2 = run_task2()
    out_t3 = run_task3()
    grid_t4 = run_task4()

    # Final verification and telemetry from the lab handout.
    set_num_threads(8 if logical_cores >= 8 else logical_cores)
    for idx, diag in enumerate([DIAGNOSIS_T1, DIAGNOSIS_T2, DIAGNOSIS_T3], start=1):
        assert isinstance(diag, str) and len(diag.strip()) >= 80, f"Complete DIAGNOSIS_T{idx}!"
    checksum_blob = (
        f"{STUDENT_ID}|"
        f"{int(np.sum(hist_t1))}|{float(np.sum(wsums_t1)):.4f}|"
        f"{int(np.bitwise_xor.reduce(state_t2))}|"
        f"{float(np.sum(out_t3)):.6f}|"
        f"{float(np.sum(grid_t4)):.6f}"
    )
    lab_digest = hashlib.sha256(checksum_blob.encode()).hexdigest()[:20].upper()
    bundle = {
        "instructor": "Instructor - Sufyan bin Uzayr",
        "student_name": STUDENT_NAME,
        "student_id": STUDENT_ID,
        "omp_layer": nb.threading_layer(),
        "cpu_cores": os.cpu_count(),
        "verification_digest": lab_digest,
    }
    bundle_json = json.dumps(bundle, indent=2)
    json_path = Path(__file__).resolve().with_suffix(".json")
    json_path.write_text(bundle_json + "\n", encoding="utf-8")
    print(f"JSON saved to {json_path}")
    print("=== OPENMP PYTHON LAB VERIFICATION BUNDLE ===")
    print(bundle_json)


if __name__ == "__main__":
    main()
