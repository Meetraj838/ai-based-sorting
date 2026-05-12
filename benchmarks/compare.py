"""
Benchmark — Compare LearnedSort vs Python sorted() vs numpy sort().

Runs timing benchmarks across multiple input sizes and distributions,
outputting a formatted comparison table.

Usage:
    python -m benchmarks.compare
"""

from __future__ import annotations

import time
import sys
import os

import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithm.learned_sort import LearnedSort, SortConfig
from events.event_bus import EventBus


DISTRIBUTIONS = ["uniform", "normal", "bimodal", "exponential"]
SIZES = [100, 500, 1000, 2000, 5000]


def generate(dist: str, n: int, rng) -> np.ndarray:
    if dist == "uniform":
        return rng.uniform(0, 1000, n)
    if dist == "normal":
        return rng.normal(500, 150, n)
    if dist == "bimodal":
        half = n // 2
        return np.concatenate([rng.normal(250, 60, half), rng.normal(750, 60, n - half)])
    if dist == "exponential":
        return rng.exponential(200, n)
    return rng.uniform(0, 1000, n)


def bench_learned(data_list):
    bus = EventBus()
    bus.set_enabled(False)
    config = SortConfig(emit_every_n_elements=999999)
    sorter = LearnedSort(config, bus)
    t0 = time.perf_counter()
    sorter.sort(data_list)
    return time.perf_counter() - t0


def bench_sorted(data_list):
    t0 = time.perf_counter()
    sorted(data_list)
    return time.perf_counter() - t0


def bench_numpy(data_arr):
    t0 = time.perf_counter()
    np.sort(data_arr)
    return time.perf_counter() - t0


def main():
    rng = np.random.default_rng(42)

    print(f"\n{'='*72}")
    print(f"  LearnedSort Benchmark")
    print(f"{'='*72}")
    print(f"\n  {'Dist':<14} {'N':>6}  {'Learned':>10}  {'sorted()':>10}  {'np.sort':>10}")
    print(f"  {'-'*14} {'-'*6}  {'-'*10}  {'-'*10}  {'-'*10}")

    for dist in DISTRIBUTIONS:
        for n in SIZES:
            data = generate(dist, n, rng)
            data_list = data.tolist()

            t_learned = bench_learned(data_list) * 1000
            t_sorted = bench_sorted(data_list) * 1000
            t_numpy = bench_numpy(data) * 1000

            print(f"  {dist:<14} {n:>6}  {t_learned:>8.2f}ms  {t_sorted:>8.2f}ms  {t_numpy:>8.2f}ms")

    print(f"\n{'='*72}\n")


if __name__ == "__main__":
    main()
