#!/usr/bin/env python3
"""
LearnedSort — Entry point.

Generates data, launches the live dashboard, runs the learned sorting
algorithm, asserts correctness, and keeps the figure open for review.

Usage:
    python main.py --n 500 --distribution normal --speed slow
    python main.py --n 1000 --distribution bimodal --sample_rate 0.15
    python main.py --help
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from algorithm.learned_sort import LearnedSort, SortConfig
from events.event_bus import EventBus
from visualization.dashboard import Dashboard


# =====================================================================
# Data generation
# =====================================================================

DISTRIBUTIONS = {
    "uniform",
    "normal",
    "bimodal",
    "exponential",
    "nearly_sorted",
    "reverse_sorted",
}


def generate_data(distribution: str, n: int, seed: int = 42) -> np.ndarray:
    """Generate *n* samples from the requested distribution."""
    rng = np.random.default_rng(seed)

    if distribution == "uniform":
        return rng.uniform(0, 1000, n)

    if distribution == "normal":
        return rng.normal(500, 150, n)

    if distribution == "bimodal":
        half = n // 2
        a = rng.normal(250, 60, half)
        b = rng.normal(750, 60, n - half)
        data = np.concatenate([a, b])
        rng.shuffle(data)
        return data

    if distribution == "exponential":
        return rng.exponential(200, n)

    if distribution == "nearly_sorted":
        base = np.arange(n, dtype=float)
        noise = rng.normal(0, 2, n)
        return base + noise

    if distribution == "reverse_sorted":
        return np.arange(n, 0, -1, dtype=float)

    raise ValueError(f"Unknown distribution: {distribution}")


# =====================================================================
# CLI
# =====================================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="LearnedSort — a learned index-based sorting algorithm "
                    "with live animated visualization."
    )
    p.add_argument("--n", type=int, default=500,
                   help="Number of elements to sort (default: 500)")
    p.add_argument("--distribution", type=str, default="normal",
                   choices=sorted(DISTRIBUTIONS),
                   help="Input data distribution (default: normal)")
    p.add_argument("--sample_rate", type=float, default=0.1,
                   help="Fraction of data to sample for CDF training (default: 0.1)")
    p.add_argument("--max_depth", type=int, default=4,
                   help="Max recursion depth before fallback (default: 4)")
    p.add_argument("--speed", type=str, default="slow",
                   choices=["fast", "slow", "step"],
                   help="Animation speed: fast|slow|step (default: slow)")
    p.add_argument("--overflow_multiplier", type=float, default=1.5,
                   help="Bucket capacity overflow multiplier (default: 1.5)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducibility (default: 42)")
    return p.parse_args(argv)


# =====================================================================
# Main
# =====================================================================

def main():
    args = parse_args()

    print(f"\n{'='*60}")
    print(f"  LearnedSort — Learned Index-Based Sorting")
    print(f"{'='*60}")
    print(f"  n            = {args.n}")
    print(f"  distribution = {args.distribution}")
    print(f"  sample_rate  = {args.sample_rate}")
    print(f"  max_depth    = {args.max_depth}")
    print(f"  speed        = {args.speed}")
    print(f"  seed         = {args.seed}")
    print(f"{'='*60}\n")

    # 1. Generate data
    data = generate_data(args.distribution, args.n, seed=args.seed)
    expected = sorted(data.tolist())

    # 2. Configure
    emit_every = max(1, args.n // 200)  # batch events for large n
    config = SortConfig(
        sample_rate=args.sample_rate,
        overflow_multiplier=args.overflow_multiplier,
        max_depth=args.max_depth,
        animation_delay_ms=30,
        emit_every_n_elements=emit_every,
    )

    # 3. Create event bus
    bus = EventBus()

    # 4. Launch dashboard
    print("  Launching dashboard...")
    dashboard = Dashboard(bus, config, data, speed=args.speed)

    # 5. Run the sort
    print("  Running LearnedSort...")
    sorter = LearnedSort(config, bus)
    result = sorter.sort(data.tolist())

    # 6. Assert correctness
    correct = (result == expected)
    status = "PASS ✓" if correct else "FAIL ✗"
    color = "\033[92m" if correct else "\033[91m"
    print(f"\n  Correctness: {color}{status}\033[0m")
    print(f"  Comparisons: {sorter.comparisons[0]:,}")
    print(f"  Overflows:   {sorter.overflow_total:,}")

    if not correct:
        print("\n  WARNING: Result does not match expected sorted output!")
        # Show first few mismatches
        for i, (r, e) in enumerate(zip(result, expected)):
            if r != e:
                print(f"    Index {i}: got {r}, expected {e}")
                if i > 10:
                    print("    ...")
                    break

    assert correct, "LearnedSort produced incorrect output!"

    # 7. Keep dashboard open
    print("\n  Close the matplotlib window to exit.")
    dashboard.keep_open()


if __name__ == "__main__":
    main()
