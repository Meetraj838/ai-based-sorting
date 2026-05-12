"""
Lightweight HTTP server for the LearnedSort web visualization.

Usage:
    python -m web_viz.server --n 200 --distribution normal
    Then open http://localhost:8080 in your browser.

Runs the existing algorithm with a RecordingBus, captures the full
event trace, and serves it alongside a static web frontend.
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from algorithm.learned_sort import LearnedSort, SortConfig
from algorithm.bucket import BucketManager
from web_viz.recording_bus import RecordingBus

# =====================================================================
# Data generation (mirrors main.py — no changes to algorithm)
# =====================================================================

DISTRIBUTIONS = {
    "uniform", "normal", "bimodal", "exponential",
    "nearly_sorted", "reverse_sorted",
}


def generate_data(distribution: str, n: int, seed: int = 42) -> np.ndarray:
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
        return base + rng.normal(0, 2, n)
    if distribution == "reverse_sorted":
        return np.arange(n, 0, -1, dtype=float)
    raise ValueError(f"Unknown distribution: {distribution}")


# =====================================================================
# Run algorithm & capture trace
# =====================================================================

def run_and_capture(args) -> dict:
    """Run the LearnedSort algorithm and return the full trace."""
    data = generate_data(args.distribution, args.n, seed=args.seed)
    expected = sorted(data.tolist())

    emit_every = max(1, args.n // 200)
    config = SortConfig(
        sample_rate=args.sample_rate,
        overflow_multiplier=args.overflow_multiplier,
        max_depth=args.max_depth,
        animation_delay_ms=0,
        emit_every_n_elements=emit_every,
    )

    bus = RecordingBus()
    sorter = LearnedSort(config, bus)
    result = sorter.sort(data.tolist())
    correct = result == expected

    num_buckets = config.num_buckets or BucketManager.compute_num_buckets(args.n)
    capacity = BucketManager.compute_capacity(args.n, num_buckets, args.overflow_multiplier)

    return {
        "input_data": data.tolist(),
        "sorted_data": result,
        "correct": correct,
        "config": {
            "n": args.n,
            "distribution": args.distribution,
            "sample_rate": args.sample_rate,
            "max_depth": args.max_depth,
            "overflow_multiplier": args.overflow_multiplier,
            "num_buckets": num_buckets,
            "capacity": capacity,
            "seed": args.seed,
        },
        "metrics": {
            "comparisons": sorter.comparisons[0],
            "overflow_total": sorter.overflow_total,
        },
        "events": bus.to_dict(),
    }


# =====================================================================
# HTTP Server
# =====================================================================

_trace_data: dict = {}


class Handler(SimpleHTTPRequestHandler):
    """Serves static files + the /api/trace JSON endpoint."""

    def __init__(self, *args, **kwargs):
        static_dir = Path(__file__).parent / "static"
        super().__init__(*args, directory=str(static_dir), **kwargs)

    def do_GET(self):
        if self.path == "/api/trace":
            body = json.dumps(_trace_data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def log_message(self, fmt, *args):
        pass  # silent


# =====================================================================
# CLI
# =====================================================================

def parse_args():
    p = argparse.ArgumentParser(description="LearnedSort Web Visualization")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--distribution", type=str, default="normal",
                   choices=sorted(DISTRIBUTIONS))
    p.add_argument("--sample_rate", type=float, default=0.1)
    p.add_argument("--max_depth", type=int, default=4)
    p.add_argument("--overflow_multiplier", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--port", type=int, default=8080)
    return p.parse_args()


def main():
    global _trace_data
    args = parse_args()

    print(f"\n  Running LearnedSort  n={args.n}  dist={args.distribution} ...")
    _trace_data = run_and_capture(args)
    status = "PASS" if _trace_data["correct"] else "FAIL"
    print(f"  Result: {status}  comparisons={_trace_data['metrics']['comparisons']}")
    print(f"  Events captured: {len(_trace_data['events'])}")

    url = f"http://localhost:{args.port}"
    print(f"\n  Serving at {url}")
    print("  Press Ctrl+C to stop.\n")

    webbrowser.open(url)
    server = HTTPServer(("", args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
