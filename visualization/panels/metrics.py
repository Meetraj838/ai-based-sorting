"""
Panel 7 — Performance Metrics Dashboard.

Multi-series line chart tracking comparisons, elements sorted, and
elapsed time as the algorithm progresses.
"""

from __future__ import annotations

import numpy as np


class MetricsPanel:
    """Renders live performance metrics as line charts."""

    COLOR_COMP = "#00e5ff"
    COLOR_SORTED = "#e040fb"
    COLOR_TIME = "#ffea00"

    def __init__(self, ax, total_n: int):
        self.ax = ax
        self.total_n = total_n
        self._steps = []
        self._comparisons = []
        self._sorted_counts = []
        self._elapsed = []
        self._step = 0
        self._setup()

    def _setup(self):
        ax = self.ax
        ax.set_facecolor("#0d1117")
        ax.set_title("Performance Metrics", fontsize=11, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")
        ax.set_xlabel("Step", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.tick_params(colors="#6c757d", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    def on_metrics_update(self, comparisons, sorted_count, elapsed_ms, **_kw):
        self._step += 1
        self._steps.append(self._step)
        self._comparisons.append(comparisons)
        self._sorted_counts.append(sorted_count)
        self._elapsed.append(elapsed_ms)
        self._redraw()

    def _redraw(self):
        ax = self.ax
        ax.clear()
        ax.set_facecolor("#0d1117")
        ax.set_title("Performance Metrics", fontsize=11, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")
        ax.set_xlabel("Step", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.tick_params(colors="#6c757d", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

        if not self._steps:
            return

        ax.plot(self._steps, self._comparisons, color=self.COLOR_COMP,
                linewidth=1.2, alpha=0.9, label="Comparisons", marker=".", markersize=3)
        ax.plot(self._steps, self._sorted_counts, color=self.COLOR_SORTED,
                linewidth=1.2, alpha=0.9, label="Sorted", marker=".", markersize=3)

        ax.legend(loc="upper left", fontsize=7, framealpha=0.5,
                  facecolor="#1a1a2e", edgecolor="#30363d", labelcolor="white")

        # Elapsed annotation
        if self._elapsed:
            ax.text(0.98, 0.95, f"{self._elapsed[-1]:.0f}ms",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=9, color=self.COLOR_TIME, fontfamily="monospace",
                    fontweight="bold")
