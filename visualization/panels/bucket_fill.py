"""
Panel 3 — Bucket Fill Animation.

Vertical bar chart where each bar represents one bucket. Bar height
equals the number of elements currently in the bucket.  A dashed line
shows the capacity threshold and overflow is shown in a warning color.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


class BucketFillPanel:
    """Renders the live bucket fill bar chart."""

    OVERFLOW_COLOR = "#ff6d00"
    CAPACITY_LINE_COLOR = "#ffab00"

    def __init__(self, ax, num_buckets: int, capacity: int):
        self.ax = ax
        self.num_buckets = num_buckets
        self.capacity = capacity

        # Internal counters
        self._counts = np.zeros(num_buckets, dtype=int)
        self._overflow_count = 0

        # Color gradient: cool → warm across buckets
        cmap = LinearSegmentedColormap.from_list(
            "bucket_cmap", ["#00b4d8", "#6c63ff", "#e040fb", "#ff6d00"])
        self._colors = [cmap(i / max(1, num_buckets - 1)) for i in range(num_buckets)]

        self._setup()

    def _setup(self):
        ax = self.ax
        ax.set_facecolor("#0d1117")
        ax.set_title("Bucket Fill", fontsize=11, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")
        ax.set_xlabel("Bucket", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.set_ylabel("Count", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.tick_params(colors="#6c757d", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

        # Capacity dashed line
        ax.axhline(y=self.capacity, color=self.CAPACITY_LINE_COLOR,
                    linestyle="--", linewidth=1.0, alpha=0.7, label="Capacity")

        # Initial bars (all zero)
        x = np.arange(self.num_buckets)
        self._bars = ax.bar(x, self._counts, color=self._colors,
                            edgecolor="#22223b", linewidth=0.5, alpha=0.85)

        # Overflow bar at the end
        self._overflow_bar = ax.bar(
            [self.num_buckets], [0], color=self.OVERFLOW_COLOR,
            edgecolor="#22223b", linewidth=0.5, alpha=0.85)

        ax.set_xlim(-0.8, self.num_buckets + 1.5)
        ax.set_ylim(0, self.capacity + 5)

        # Overflow label
        ax.text(self.num_buckets, -0.8, "OVF", ha="center", fontsize=7,
                color=self.OVERFLOW_COLOR, fontfamily="monospace")

    # -----------------------------------------------------------------
    # Event handler
    # -----------------------------------------------------------------

    def on_element_assigned(self, value, predicted_bucket, actual_bucket,
                            overflow, **_kw):
        if overflow:
            self._overflow_count += 1
            self._overflow_bar[0].set_height(self._overflow_count)
        else:
            self._counts[actual_bucket] += 1
            self._bars[actual_bucket].set_height(self._counts[actual_bucket])

        # Auto-scale y
        max_h = max(self._counts.max(), self._overflow_count, self.capacity)
        self.ax.set_ylim(0, max_h + 3)
