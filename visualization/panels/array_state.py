"""
Panel 4 — Array State Visualization (Hero Panel).

Colored bar chart where each bar represents one element — bar height
equals the element value.  Elements are colored by their current bucket
assignment.  Active elements (being compared / inserted / moved) are
highlighted with a bright accent colour.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


class ArrayStatePanel:
    """Hero panel: full array as coloured bars, updated every phase."""

    ACTIVE_COLOR = "#ffea00"
    BG = "#0d1117"

    def __init__(self, ax, full_data: np.ndarray, num_buckets: int = 10):
        self.ax = ax
        self.n = len(full_data)
        self.num_buckets = num_buckets
        self._current_state = list(full_data)

        # Build bucket colour palette
        cmap = LinearSegmentedColormap.from_list(
            "arr_cmap", ["#00e5ff", "#7c4dff", "#e040fb", "#ff6d00", "#ffea00"])
        self._bucket_colors = [cmap(i / max(1, num_buckets - 1))
                                for i in range(num_buckets)]
        self._default_color = "#4a4e69"

        # Per-element colour
        self._colors = [self._default_color] * self.n

        self._setup()

    def _setup(self):
        ax = self.ax
        ax.set_facecolor(self.BG)
        ax.set_title("Array State", fontsize=12, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")
        ax.tick_params(colors="#6c757d", labelsize=6)
        ax.set_xlabel("Index", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.set_ylabel("Value", fontsize=9, color="#adb5bd", fontfamily="monospace")
        for spine in ax.spines.values():
            spine.set_color("#30363d")

        x = np.arange(self.n)
        self._bars = ax.bar(x, self._current_state, width=1.0,
                            color=self._colors, edgecolor="none", alpha=0.85)
        ax.set_xlim(-0.5, self.n + 0.5)

    # -----------------------------------------------------------------
    # Redraw helpers
    # -----------------------------------------------------------------

    def _redraw(self, active_indices=None):
        """Redraw bars with current state and colours."""
        for i, bar in enumerate(self._bars):
            if i < len(self._current_state):
                bar.set_height(self._current_state[i])
                if active_indices and i in active_indices:
                    bar.set_color(self.ACTIVE_COLOR)
                    bar.set_alpha(1.0)
                else:
                    bar.set_color(self._colors[i] if i < len(self._colors) else self._default_color)
                    bar.set_alpha(0.85)

    # -----------------------------------------------------------------
    # Event handlers
    # -----------------------------------------------------------------

    def on_element_assigned(self, value, predicted_bucket, actual_bucket,
                            overflow, **_kw):
        bucket = predicted_bucket if overflow else actual_bucket
        # Find the first occurrence of this value that hasn't been coloured
        for i, v in enumerate(self._current_state):
            if v == value and self._colors[i] == self._default_color:
                if bucket < len(self._bucket_colors):
                    self._colors[i] = self._bucket_colors[bucket]
                else:
                    self._colors[i] = "#ff1744" if overflow else self._default_color
                self._bars[i].set_color(self._colors[i])
                break

    def on_insertion_sort_step(self, indices, array_state, **_kw):
        n = min(len(array_state), self.n)
        self._current_state[:n] = array_state[:n]
        active = set(indices) if indices else set()
        self._redraw(active)

    def on_overflow_merge_step(self, merged_so_far, remaining_overflow, **_kw):
        # Subtle pulse on title to indicate merge progress
        pct = merged_so_far / max(self.n, 1) * 100
        self.ax.set_title(
            f"Array State — Merging {pct:.0f}%", fontsize=12,
            fontweight="bold", color="#ff6d00", pad=8, fontfamily="monospace")
