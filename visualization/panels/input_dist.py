"""
Panel 1 — Input Data Distribution.

Seaborn histplot + KDE overlay of the full input dataset, with the
sampled subset highlighted as a rug plot beneath the histogram.
Shown once at startup; updated when the sample is selected.
"""

from __future__ import annotations

import numpy as np
import seaborn as sns


class InputDistPanel:
    """Renders the input distribution histogram with sample highlights."""

    ACCENT = "#00e5ff"   # cyan accent for sample rug
    HIST_COLOR = "#4a4e69"
    KDE_COLOR = "#e0aaff"

    def __init__(self, ax, full_data: np.ndarray):
        self.ax = ax
        self.full_data = full_data
        self._draw_initial()

    # -----------------------------------------------------------------

    def _draw_initial(self):
        ax = self.ax
        ax.clear()
        ax.set_facecolor("#0d1117")

        # Histogram + KDE
        sns.histplot(
            self.full_data, bins=40, kde=True, color=self.HIST_COLOR,
            edgecolor="#22223b", linewidth=0.5, alpha=0.7, ax=ax,
            line_kws={"color": self.KDE_COLOR, "linewidth": 1.5},
        )

        ax.set_title("Input Distribution", fontsize=11, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")
        ax.set_xlabel("Value", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.set_ylabel("Count", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.tick_params(colors="#6c757d", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    # -----------------------------------------------------------------
    # Event handler
    # -----------------------------------------------------------------

    def on_sample_selected(self, indices, values, **_kw):
        """Overlay sample as a rug plot."""
        ax = self.ax
        sample = np.array(values)
        ax.plot(
            sample, np.zeros_like(sample) - 0.5, "|",
            color=self.ACCENT, markersize=10, alpha=0.8, markeredgewidth=1.2,
        )
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min - 2, y_max)
