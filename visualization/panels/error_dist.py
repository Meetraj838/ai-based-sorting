"""
Panel 6 — Model Prediction Error Distribution.

Box plot of |predicted_bucket − true_bucket| grouped by recursion depth.
Annotated with median error and overflow rate.
"""

from __future__ import annotations

import numpy as np
import seaborn as sns


class ErrorDistPanel:
    """Renders prediction error distributions per recursion depth."""

    def __init__(self, ax):
        self.ax = ax
        self._data: list[dict] = []  # list of {depth, errors, overflow_rate}
        self._setup()

    def _setup(self):
        ax = self.ax
        ax.set_facecolor("#0d1117")
        ax.set_title("Prediction Errors", fontsize=11, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")
        ax.set_xlabel("Depth", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.set_ylabel("|Pred − True|", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.tick_params(colors="#6c757d", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    # -----------------------------------------------------------------
    # Event handler
    # -----------------------------------------------------------------

    def on_prediction_errors(self, depth, errors, overflow_rate, **_kw):
        self._data.append({
            "depth": depth,
            "errors": errors,
            "overflow_rate": overflow_rate,
        })
        self._redraw()

    def _redraw(self):
        ax = self.ax
        ax.clear()
        self._setup()

        if not self._data:
            return

        # Build flat arrays for seaborn
        all_errors = []
        all_depths = []
        for entry in self._data:
            errs = entry["errors"]
            d = entry["depth"]
            all_errors.extend(errs)
            all_depths.extend([f"d={d}"] * len(errs))

        if not all_errors:
            return

        palette = sns.color_palette("mako", n_colors=max(len(self._data), 1))
        sns.boxplot(
            x=all_depths, y=all_errors, ax=ax,
            palette=palette, linewidth=0.8, fliersize=2,
            boxprops=dict(alpha=0.8),
        )

        # Annotate overflow rates
        for i, entry in enumerate(self._data):
            median_err = float(np.median(entry["errors"])) if entry["errors"] else 0
            ax.text(
                i, ax.get_ylim()[1] * 0.92,
                f"OVF: {entry['overflow_rate']:.1%}",
                ha="center", fontsize=7, color="#ff6d00",
                fontfamily="monospace", fontweight="bold",
            )
