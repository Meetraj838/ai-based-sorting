"""
Panel 2 — Live Model Training: CDF Scatter + Regression Line.

Animates the progressive training of the linear CDF model.  Scatter
points appear incrementally, the regression line redraws, and live
annotations show slope / intercept / R².
"""

from __future__ import annotations


class ModelTrainingPanel:
    """Renders the CDF training scatter and regression line."""

    DOT_COLOR = "#00e5ff"
    LINE_COLOR = "#e040fb"
    ANNO_COLOR = "#b0bec5"

    def __init__(self, ax):
        self.ax = ax
        self._scatter = None
        self._line = None
        self._anno = None
        self._setup()

    def _setup(self):
        ax = self.ax
        ax.set_facecolor("#0d1117")
        ax.set_title("CDF Model Training", fontsize=11, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")
        ax.set_xlabel("Value", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.set_ylabel("CDF", fontsize=9, color="#adb5bd", fontfamily="monospace")
        ax.set_ylim(-0.05, 1.05)
        ax.tick_params(colors="#6c757d", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

        self._anno = ax.text(
            0.03, 0.95, "", transform=ax.transAxes, fontsize=8,
            color=self.ANNO_COLOR, verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a1a2e", edgecolor="#30363d", alpha=0.9),
        )

    # -----------------------------------------------------------------
    # Event handlers
    # -----------------------------------------------------------------

    def on_model_training_step(self, step, slope, intercept, r2,
                                fitted_x, fitted_y, **_kw):
        ax = self.ax

        # Clear previous scatter/line but keep annotations
        if self._scatter is not None:
            self._scatter.remove()
        if self._line is not None:
            for ln in self._line:
                ln.remove()

        self._scatter = ax.scatter(
            fitted_x, fitted_y, s=12, color=self.DOT_COLOR,
            alpha=0.85, zorder=5, edgecolors="none",
        )

        # Regression line across x range
        if len(fitted_x) >= 2:
            x_min, x_max = min(fitted_x), max(fitted_x)
            xs = [x_min, x_max]
            ys = [slope * x + intercept for x in xs]
            ys_clipped = [max(0, min(1, y)) for y in ys]
            self._line = ax.plot(xs, ys_clipped, color=self.LINE_COLOR,
                                  linewidth=2, alpha=0.9, zorder=4)
        else:
            self._line = None

        self._anno.set_text(
            f"slope  = {slope:+.5f}\n"
            f"intcpt = {intercept:+.5f}\n"
            f"R²     = {r2:.4f}"
        )

        ax.relim()
        ax.autoscale_view(scaley=False)

    def on_model_trained(self, slope, intercept, r2, **_kw):
        self._anno.set_text(
            f"slope  = {slope:+.5f}\n"
            f"intcpt = {intercept:+.5f}\n"
            f"R²     = {r2:.4f}\n"
            f"✓ TRAINED"
        )
