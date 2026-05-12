"""
Panel 8 — Phase Timeline / Step Log.

Horizontal phase "pills" show the current algorithmic phase.
A text log area beneath displays the last N events in monospace.
"""

from __future__ import annotations

import matplotlib.patches as mpatches


class PhaseLogPanel:
    """Phase pipeline indicator + live event log."""

    PHASES = ["SAMPLING", "TRAINING", "ASSIGNING", "RECURSING",
              "INSERTION_PASS", "MERGING"]
    PHASE_COLORS = {
        "SAMPLING": "#00e5ff",
        "TRAINING": "#7c4dff",
        "ASSIGNING": "#e040fb",
        "RECURSING": "#ffea00",
        "INSERTION_PASS": "#00e676",
        "MERGING": "#ff6d00",
        "INSERTION_SORT": "#00e676",
        "FALLBACK": "#ff1744",
        "START": "#6c757d",
        "DONE": "#00e676",
    }
    DIM_COLOR = "#2d2d3f"
    TEXT_COLOR = "#b0bec5"
    LOG_LINES = 8

    def __init__(self, ax):
        self.ax = ax
        self.current_phase = None
        self._log: list[str] = []
        self._setup()

    def _setup(self):
        ax = self.ax
        ax.set_facecolor("#0d1117")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title("Phase Log", fontsize=11, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")

    def on_phase_change(self, phase_name, depth, metadata, **_kw):
        self.current_phase = phase_name
        meta_str = " ".join(f"{k}={v}" for k, v in (metadata or {}).items())
        self._log.append(f"[d={depth}] {phase_name} {meta_str}")
        if len(self._log) > self.LOG_LINES:
            self._log = self._log[-self.LOG_LINES:]
        self._redraw()

    def _redraw(self):
        ax = self.ax
        ax.clear()
        ax.set_facecolor("#0d1117")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title("Phase Log", fontsize=11, fontweight="bold",
                      color="white", pad=8, fontfamily="monospace")

        # Draw phase pills across the top
        n_phases = len(self.PHASES)
        pill_w = 0.85 / n_phases
        pill_h = 0.08
        y_pill = 0.88

        for i, phase in enumerate(self.PHASES):
            x = 0.05 + i * (pill_w + 0.02)
            is_active = (self.current_phase == phase)
            color = self.PHASE_COLORS.get(phase, self.DIM_COLOR) if is_active else self.DIM_COLOR
            alpha = 1.0 if is_active else 0.4

            rect = mpatches.FancyBboxPatch(
                (x, y_pill), pill_w, pill_h,
                boxstyle="round,pad=0.01",
                facecolor=color, edgecolor="#30363d",
                linewidth=0.8, alpha=alpha, zorder=2,
            )
            ax.add_patch(rect)

            label = phase[:6]
            ax.text(x + pill_w / 2, y_pill + pill_h / 2, label,
                    ha="center", va="center", fontsize=6,
                    fontfamily="monospace", fontweight="bold",
                    color="#0d1117" if is_active else "#6c757d", zorder=3)

        # Draw log lines
        for i, line in enumerate(reversed(self._log)):
            y = 0.72 - i * 0.085
            if y < 0.02:
                break
            ax.text(0.05, y, line, fontsize=7, fontfamily="monospace",
                    color=self.TEXT_COLOR, alpha=0.85)
