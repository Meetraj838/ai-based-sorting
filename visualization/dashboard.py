"""
Dashboard — Main visualization layout and update loop.

Creates a matplotlib figure with a 4×2 GridSpec, instantiates all 8
panel objects, wires them to the event bus, and provides an ``update``
method that flushes the canvas.
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

from events.event_bus import EventBus
from algorithm.learned_sort import SortConfig
from algorithm.bucket import BucketManager

from visualization.panels.input_dist import InputDistPanel
from visualization.panels.model_training import ModelTrainingPanel
from visualization.panels.bucket_fill import BucketFillPanel
from visualization.panels.array_state import ArrayStatePanel
from visualization.panels.recursion_tree import RecursionTreePanel
from visualization.panels.error_dist import ErrorDistPanel
from visualization.panels.metrics import MetricsPanel
from visualization.panels.phase_log import PhaseLogPanel


class Dashboard:
    """Live animated dashboard with 8 visualization panels."""

    BG_COLOR = "#0d1117"

    def __init__(self, event_bus: EventBus, config: SortConfig,
                 full_data: np.ndarray, speed: str = "slow"):
        self.bus = event_bus
        self.config = config
        self.full_data = full_data
        self.n = len(full_data)
        self.speed = speed

        # Delay map
        self._delay = {"fast": 0.001, "slow": 0.08, "step": None}.get(speed, 0.05)

        # Computed bucket info for panel init
        num_buckets = config.num_buckets or BucketManager.compute_num_buckets(self.n)
        capacity = BucketManager.compute_capacity(self.n, num_buckets, config.overflow_multiplier)

        # -- Set themes --
        plt.style.use("dark_background")
        sns.set_theme(style="darkgrid", palette="mako",
                      rc={"axes.facecolor": self.BG_COLOR,
                          "figure.facecolor": self.BG_COLOR})

        # -- Create figure --
        plt.ion()
        self.fig = plt.figure(figsize=(20, 12), dpi=100, facecolor=self.BG_COLOR)
        self.fig.canvas.manager.set_window_title("LearnedSort — Live Dashboard")
        gs = GridSpec(4, 2, figure=self.fig, hspace=0.38, wspace=0.28)

        # -- Instantiate panels --
        ax1 = self.fig.add_subplot(gs[0, 0])
        self.p1 = InputDistPanel(ax1, full_data)

        ax2 = self.fig.add_subplot(gs[0, 1])
        self.p2 = ModelTrainingPanel(ax2)

        ax3 = self.fig.add_subplot(gs[1, 0])
        self.p3 = BucketFillPanel(ax3, num_buckets, capacity)

        ax4 = self.fig.add_subplot(gs[1, 1])
        self.p4 = ArrayStatePanel(ax4, full_data, num_buckets)

        ax5 = self.fig.add_subplot(gs[2, 0])
        self.p5 = RecursionTreePanel(ax5)

        ax6 = self.fig.add_subplot(gs[2, 1])
        self.p6 = ErrorDistPanel(ax6)

        ax7 = self.fig.add_subplot(gs[3, 0])
        self.p7 = MetricsPanel(ax7, self.n)

        ax8 = self.fig.add_subplot(gs[3, 1])
        self.p8 = PhaseLogPanel(ax8)

        # -- Wire event subscriptions --
        self._subscribe_all()

        # -- Initial draw --
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    # -----------------------------------------------------------------
    # Subscriptions
    # -----------------------------------------------------------------

    def _subscribe_all(self):
        bus = self.bus

        # Panel 1 — Input distribution
        bus.subscribe("sample_selected", self._wrap(self.p1.on_sample_selected))

        # Panel 2 — Model training
        bus.subscribe("model_training_step", self._wrap(self.p2.on_model_training_step))
        bus.subscribe("model_trained", self._wrap(self.p2.on_model_trained))

        # Panel 3 — Bucket fill
        bus.subscribe("element_assigned", self._wrap(self.p3.on_element_assigned))

        # Panel 4 — Array state
        bus.subscribe("element_assigned", self._wrap(self.p4.on_element_assigned))
        bus.subscribe("insertion_sort_step", self._wrap(self.p4.on_insertion_sort_step))
        bus.subscribe("overflow_merge_step", self._wrap(self.p4.on_overflow_merge_step))

        # Panel 5 — Recursion tree
        bus.subscribe("recursion_enter", self._wrap(self.p5.on_recursion_enter))
        bus.subscribe("recursion_exit", self._wrap(self.p5.on_recursion_exit))

        # Panel 6 — Error distribution
        bus.subscribe("prediction_errors", self._wrap(self.p6.on_prediction_errors))

        # Panel 7 — Metrics
        bus.subscribe("metrics_update", self._wrap(self.p7.on_metrics_update))

        # Panel 8 — Phase log
        bus.subscribe("phase_change", self._wrap(self.p8.on_phase_change))

    def _wrap(self, handler):
        """Wrap a panel handler to flush the canvas after each update."""
        def wrapped(**kwargs):
            handler(**kwargs)
            self.update()
        return wrapped

    # -----------------------------------------------------------------
    # Canvas update
    # -----------------------------------------------------------------

    def update(self):
        """Flush the canvas and optionally pause for animation speed."""
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

        if self._delay is None:
            # Step mode: wait for Enter
            input("  [STEP] Press Enter to continue...")
        elif self._delay > 0:
            plt.pause(self._delay)

    def keep_open(self):
        """Block until the user closes the window."""
        plt.ioff()
        plt.show()

    def close(self):
        plt.close(self.fig)
