"""
CDF-based linear model for LearnedSort.

Trains a degree-1 polynomial (linear regression) on a sorted sample
to approximate the empirical CDF.  Given a value *x*, the model
predicts a normalised position p ∈ [0, 1] which is then scaled to a
bucket index.
"""

from __future__ import annotations

import numpy as np


class CDFModel:
    """Linear CDF approximator used to predict bucket indices."""

    def __init__(self):
        self.slope: float = 0.0
        self.intercept: float = 0.0
        self.r2: float = 0.0
        self._trained: bool = False

    # -----------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------

    def train(self, sample: np.ndarray, event_bus=None, emit_steps: int = 8):
        """Fit a linear model on the empirical CDF of *sample*.

        Parameters
        ----------
        sample : ndarray
            Unsorted sample drawn from the dataset.
        event_bus : EventBus, optional
            If provided, emits ``model_training_step`` events at
            *emit_steps* evenly spaced intervals during training so the
            dashboard can animate point additions.
        emit_steps : int
            Number of intermediate visualization steps.
        """
        sorted_sample = np.sort(sample)
        n = len(sorted_sample)
        if n < 2:
            self.slope = 0.0
            self.intercept = 0.5
            self._trained = True
            return

        # Empirical CDF: i / (n - 1) ∈ [0, 1]
        cdf = np.arange(n, dtype=np.float64) / (n - 1)

        # Animate incremental training if event bus is provided
        if event_bus is not None and emit_steps > 0:
            step_indices = np.linspace(1, n - 1, min(emit_steps, n - 1), dtype=int)
            for step_num, idx in enumerate(step_indices):
                partial_x = sorted_sample[: idx + 1]
                partial_y = cdf[: idx + 1]
                coeffs = np.polyfit(partial_x, partial_y, 1)
                _slope, _intercept = coeffs
                _r2 = self._compute_r2(partial_x, partial_y, _slope, _intercept)
                event_bus.emit(
                    "model_training_step",
                    step=step_num,
                    slope=float(_slope),
                    intercept=float(_intercept),
                    r2=float(_r2),
                    fitted_x=partial_x.tolist(),
                    fitted_y=partial_y.tolist(),
                )

        # Final fit on full sample
        coeffs = np.polyfit(sorted_sample, cdf, 1)
        self.slope, self.intercept = coeffs
        self.r2 = self._compute_r2(sorted_sample, cdf, self.slope, self.intercept)
        self._trained = True

        if event_bus is not None:
            event_bus.emit(
                "model_trained",
                slope=float(self.slope),
                intercept=float(self.intercept),
                r2=float(self.r2),
            )

    # -----------------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------------

    def predict(self, value: float) -> float:
        """Return the predicted normalised position p ∈ [0, 1]."""
        p = self.slope * value + self.intercept
        return float(np.clip(p, 0.0, 1.0))

    def predict_bucket(self, value: float, num_buckets: int) -> int:
        """Return a clamped bucket index in ``[0, num_buckets - 1]``."""
        p = self.predict(value)
        idx = int(p * num_buckets)
        return max(0, min(idx, num_buckets - 1))

    def predict_array(self, values: np.ndarray, num_buckets: int) -> np.ndarray:
        """Vectorised bucket prediction for an entire array."""
        p = self.slope * values + self.intercept
        p = np.clip(p, 0.0, 1.0)
        indices = (p * num_buckets).astype(int)
        return np.clip(indices, 0, num_buckets - 1)

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _compute_r2(x, y, slope, intercept) -> float:
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        if ss_tot == 0:
            return 1.0
        return float(1.0 - ss_res / ss_tot)
