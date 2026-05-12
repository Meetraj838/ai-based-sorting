"""
LearnedSort — a learned index-based sorting algorithm.

Uses a trained linear CDF model to predict each element's final sorted
position, assigns elements to buckets, and recursively sorts each bucket.
Falls back to insertion sort for small buckets and Python's built-in
``sorted()`` when maximum recursion depth is exceeded.

Six phases per recursion level:
  1. Sampling
  2. Model training (CDF approximation)
  3. Bucket assignment
  4. Recursive sorting of individual buckets
  5. Global insertion sort pass (fixes inter-bucket errors)
  6. Overflow merge
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from algorithm.bucket import BucketManager
from algorithm.insertion_sort import insertion_sort
from algorithm.linear_model import CDFModel

if TYPE_CHECKING:
    from events.event_bus import EventBus


# =====================================================================
# Configuration
# =====================================================================


@dataclass
class SortConfig:
    """All tuneable parameters for the LearnedSort algorithm."""

    sample_rate: float = 0.1
    num_buckets: int | None = None        # None → auto (sqrt(n))
    overflow_multiplier: float = 1.5
    insertion_threshold: int = 20
    max_depth: int = 4
    animation_delay_ms: int = 30
    emit_every_n_elements: int = 1        # batch events for large n


# =====================================================================
# LearnedSort
# =====================================================================


class LearnedSort:
    """Learned index-based sorter with event-bus instrumentation."""

    def __init__(self, config: SortConfig, event_bus: "EventBus | None" = None):
        self.config = config
        self.bus = event_bus

        # Metrics
        self.comparisons = [0]        # mutable counter shared with insertion_sort
        self.elements_sorted = 0
        self.overflow_total = 0
        self._node_counter = 0        # auto-increment for recursion-tree nodes
        self._start_time: float = 0.0

    # -----------------------------------------------------------------
    # Public entry point
    # -----------------------------------------------------------------

    def sort(self, arr) -> list:
        """Sort *arr* and return a new sorted list."""
        data = list(arr)
        n = len(data)
        if n <= 1:
            return data

        self._start_time = time.perf_counter()
        self._emit("phase_change", phase_name="START", depth=0, metadata={"n": n})
        result = self._recursive_sort(data, depth=0, parent_id=None)
        self._emit("phase_change", phase_name="DONE", depth=0, metadata={"n": n})
        return result

    # -----------------------------------------------------------------
    # Core recursive algorithm
    # -----------------------------------------------------------------

    def _recursive_sort(self, data: list, depth: int, parent_id) -> list:
        n = len(data)
        node_id = self._next_node()

        # --- depth / size guard ------------------------------------
        if n <= 1:
            return data

        if depth >= self.config.max_depth:
            self._emit("phase_change", phase_name="FALLBACK", depth=depth,
                        metadata={"reason": "max_depth"})
            return sorted(data)

        if n <= self.config.insertion_threshold:
            self._emit("phase_change", phase_name="INSERTION_SORT", depth=depth,
                        metadata={"n": n})
            return insertion_sort(
                data,
                event_bus=self.bus,
                emit_every=self.config.emit_every_n_elements,
                comparisons=self.comparisons,
            )

        num_buckets = self.config.num_buckets or BucketManager.compute_num_buckets(n)
        capacity = BucketManager.compute_capacity(n, num_buckets, self.config.overflow_multiplier)

        self._emit("recursion_enter", depth=depth, n=n,
                    num_buckets=num_buckets, parent_id=parent_id, node_id=node_id)

        # ---- Phase 1: Sampling -----------------------------------
        self._emit("phase_change", phase_name="SAMPLING", depth=depth,
                    metadata={"n": n})
        sample_size = max(2, int(n * self.config.sample_rate))
        indices = np.random.choice(n, size=sample_size, replace=False)
        sample = np.array([data[i] for i in indices])
        self._emit("sample_selected", indices=indices.tolist(),
                    values=sample.tolist())

        # ---- Phase 2: Model training -----------------------------
        self._emit("phase_change", phase_name="TRAINING", depth=depth,
                    metadata={"sample_size": sample_size})
        model = CDFModel()
        model.train(sample, event_bus=self.bus, emit_steps=8)

        # ---- Phase 3: Bucket assignment --------------------------
        self._emit("phase_change", phase_name="ASSIGNING", depth=depth,
                    metadata={"num_buckets": num_buckets, "capacity": capacity})
        bm = BucketManager(num_buckets, capacity)

        # Vectorised prediction, then assign one-by-one (for overflow)
        data_arr = np.array(data, dtype=np.float64)
        predicted = model.predict_array(data_arr, num_buckets)
        true_buckets = []

        for i, (val, pred_b) in enumerate(zip(data, predicted)):
            actual, overflowed = bm.assign(
                val, int(pred_b), event_bus=self.bus,
                emit=(i % self.config.emit_every_n_elements == 0),
            )
            true_buckets.append(actual if not overflowed else pred_b)
            if overflowed:
                self.overflow_total += 1

        # Emit prediction error distribution
        errors = np.abs(predicted - np.array(true_buckets, dtype=np.float64))
        overflow_rate = bm.overflow_count() / max(n, 1)
        self._emit("prediction_errors", depth=depth,
                    errors=errors.tolist(), overflow_rate=float(overflow_rate))

        # ---- Phase 4: Recursive sort on each bucket --------------
        self._emit("phase_change", phase_name="RECURSING", depth=depth,
                    metadata={"num_buckets": num_buckets})
        sorted_buckets: list[list] = []

        for bid, bucket in enumerate(bm.get_all_buckets()):
            if not bucket:
                sorted_buckets.append([])
                continue
            if len(bucket) <= self.config.insertion_threshold:
                sb = insertion_sort(
                    bucket,
                    event_bus=self.bus,
                    emit_every=self.config.emit_every_n_elements,
                    comparisons=self.comparisons,
                )
            else:
                sb = self._recursive_sort(bucket, depth + 1, node_id)
            sorted_buckets.append(sb)
            self._emit("bucket_complete", bucket_id=bid, elements=sb)
            self.elements_sorted += len(sb)
            self._emit_metrics()

        # ---- Phase 5: Concatenate + global insertion sort pass ----
        self._emit("phase_change", phase_name="INSERTION_PASS", depth=depth,
                    metadata={"n": n})
        concatenated: list = []
        for sb in sorted_buckets:
            concatenated.extend(sb)

        corrected = insertion_sort(
            concatenated,
            event_bus=self.bus,
            emit_every=max(1, self.config.emit_every_n_elements),
            comparisons=self.comparisons,
        )

        # ---- Phase 6: Overflow merge -----------------------------
        overflow = bm.get_overflow()
        if overflow:
            self._emit("phase_change", phase_name="MERGING", depth=depth,
                        metadata={"overflow_count": len(overflow)})
            if len(overflow) <= self.config.insertion_threshold:
                sorted_overflow = insertion_sort(
                    overflow,
                    event_bus=self.bus,
                    emit_every=self.config.emit_every_n_elements,
                    comparisons=self.comparisons,
                )
            elif depth + 1 < self.config.max_depth:
                sorted_overflow = self._recursive_sort(overflow, depth + 1, node_id)
            else:
                sorted_overflow = sorted(overflow)

            result = self._merge(corrected, sorted_overflow)
        else:
            result = corrected

        self._emit("recursion_exit", node_id=node_id, result=result)
        return result

    # -----------------------------------------------------------------
    # Merge (merge-sort style)
    # -----------------------------------------------------------------

    def _merge(self, a: list, b: list) -> list:
        """Merge two sorted lists into one sorted list."""
        merged = []
        i = j = 0
        while i < len(a) and j < len(b):
            self.comparisons[0] += 1
            if a[i] <= b[j]:
                merged.append(a[i])
                i += 1
            else:
                merged.append(b[j])
                j += 1

            if self.bus and len(merged) % max(1, self.config.emit_every_n_elements) == 0:
                self.bus.emit(
                    "overflow_merge_step",
                    merged_so_far=len(merged),
                    remaining_overflow=len(b) - j,
                )

        merged.extend(a[i:])
        merged.extend(b[j:])
        return merged

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    def _next_node(self) -> int:
        nid = self._node_counter
        self._node_counter += 1
        return nid

    def _emit(self, event: str, **payload):
        if self.bus:
            self.bus.emit(event, **payload)

    def _emit_metrics(self):
        elapsed = (time.perf_counter() - self._start_time) * 1000  # ms
        self._emit(
            "metrics_update",
            comparisons=self.comparisons[0],
            sorted_count=self.elements_sorted,
            elapsed_ms=elapsed,
        )
