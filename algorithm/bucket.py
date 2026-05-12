"""
Bucket assignment and overflow management for LearnedSort.

Creates a set of capacity-limited buckets, assigns elements to them
based on the CDF model's prediction, and collects overflow elements
that exceed any bucket's capacity.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from events.event_bus import EventBus


class BucketManager:
    """Manages capacity-limited buckets and an overflow list."""

    def __init__(self, num_buckets: int, capacity_per_bucket: int):
        self.num_buckets = num_buckets
        self.capacity = capacity_per_bucket
        self.buckets: list[list] = [[] for _ in range(num_buckets)]
        self.overflow: list = []

    # -----------------------------------------------------------------
    # Assignment
    # -----------------------------------------------------------------

    def assign(
        self,
        value: float,
        predicted_bucket: int,
        event_bus: "EventBus | None" = None,
        emit: bool = True,
    ) -> tuple[int, bool]:
        """Place *value* into *predicted_bucket* if it has capacity.

        Returns ``(actual_bucket, overflowed)`` where *actual_bucket* is
        the index where the element ended up (or ``-1`` for overflow).
        """
        is_overflow = False
        actual_bucket = predicted_bucket

        if len(self.buckets[predicted_bucket]) < self.capacity:
            self.buckets[predicted_bucket].append(value)
        else:
            self.overflow.append(value)
            is_overflow = True
            actual_bucket = -1

        if event_bus is not None and emit:
            event_bus.emit(
                "element_assigned",
                value=value,
                predicted_bucket=predicted_bucket,
                actual_bucket=actual_bucket,
                overflow=is_overflow,
            )

        return actual_bucket, is_overflow

    # -----------------------------------------------------------------
    # Accessors
    # -----------------------------------------------------------------

    def get_all_buckets(self) -> list[list]:
        return self.buckets

    def get_overflow(self) -> list:
        return list(self.overflow)

    def bucket_sizes(self) -> list[int]:
        return [len(b) for b in self.buckets]

    def total_assigned(self) -> int:
        return sum(len(b) for b in self.buckets)

    def overflow_count(self) -> int:
        return len(self.overflow)

    @staticmethod
    def compute_num_buckets(n: int) -> int:
        """Default heuristic: sqrt(n), at least 1."""
        return max(1, int(math.sqrt(n)))

    @staticmethod
    def compute_capacity(n: int, num_buckets: int, multiplier: float = 1.5) -> int:
        """Bucket capacity with overflow multiplier."""
        return max(1, math.ceil(n / num_buckets * multiplier))
