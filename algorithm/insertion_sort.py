"""
Simple insertion sort with event-bus instrumentation.

Used as the base-case sort for small buckets (≤ threshold) and as
the global correction pass after bucket concatenation.
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from events.event_bus import EventBus

import numpy as np


def insertion_sort(
    arr: list | np.ndarray,
    event_bus: "EventBus | None" = None,
    emit_every: int = 1,
    comparisons: list[int] | None = None,
) -> list:
    """Sort *arr* in-place using insertion sort.

    Parameters
    ----------
    arr : list or ndarray
        The sequence to sort.  Converted to a plain list internally.
    event_bus : EventBus, optional
        If provided, ``insertion_sort_step`` events are emitted so the
        dashboard can animate the sort.
    emit_every : int
        Emit a visualization event every *emit_every* swaps to avoid
        flooding the event bus on large inputs.
    comparisons : list[int], optional
        A single-element list ``[count]`` used as a mutable counter for
        the total number of comparisons.  Mutated in place.

    Returns
    -------
    list
        The sorted list (same object that was sorted in place).
    """
    result = list(arr)
    n = len(result)
    step = 0

    for i in range(1, n):
        key = result[i]
        j = i - 1
        while j >= 0 and result[j] > key:
            if comparisons is not None:
                comparisons[0] += 1
            result[j + 1] = result[j]
            j -= 1
            step += 1

            if event_bus is not None and step % emit_every == 0:
                event_bus.emit(
                    "insertion_sort_step",
                    indices=(j + 1, i),
                    array_state=list(result),
                )

        result[j + 1] = key
        if comparisons is not None:
            comparisons[0] += 1  # final failing comparison

    return result
