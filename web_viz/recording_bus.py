"""
Recording event bus — captures all algorithm events for web replay.

Extends the existing EventBus to intercept every ``emit`` call and
store a JSON-serializable record of {type, timestamp, payload}.
The algorithm runs unchanged; we just eavesdrop on its events.
"""

from __future__ import annotations

import time
import numpy as np

from events.event_bus import EventBus


class RecordingBus(EventBus):
    """EventBus subclass that records every emitted event."""

    def __init__(self):
        super().__init__()
        self.recorded_events: list[dict] = []
        self._t0 = time.perf_counter()

    # Override emit to record before dispatching
    def emit(self, event: str, **payload) -> None:
        ts = (time.perf_counter() - self._t0) * 1000
        record = {
            "type": event,
            "ts": round(ts, 2),
            "payload": self._sanitize(payload),
        }
        self.recorded_events.append(record)
        super().emit(event, **payload)

    def to_dict(self) -> list[dict]:
        return self.recorded_events

    # ------------------------------------------------------------------
    # Numpy → native Python conversion
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize(obj):
        """Recursively convert numpy types to native Python."""
        if isinstance(obj, dict):
            return {k: RecordingBus._sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [RecordingBus._sanitize(x) for x in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj
