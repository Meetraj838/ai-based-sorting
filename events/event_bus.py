"""
Lightweight synchronous pub/sub event bus.

Decouples the LearnedSort algorithm from its visualization dashboard.
The algorithm emits named events with keyword payloads; the dashboard
panels subscribe to the events they care about and update accordingly.
"""


class EventBus:
    """A synchronous publish-subscribe event bus.

    Events are dispatched inline — every subscriber callback runs to
    completion before ``emit`` returns.  This keeps the architecture
    simple and ensures that visualization updates happen at the exact
    moment the algorithm reaches a milestone.
    """

    def __init__(self):
        self._listeners: dict[str, list] = {}
        self._enabled: bool = True

    # -- public API --------------------------------------------------------

    def subscribe(self, event: str, fn) -> None:
        """Register *fn* to be called whenever *event* is emitted."""
        self._listeners.setdefault(event, []).append(fn)

    def emit(self, event: str, **payload) -> None:
        """Emit *event*, calling every registered listener with **payload**.

        If the bus is disabled (via ``set_enabled(False)``), the call is
        a no-op — useful for benchmarking without visualization overhead.
        """
        if not self._enabled:
            return
        for fn in self._listeners.get(event, []):
            fn(**payload)

    def set_enabled(self, enabled: bool) -> None:
        """Toggle event dispatching on/off."""
        self._enabled = enabled

    def clear(self) -> None:
        """Remove all listeners."""
        self._listeners.clear()
