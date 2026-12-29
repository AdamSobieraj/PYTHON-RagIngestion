"""Clock port — the single source of "now" for feature logic.

Time is always stored UTC. Feature/orchestration code must never call
``datetime.now()`` directly; it receives a ``Clock`` (injected by the
composition root) or uses the system clock via ``adapters.clock.SystemClock``.
"""

from datetime import datetime
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """Source of current time.

    Implementations: ``adapters.clock.SystemClock`` (production),
    in-memory fakes in tests (deterministic, no sleep-based waiting).
    """

    def now_utc(self) -> datetime:
        """Current time as a timezone-aware UTC datetime."""
        ...

    def now_ms(self) -> int:
        """Current time as epoch milliseconds (UTC)."""
        ...
