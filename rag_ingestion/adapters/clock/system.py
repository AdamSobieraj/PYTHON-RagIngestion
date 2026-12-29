"""System clock adapter — the only place calling datetime.now() for
orchestration/feature timestamps (time is always stored UTC).
"""

from datetime import UTC, datetime


class SystemClock:
    """Real system time, timezone-aware UTC. Satisfies the Clock port
    (asserted structurally in tests/unit/test_ports.py)."""

    def now_utc(self) -> datetime:
        return datetime.now(UTC)

    def now_ms(self) -> int:
        return int(datetime.now(UTC).timestamp() * 1000)
