"""Clock port contract suite — parameterized over all implementations.

CLAUDE.md: every port has a shared contract suite run against the fake and
the real implementation. Additional port contract suites (VectorStore,
DocumentLoader, MetricsRepository) land with the Testcontainers tier (Faza 4).
"""

from datetime import UTC, datetime

import pytest

from rag_ingestion.adapters.clock import SystemClock
from rag_ingestion.ports import Clock
from tests.fakes import FakeClock


@pytest.fixture(params=["system", "fake"])
def clock(request: pytest.FixtureRequest) -> Clock:
    if request.param == "system":
        return SystemClock()
    return FakeClock(datetime(2026, 1, 1, tzinfo=UTC))


class TestClockContract:
    def test_satisfies_port(self, clock: Clock):
        assert isinstance(clock, Clock)

    def test_now_utc_is_timezone_aware(self, clock: Clock):
        assert clock.now_utc().tzinfo is not None

    def test_now_ms_matches_now_utc(self, clock: Clock):
        # fake clock: exact; system clock: within 5s (no sleep, just two reads)
        assert abs(clock.now_ms() - clock.now_utc().timestamp() * 1000) < 5000


class TestFakeClockDeterminism:
    def test_advance_is_deterministic(self):
        clock = FakeClock(datetime(2026, 1, 1, tzinfo=UTC))
        first = clock.now_utc()
        clock.advance(seconds=90)
        assert (clock.now_utc() - first).total_seconds() == 90

    def test_no_wall_clock_dependency(self):
        clock = FakeClock(datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC))
        assert clock.now_utc().year == 2026
        assert clock.now_ms() == int(datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC).timestamp() * 1000)
