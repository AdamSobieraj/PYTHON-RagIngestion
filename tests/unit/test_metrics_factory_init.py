"""Unit tests: MetricsRepositoryFactory self-initializes the schema.

A fresh database (e.g. after ``docker compose down -v``) must self-initialize
on first use, so ingestion can run without a manual ``init_metrics_db`` step.
"""

from __future__ import annotations

import pytest

from rag_ingestion.metrics import get_repository
from rag_ingestion.metrics.repository_factory import MetricsRepositoryFactory


class _RecordingRepo:
    """Minimal stand-in that records schema-init calls and reports a status."""

    def __init__(self, init_ok: bool = True) -> None:
        self.init_calls = 0
        self._init_ok = init_ok
        self.closed = False

    def initialize_schema(self) -> bool:
        self.init_calls += 1
        return self._init_ok

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_singleton() -> None:
    """Every test starts and ends with a clean singleton."""
    MetricsRepositoryFactory.reset_singleton()
    yield
    MetricsRepositoryFactory.reset_singleton()


@pytest.fixture
def repo(monkeypatch: pytest.MonkeyPatch) -> _RecordingRepo:
    instance = _RecordingRepo()

    def _create(_storage_type: str | None = None, **_kwargs: object) -> _RecordingRepo:
        return instance

    monkeypatch.setattr(MetricsRepositoryFactory, "create", staticmethod(_create))
    return instance


def test_get_repository_ensures_schema_once(repo: _RecordingRepo) -> None:
    first = get_repository()
    second = get_repository()
    # Singleton: one instance...
    assert first is second
    # ...and the schema is ensured exactly once, not on every access.
    assert repo.init_calls == 1


def test_get_repository_returns_repo_even_if_init_reports_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _RecordingRepo(init_ok=False)

    def _create(_storage_type: str | None = None, **_kwargs: object) -> _RecordingRepo:
        return repo

    monkeypatch.setattr(MetricsRepositoryFactory, "create", staticmethod(_create))
    # Metrics are best-effort: a failed init must not drop the instance.
    assert get_repository() is repo
