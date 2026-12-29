"""MetricsRepository port contract suite — parameterized over all implementations.

Implementations under test (CLAUDE.md: one suite run against fake + real):
- ``adapters.metrics.repository_file.FileMetricsRepository`` (JSONL, always runs)
- ``adapters.metrics.repository_postgres.PostgresMetricsRepository`` (real Postgres
  from Testcontainers; the suite skips when the Docker daemon is unreachable)

The suite asserts only port-level behaviour shared by every implementation —
schema init, connection check, insert/read round-trips — never vendor SQL.
"""

import uuid
from collections.abc import Iterator

import pytest

from rag_ingestion.adapters.metrics.repository_file import FileMetricsRepository
from rag_ingestion.adapters.metrics.repository_postgres import PostgresMetricsRepository
from rag_ingestion.metrics.models import GenerationMetrics, RetrievalMetrics
from rag_ingestion.ports.metrics import MetricsRepository
from tests.containers import POSTGRES_TABLES, docker_available, postgres_env

COLLECTION = "contract-suite"


def _retrieval_metrics(query: str) -> RetrievalMetrics:
    return RetrievalMetrics(
        query=query,
        collection_name=COLLECTION,
        num_results=2,
        top_scores=[0.9, 0.5],
        avg_score=0.7,
        latency_ms=12,
        timestamp="2026-01-01T00:00:00+00:00",
        strategy="dense",
    )


@pytest.fixture(params=["file", "postgres"])
def repo(request: pytest.FixtureRequest, tmp_path, monkeypatch) -> Iterator[MetricsRepository]:
    """The repository under test; the 'postgres' leg skips without a Docker daemon."""
    if request.param == "postgres":
        if not docker_available():
            pytest.skip("Docker daemon unreachable — Testcontainers tier skipped")
        container = request.getfixturevalue("postgres_container")
        for key, value in postgres_env(container).items():
            monkeypatch.setenv(key, value)
        repository: MetricsRepository = PostgresMetricsRepository()
        repository.initialize_schema()
        # Clean state per test (CLAUDE.md): truncate before each postgres test.
        _truncate_postgres(postgres_env(container))
    else:
        repository = FileMetricsRepository(file_path=str(tmp_path / "rag_metrics.jsonl"))
    yield repository
    repository.close()


def _truncate_postgres(env: dict[str, str]) -> None:
    """Empty every metrics table so tests never see each other's rows."""
    import psycopg2

    conn = psycopg2.connect(
        host=env["METRICS_DB_HOST"],
        port=int(env["METRICS_DB_PORT"]),
        dbname=env["METRICS_DB_NAME"],
        user=env["METRICS_DB_USER"],
        password=env["METRICS_DB_PASSWORD"],
    )
    try:
        with conn, conn.cursor() as cursor:
            cursor.execute("TRUNCATE " + ", ".join(POSTGRES_TABLES) + " RESTART IDENTITY")
    finally:
        conn.close()


class TestMetricsRepositoryContract:
    """Behaviour every MetricsRepository implementation must exhibit."""

    def test_satisfies_port(self, repo: MetricsRepository) -> None:
        assert isinstance(repo, MetricsRepository)

    def test_initialize_schema(self, repo: MetricsRepository) -> None:
        assert repo.initialize_schema() is True

    def test_test_connection(self, repo: MetricsRepository) -> None:
        assert repo.test_connection() is True

    def test_retrieval_round_trip(self, repo: MetricsRepository) -> None:
        query = f"query-{uuid.uuid4().hex}"
        assert repo.insert_retrieval_metrics(_retrieval_metrics(query)) is not None
        rows = repo.get_retrieval_metrics(limit=10, collection_name=COLLECTION)
        matching = [row for row in rows if row["query"] == query]
        assert len(matching) == 1
        row = matching[0]
        assert row["collection_name"] == COLLECTION
        assert row["num_results"] == 2
        assert row["latency_ms"] == 12

    def test_generation_round_trip(self, repo: MetricsRepository) -> None:
        query = f"query-{uuid.uuid4().hex}"
        metrics = GenerationMetrics(query=query, answer="answer", latency_ms=7)
        assert repo.insert_generation_metrics(metrics) is not None
        rows = repo.get_generation_metrics(limit=100)
        matching = [row for row in rows if row["query"] == query]
        assert len(matching) == 1
        assert matching[0]["answer"] == "answer"

    def test_close_is_safe(self, repo: MetricsRepository) -> None:
        repo.close()
        repo.close()  # idempotent teardown must not raise


def test_postgres_table_names_match_schema() -> None:
    """The pinned table list in tests/containers.py matches the adapter's DDL."""
    import inspect

    from rag_ingestion.adapters.metrics import repository_postgres

    source = inspect.getsource(repository_postgres)
    for table in POSTGRES_TABLES:
        assert f"CREATE TABLE IF NOT EXISTS {table}" in source
