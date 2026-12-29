"""MetricsRepository port — metrics storage abstraction.

Mirrors ``rag_ingestion.metrics.repository_interface.IMetricsRepository``
(kept as an ABC inside the metrics subpackage for historical reasons; both
describe the same structure, and tests/unit/test_ports.py asserts the
concrete repositories satisfy this port). Model types are referenced only
behind a ``TYPE_CHECKING`` guard to keep this module free of runtime
imports from other packages.
"""

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from rag_ingestion.metrics.models import (
        ChunkingRunMetrics,
        CostMetrics,
        FullRAGMetrics,
        GenerationMetrics,
        MetricsStats,
        RetrievalMetrics,
    )


@runtime_checkable
class MetricsRepository(Protocol):
    """Storage for retrieval/generation/chunking/cost metrics.

    Implementations: ``adapters.metrics.repository_postgres`` (PostgreSQL) and
    ``adapters.metrics.repository_file`` (JSONL), selected by the factory based on
    configuration (``METRICS_STORAGE_TYPE``).
    """

    def initialize_schema(self) -> bool:
        """Initialize the database schema (create tables/collections)."""
        ...

    def test_connection(self) -> bool:
        """Test the database connection."""
        ...

    def insert_retrieval_metrics(self, metrics: "RetrievalMetrics") -> int | None:
        """Insert retrieval metrics; returns the new record ID or None."""
        ...

    def insert_generation_metrics(
        self, metrics: "GenerationMetrics", retrieval_id: int | None = None
    ) -> int | None:
        """Insert generation metrics; returns the new record ID or None."""
        ...

    def insert_full_metrics(self, metrics: "FullRAGMetrics") -> int | None:
        """Insert full RAG pipeline metrics; returns ID or None."""
        ...

    def get_retrieval_metrics(
        self,
        limit: int = 100,
        collection_name: str | None = None,
        hours: int | None = None,
        strategy: str | None = None,
    ) -> list[dict[str, Any]]:
        """Get retrieval metrics (filtered by collection/time/strategy)."""
        ...

    def get_aggregated_stats(
        self, hours: int | None = 24, collection_name: str | None = None
    ) -> "MetricsStats":
        """Get aggregated statistics for a time range."""
        ...

    def insert_chunking_metrics(self, metrics: "ChunkingRunMetrics") -> int | None:
        """Insert chunking metrics (experiments E1-E4); returns ID or None."""
        ...

    def insert_chunking_metrics_manual(self, metrics: "ChunkingRunMetrics") -> int | None:
        """Insert manual chunking metrics into the manual table."""
        ...

    def get_chunking_metrics_manual(
        self, limit: int = 100, experiment_id: str | None = None, strategy: str | None = None
    ) -> list[dict[str, Any]]:
        """Get manual chunking metrics (experiments E1-E4)."""
        ...

    def insert_cost_metrics(self, metrics: "CostMetrics") -> int | None:
        """Insert cost metrics (token usage + cost per model/section)."""
        ...

    def get_cost_metrics(
        self, limit: int = 100, section: str | None = None, model: str | None = None
    ) -> list[dict[str, Any]]:
        """Get cost metrics (filtered by section/model)."""
        ...

    def get_generation_metrics(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get generation metrics."""
        ...

    def get_chunking_metrics(
        self, limit: int = 100, experiment_id: str | None = None, strategy: str | None = None
    ) -> list[dict[str, Any]]:
        """Get chunking metrics."""
        ...

    def close(self) -> None:
        """Close database connections."""
        ...
