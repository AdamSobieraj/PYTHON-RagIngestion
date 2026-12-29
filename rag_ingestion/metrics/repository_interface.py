from abc import ABC, abstractmethod
from typing import Any

from .models import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    MetricsStats,
    RetrievalMetrics,
)


class IMetricsRepository(ABC):
    """
    Interface for all metrics storage implementations.

    Every database (PostgreSQL, MySQL, MongoDB, File, etc.)
    must implement all of these methods.
    """

    @abstractmethod
    def initialize_schema(self) -> bool:
        """
        Initialize the database schema (create tables/collections)

        Returns:
            bool: True on success, False on error
        """
        pass

    @abstractmethod
    def test_connection(self) -> bool:
        """
        Test the database connection

        Returns:
            bool: True if the connection works
        """
        pass

    @abstractmethod
    def insert_retrieval_metrics(self, metrics: RetrievalMetrics) -> int | None:
        """
        Insert retrieval metrics

        Args:
            metrics: RetrievalMetrics object

        Returns:
            Optional[int]: ID of the inserted record or None
        """
        pass

    @abstractmethod
    def insert_generation_metrics(
        self, metrics: GenerationMetrics, retrieval_id: int | None = None
    ) -> int | None:
        """
        Insert generation metrics

        Args:
            metrics: GenerationMetrics object
            retrieval_id: ID of the related retrieval (optional)

        Returns:
            Optional[int]: ID of the inserted record or None
        """
        pass

    @abstractmethod
    def insert_full_metrics(self, metrics: FullRAGMetrics) -> int | None:
        """
        Insert full RAG pipeline metrics

        Args:
            metrics: FullRAGMetrics object

        Returns:
            Optional[int]: ID of the inserted record or None
        """
        pass

    @abstractmethod
    def get_retrieval_metrics(
        self,
        limit: int = 100,
        collection_name: str | None = None,
        hours: int | None = None,
        strategy: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Get retrieval metrics

        Args:
            limit: Maximum number of records
            collection_name: Filter by collection (optional)
            hours: Get only the last N hours (optional)
            strategy: Filter by retrieval strategy (dense/hybrid, E5)

        Returns:
            List[Dict]: List of metrics as dictionaries
        """
        pass

    @abstractmethod
    def get_aggregated_stats(
        self, hours: int | None = 24, collection_name: str | None = None
    ) -> MetricsStats:
        """
        Get aggregated statistics

        Args:
            hours: Time range in hours
            collection_name: Filter by collection (optional)

        Returns:
            MetricsStats: Object with the statistics
        """
        pass

    @abstractmethod
    def insert_chunking_metrics(self, metrics: ChunkingRunMetrics) -> int | None:
        """
        Insert chunking metrics (experiments E1-E4)

        Args:
            metrics: ChunkingRunMetrics object

        Returns:
            Optional[int]: ID of the inserted record or None
        """
        pass

    @abstractmethod
    def insert_chunking_metrics_manual(self, metrics: ChunkingRunMetrics) -> int | None:
        """
        Insert manual chunking metrics (experiments E1-E4) into the
        rag_chunking_metrics_manual table (separate from production rows)

        Args:
            metrics: ChunkingRunMetrics object to insert
        """
        raise NotImplementedError

    def get_chunking_metrics_manual(
        self, limit: int = 100, experiment_id: str | None = None, strategy: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Get manual chunking metrics (experiments E1-E4)

        Args:
            limit: Maximum number of records
            experiment_id: Filter by experiment (optional)
            strategy: Filter by strategy (optional)
        """
        raise NotImplementedError

    def insert_cost_metrics(self, metrics: CostMetrics) -> int | None:
        """
        Insert cost metrics (token usage + cost per model/section)

        Args:
            metrics: CostMetrics object to insert
        """
        raise NotImplementedError

    def get_cost_metrics(
        self, limit: int = 100, section: str | None = None, model: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Get cost metrics

        Args:
            limit: Maximum number of records
            section: Filter by section (optional)
            model: Filter by model (optional)
        """
        raise NotImplementedError

    def get_generation_metrics(self, limit: int = 100) -> list[dict[str, Any]]:
        """
        Get generation metrics

        Args:
            limit: Maximum number of records
        """
        raise NotImplementedError

    @abstractmethod
    def get_chunking_metrics(
        self, limit: int = 100, experiment_id: str | None = None, strategy: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Get chunking metrics

        Args:
            limit: Maximum number of records
            experiment_id: Filter by experiment (optional)
            strategy: Filter by strategy (optional)

        Returns:
            List[Dict]: List of metrics as dictionaries
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Close database connections"""
        pass
