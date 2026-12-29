from .models import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    MetricsStats,
    RetrievalMetrics,
)
from .repository_factory import MetricsRepositoryFactory
from .repository_interface import IMetricsRepository


# Convenience functions
def get_repository(storage_type: str | None = None) -> IMetricsRepository:
    """Get the repository (singleton)"""
    return MetricsRepositoryFactory.get_singleton(storage_type)


def create_repository(storage_type: str | None = None, **kwargs) -> IMetricsRepository:
    """Create a new repository instance"""
    return MetricsRepositoryFactory.create(storage_type, **kwargs)


__all__ = [
    "ChunkingRunMetrics",
    "CostMetrics",
    "FullRAGMetrics",
    "GenerationMetrics",
    "IMetricsRepository",
    "MetricsRepositoryFactory",
    "MetricsStats",
    "RetrievalMetrics",
    "create_repository",
    "get_repository",
]
