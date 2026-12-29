"""Port interfaces (hexagonal architecture).

This package contains typing.Protocol definitions only — zero infrastructure
imports (no boto3, qdrant_client, psycopg2, httpx). Concrete implementations
live in ``rag_ingestion.adapters``; the composition root
(``rag_ingestion.InitialConfig``) is the only place that binds adapters to
ports.

Note on data contracts: port signatures reference ``langchain_core`` types
(``Document``) behind ``TYPE_CHECKING`` guards. langchain_core is treated as
a pure data-contract library (the same category as pydantic), not as
infrastructure.
"""

from rag_ingestion.ports.clock import Clock
from rag_ingestion.ports.documents import DocumentLoader
from rag_ingestion.ports.embeddings import EmbeddingProvider
from rag_ingestion.ports.errors import (
    ConfigurationError,
    ConflictError,
    NotFoundError,
    RagIngestionError,
    TransientError,
    ValidationError,
)
from rag_ingestion.ports.metrics import MetricsRepository
from rag_ingestion.ports.vectorstore import VectorStore

__all__ = [
    "Clock",
    "ConfigurationError",
    "ConflictError",
    "DocumentLoader",
    "EmbeddingProvider",
    "MetricsRepository",
    "NotFoundError",
    "RagIngestionError",
    "TransientError",
    "ValidationError",
    "VectorStore",
]
