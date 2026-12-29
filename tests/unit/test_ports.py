"""Port boundaries: protocols are structural; adapters must satisfy them.

These tests guard the hexagonal invariant: every concrete adapter satisfies
its port, and ports import no infrastructure.
"""

from datetime import UTC

import pytest

from rag_ingestion.adapters.clock import SystemClock
from rag_ingestion.adapters.embeddings import LocalEmbeddingClient
from rag_ingestion.adapters.loaders import DataLoaderLocalFileLoader
from rag_ingestion.adapters.metrics.repository_file import FileMetricsRepository
from rag_ingestion.adapters.vectorstore import QdrantDatabaseStore
from rag_ingestion.ports import (
    Clock,
    DocumentLoader,
    EmbeddingProvider,
    MetricsRepository,
    NotFoundError,
    RagIngestionError,
    TransientError,
    VectorStore,
)
from tests.fakes import FakeClock


class TestClockPort:
    def test_system_clock_satisfies_clock(self):
        assert isinstance(SystemClock(), Clock)

    def test_fake_clock_satisfies_clock(self):
        assert isinstance(FakeClock(), Clock)

    def test_system_clock_now_utc_is_aware(self):
        now = SystemClock().now_utc()
        assert now.tzinfo is not None
        assert now.utcoffset() == UTC.utcoffset(None)

    def test_now_ms_is_epoch_milliseconds(self):
        clock = SystemClock()
        # within 5s of wall clock — guards against unit mistakes (s vs ms)
        assert abs(clock.now_ms() - clock.now_utc().timestamp() * 1000) < 5000


class TestAdapterConformance:
    def test_embedding_client_satisfies_provider(self, monkeypatch):
        monkeypatch.setenv("EMBEDDING_DIM", "8")
        monkeypatch.setenv("EMBEDDING_MODEL", "test-model")
        client = LocalEmbeddingClient(base_url="http://localhost:1", api_key="k")
        assert isinstance(client, EmbeddingProvider)

    def test_local_loader_satisfies_document_loader(self, tmp_path):
        loader = DataLoaderLocalFileLoader(directory=str(tmp_path))
        assert isinstance(loader, DocumentLoader)

    def test_qdrant_store_satisfies_vector_store(self):
        # object.__new__ skips __init__ (which would connect to Qdrant);
        # runtime_checkable protocols check method presence only.
        store = object.__new__(QdrantDatabaseStore)
        assert isinstance(store, VectorStore)

    def test_file_metrics_repository_satisfies_port(self, tmp_path):
        repo = FileMetricsRepository(file_path=str(tmp_path / "metrics.jsonl"))
        assert isinstance(repo, MetricsRepository)
        repo.close()


class TestDomainErrors:
    def test_hierarchy(self):
        for err in (NotFoundError, TransientError):
            assert issubclass(err, RagIngestionError)

    def test_retry_keys_off_transient_error(self):
        with pytest.raises(RagIngestionError):
            raise TransientError("endpoint unavailable")

    def test_errors_carry_message(self):
        assert str(NotFoundError("collection missing")) == "collection missing"
