"""VectorStore port contract suite — parameterized over all implementations.

Implementations under test (CLAUDE.md: one suite run against fake + real):
- ``tests.fakes.InMemoryVectorStore`` (in-memory fake, always runs)
- ``adapters.vectorstore.qdrant.QdrantDatabaseStore`` (real Qdrant server
  from Testcontainers; the suite skips when the Docker daemon is unreachable)

The suite asserts only port-level behaviour — never vendor specifics — so a
storage-vendor swap must not require changes here.
"""

import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from rag_ingestion.adapters.vectorstore.qdrant import QdrantDatabaseStore
from rag_ingestion.ports.vectorstore import VectorStore
from tests.containers import docker_available, qdrant_url
from tests.fakes import InMemoryVectorStore

VECTOR_SIZE = 4


def _item(vector: list[float], text: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """One point in the shape the port's insert_batch accepts."""
    metadata: dict[str, Any] = {"phrase_metadata_id": uuid.uuid4().hex, "source": "contract"}
    if extra:
        metadata.update(extra)
    return {"vector": vector, "text": text, "metadata": metadata}


@pytest.fixture(params=["memory", "qdrant"])
def store(request: pytest.FixtureRequest) -> Iterator[VectorStore]:
    """The store under test; the 'qdrant' leg skips without a Docker daemon."""
    if request.param == "qdrant":
        if not docker_available():
            pytest.skip("Docker daemon unreachable — Testcontainers tier skipped")
        container = request.getfixturevalue("qdrant_container")
        collection = f"contract_{uuid.uuid4().hex}"  # clean state: fresh collection per test
        qdrant_store = QdrantDatabaseStore(
            url=qdrant_url(container),
            api_key=None,
            collection_name=collection,
            vector_size=VECTOR_SIZE,
        )
        yield qdrant_store
    else:
        yield InMemoryVectorStore()


class TestVectorStoreContract:
    """Behaviour every VectorStore implementation must exhibit."""

    def test_satisfies_port(self, store: VectorStore) -> None:
        assert isinstance(store, VectorStore)

    def test_starts_empty(self, store: VectorStore) -> None:
        assert store.count() == 0

    def test_insert_batch_increments_count(self, store: VectorStore) -> None:
        items = [_item([1.0, 0.0, 0.0, 0.0], "alpha"), _item([0.0, 1.0, 0.0, 0.0], "beta")]
        store.insert_batch(items)
        assert store.count() == 2

    def test_insert_empty_batch_is_noop(self, store: VectorStore) -> None:
        store.insert_batch([])
        assert store.count() == 0

    def test_upsert_replaces_same_point_id(self, store: VectorStore) -> None:
        shared_id = uuid.uuid4().hex
        first = _item([1.0, 0.0, 0.0, 0.0], "v1", {"phrase_metadata_id": shared_id})
        second = _item([0.0, 1.0, 0.0, 0.0], "v2", {"phrase_metadata_id": shared_id})
        store.insert_batch([first])
        store.insert_batch([second])
        assert store.count() == 1
        results = store.search([0.0, 1.0, 0.0, 0.0], limit=1)
        assert results[0]["text"] == "v2"

    def test_search_returns_consistent_result_shape(self, store: VectorStore) -> None:
        store.insert_batch([_item([1.0, 0.0, 0.0, 0.0], "alpha")])
        results = store.search([1.0, 0.0, 0.0, 0.0], limit=1)
        assert len(results) == 1
        result = results[0]
        assert set(result) >= {"text", "metadata", "score"}
        assert isinstance(result["text"], str)
        assert isinstance(result["metadata"], dict)
        assert isinstance(result["score"], float)
        assert result["metadata"]["source"] == "contract"

    def test_search_ranks_nearest_first(self, store: VectorStore) -> None:
        store.insert_batch(
            [
                _item([1.0, 0.0, 0.0, 0.0], "near"),
                _item([0.0, 0.0, 1.0, 0.0], "far"),
            ]
        )
        results = store.search([1.0, 0.0, 0.0, 0.0], limit=2)
        assert [r["text"] for r in results] == ["near", "far"]
        # Scores must be non-increasing (cosine similarity: higher = closer).
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_exact_match_scores_one(self, store: VectorStore) -> None:
        store.insert_batch([_item([1.0, 0.0, 0.0, 0.0], "alpha")])
        results = store.search([1.0, 0.0, 0.0, 0.0], limit=1)
        assert results[0]["score"] == pytest.approx(1.0, abs=1e-6)

    def test_search_respects_limit(self, store: VectorStore) -> None:
        items = [_item([float(i), 0.0, 0.0, 0.0], f"doc{i}") for i in range(1, 6)]
        store.insert_batch(items)
        results = store.search([1.0, 0.0, 0.0, 0.0], limit=3)
        assert len(results) == 3
