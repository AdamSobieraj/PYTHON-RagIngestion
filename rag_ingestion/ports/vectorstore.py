"""VectorStore port — vector database abstraction.

Implementations: ``adapters.vectorstore.qdrant.QdrantDatabaseStore`` and
in-memory fakes in tests. Swapping the vector database must require a new
adapter + a config value, with zero changes in orchestration code.
"""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class VectorStore(Protocol):
    """Count, bulk-insert and search vectors."""

    def count(self) -> int:
        """Returns the number of vectors in the collection."""
        ...

    def insert_batch(self, items: list[dict[str, Any]]) -> None:
        """Inserts a batch of documents.

        items: list of dictionaries containing keys 'text', 'vector',
        'metadata' (and optionally 'sparse').
        """
        ...

    def search(self, query_vector: list[float], limit: int = 3) -> list[dict[str, Any]]:
        """Searches for similar vectors.

        Returns a list of results (dictionaries with 'text', 'metadata'
        and 'score').
        """
        ...
