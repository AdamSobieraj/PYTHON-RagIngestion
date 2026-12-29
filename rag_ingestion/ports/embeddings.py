"""EmbeddingProvider port — text vectorization abstraction.

Implementations: ``adapters.embeddings.openai_compat.LocalEmbeddingClient``
(OpenAI-compatible HTTP endpoints: LM Studio, LocalAI, Ollama, OpenAI itself)
and in-memory fakes in tests.
"""

from typing import Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Generates embedding vectors for texts."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generates embeddings for a list of texts (batched)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generates an embedding for a single text."""
        ...
