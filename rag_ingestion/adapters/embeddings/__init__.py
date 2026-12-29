"""Embedding provider adapters (EmbeddingProvider port)."""

from rag_ingestion.adapters.embeddings.openai_compat import LocalEmbeddingClient

__all__ = ["LocalEmbeddingClient"]
