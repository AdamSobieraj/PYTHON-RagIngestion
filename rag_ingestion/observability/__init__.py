"""Observability: PII masking (pure logic) and central logging setup."""

from rag_ingestion.observability.logging_setup import setup_logging
from rag_ingestion.observability.masking import mask_text

__all__ = ["mask_text", "setup_logging"]
