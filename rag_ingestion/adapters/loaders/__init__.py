"""Data-source loader adapters (DocumentLoader port)."""

from rag_ingestion.adapters.loaders.local_file import DataLoaderLocalFileLoader
from rag_ingestion.adapters.loaders.s3_file import DataLoaderS3FileLoader
from rag_ingestion.adapters.loaders.s3_service import DataLoaderS3Service

__all__ = ["DataLoaderLocalFileLoader", "DataLoaderS3FileLoader", "DataLoaderS3Service"]
