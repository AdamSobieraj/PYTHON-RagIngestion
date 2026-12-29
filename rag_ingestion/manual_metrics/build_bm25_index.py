"""
Build the BM25 sparse (keyword) index for a Qdrant collection.

Post-ingestion pass: scroll the collection, build the BM25 statistics
(domain module ``rag_ingestion.Bm25Index``), save the index JSON, and
write the per-point sparse weights through the Qdrant adapter
(``rag_ingestion.adapters.vectorstore.build_sparse_vectors``).

Usage:
    python -m rag_ingestion.manual_metrics.build_bm25_index <collection_name>
"""

import argparse
import logging
import sys

from rag_ingestion.Bm25Index import PROJECT_ROOT
from rag_ingestion.config_loader import get_env
from rag_ingestion.observability import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the BM25 sparse index for a Qdrant collection."
    )
    parser.add_argument("collection", help="Qdrant collection name")
    args = parser.parse_args()

    setup_logging()

    from dotenv import load_dotenv
    from qdrant_client import QdrantClient

    from rag_ingestion.adapters.vectorstore import build_sparse_vectors

    load_dotenv(PROJECT_ROOT / ".env")
    url = get_env("QDRANT_API")
    if not url:
        logging.error("Missing QDRANT_API in .env")
        return 1

    client = QdrantClient(url=url)
    build_sparse_vectors(client, args.collection)
    return 0


if __name__ == "__main__":
    sys.exit(main())
