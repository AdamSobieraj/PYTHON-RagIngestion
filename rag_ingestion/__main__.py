"""Entry point: ``python -m rag_ingestion`` runs the ETL ingestion pipeline.

It loads the knowledge-base configuration (Qdrant + embeddings), ingests the
corpus and populates the vector store.  Experiments live under
``rag_ingestion.manual_metrics`` (run with ``python -m rag_ingestion.manual_metrics.run_experiments``).
"""

from .KnowledgeBaseIngestion import main

if __name__ == "__main__":
    main()
