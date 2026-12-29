"""Adapter implementations (hexagonal architecture).

This is the only place where infrastructure libraries are imported
(boto3, qdrant_client, psycopg2, httpx, langchain_openai). Every adapter
implements a port from ``rag_ingestion.ports``; the composition root
(``rag_ingestion.InitialConfig``) selects concrete adapters by configuration.
"""
