"""Metrics storage adapters (``IMetricsRepository`` implementations).

Concrete ``MetricsRepository`` adapters:
- ``repository_file`` — JSONL file store (no third-party dependency; always available)
- ``repository_postgres`` — PostgreSQL via psycopg2 (optional dependency)

``rag_ingestion.metrics.repository_factory`` selects the concrete adapter from
``METRICS_STORAGE_TYPE`` and imports ``repository_postgres`` lazily so the
optional psycopg2 dependency is not forced on file-storage users.
"""
