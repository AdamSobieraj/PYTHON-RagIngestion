"""Composition root: config → concrete adapters → orchestrator.

The ONLY place where concrete adapter implementations are chosen. Which
adapter is used is selected by configuration (``data_source.type``), not by
code branches scattered across features. Adapters are injected into
``SearchKnowledgebase`` here; nothing downstream constructs an adapter.
"""

import logging

from rag_ingestion.adapters.embeddings import LocalEmbeddingClient
from rag_ingestion.adapters.vectorstore import QdrantDatabaseStore
from rag_ingestion.config_loader import get_env, get_settings

logger = logging.getLogger(__name__)

KNOWLEDGE_BASE = None


def get_knowledge_base():
    """
    Singleton Pattern: Creates or returns the existing SearchKnowledgebase instance.
    Responsible for dependency injection (Client, Store, Config).
    """
    settings = get_settings()

    global KNOWLEDGE_BASE
    if KNOWLEDGE_BASE:
        return KNOWLEDGE_BASE
    # Lazy import - prevents circular import errors
    from rag_ingestion.KnowledgebasePipeline import SearchKnowledgebase

    # 1. Data loader selection (Data Layer): selected by config value, so
    #    swapping the source requires no changes in the orchestrator.
    data_source = settings.get("data_source.type")
    if data_source == "s3":
        logger.info("Data source: s3 — using S3 loader adapter")
        from rag_ingestion.adapters.loaders import DataLoaderS3FileLoader

        data_loader = DataLoaderS3FileLoader(
            bucket_name=settings.get("s3.bucket"),
            prefix=settings.get("data_s3_source.input_path"),
        )
    else:
        logger.info("Data source: local — using local file loader adapter")
        from rag_ingestion.adapters.loaders import DataLoaderLocalFileLoader

        data_loader = DataLoaderLocalFileLoader(
            directory=settings.get("data_source.local_input_path")
        )

    # 2. Embedding dimension: OpenAI text-embedding-3-small/large = 1536,
    #    Nomic/Titan = 768. Read through the config layer (env EMBEDDING_DIM
    #    wins when set, mirroring the previous behaviour).
    try:
        emb_dim = int(get_env("EMBEDDING_DIM"))
    except (TypeError, ValueError):
        emb_dim = 1536

    # 3. Embedding adapter (its EMBEDDING_* defaults come from .env / env)
    embedding_client = LocalEmbeddingClient()

    # 4. Vector store adapter: Qdrant endpoint and API key are credentials —
    #    they live in the environment / secret store, never in committed config.
    store = QdrantDatabaseStore(
        url=get_env("QDRANT_API"),
        api_key=get_env("QDRANT_API_KEY"),
        collection_name=settings.get("vector_db.collection_name"),
        vector_size=emb_dim,
    )

    # 5. Initialization of the Main Orchestrator (adapters injected here)
    KNOWLEDGE_BASE = SearchKnowledgebase(
        client=embedding_client,
        database_store=store,
        data_loader=data_loader,
        embedding_model=get_env("EMBEDDING_MODEL"),
        force_refresh=False,  # Set True in .env or here to force a database reload
    )
    return KNOWLEDGE_BASE
