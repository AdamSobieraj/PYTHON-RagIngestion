import logging
from importlib import import_module

from rag_ingestion.config_loader import get_env

from .repository_interface import IMetricsRepository

logger = logging.getLogger(__name__)


class MetricsRepositoryFactory:
    """
    Factory for creating the appropriate repository based on ENV.

    Supported types:
    - postgres: PostgreSQL
    - file: JSONL file storage
    - (extensible: mysql, mongodb, redis, etc.)
    """

    _instance: IMetricsRepository | None = None

    @staticmethod
    def _load_postgres_repository_class():
        module = import_module("rag_ingestion.adapters.metrics.repository_postgres")
        return module.PostgresMetricsRepository

    @staticmethod
    def _load_file_repository_class():
        module = import_module("rag_ingestion.adapters.metrics.repository_file")
        return module.FileMetricsRepository

    @classmethod
    def create(cls, storage_type: str | None = None, **kwargs) -> IMetricsRepository:
        """
        Create a repository based on the storage type

        Args:
            storage_type: Storage type ("postgres", "file") or None (from ENV)
            **kwargs: Additional parameters (e.g. file_path for file storage)

        Returns:
            IMetricsRepository: Instance of the appropriate repository

        Raises:
            ValueError: If the storage type is unknown
        """
        if storage_type is None:
            storage_type = get_env("METRICS_STORAGE_TYPE", "file").lower()

        logger.info(f"Creating metrics repository: type={storage_type}")

        if storage_type == "postgres":
            postgres_repository_class = cls._load_postgres_repository_class()
            return postgres_repository_class()

        elif storage_type == "file":
            file_path = kwargs.get("file_path") or get_env("RAG_METRICS_FILE", "rag_metrics.jsonl")
            return cls._load_file_repository_class()(file_path)

        else:
            raise ValueError(f"Unknown storage type: {storage_type}. Supported: postgres, file")

    @classmethod
    def get_singleton(cls, storage_type: str | None = None) -> IMetricsRepository:
        """
        Get the singleton repository instance.

        On the first call it creates the instance and ensures the schema exists
        (idempotent), so a fresh database self-initializes on first use without a
        manual ``init_metrics_db`` step. Later calls return the same instance
        without re-initializing.
        """
        if cls._instance is None:
            repository = cls.create(storage_type)
            if not repository.initialize_schema():
                logger.warning(
                    "Metrics schema initialization did not report success; "
                    "metric writes are best-effort and may fail until the store is reachable."
                )
            cls._instance = repository
        return cls._instance

    @classmethod
    def reset_singleton(cls):
        """Force a singleton reset (useful in tests)"""
        if cls._instance:
            cls._instance.close()
        cls._instance = None
