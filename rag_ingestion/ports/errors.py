"""Domain errors raised by application logic.

Adapters translate vendor/library exceptions (boto3, qdrant_client, psycopg2,
httpx) into these domain errors at the boundary. Retry logic keys off
``TransientError`` (exponential backoff + jitter belongs in the adapter, not
in features).
"""


class RagIngestionError(Exception):
    """Base class for all domain errors in this service."""


class NotFoundError(RagIngestionError):
    """A requested entity (collection, object, metric record) does not exist."""


class ConflictError(RagIngestionError):
    """The mutation conflicts with existing state (e.g. duplicate import)."""


class ValidationError(RagIngestionError):
    """Domain-level validation failure.

    Distinct from ``pydantic.ValidationError`` (contract validation at the
    boundary); this one signals a domain rule violation raised by services.
    """


class TransientError(RagIngestionError):
    """Temporary failure (network, throttling, DB unavailable).

    Retry logic keys off this error: transient failures may succeed on a
    later attempt; permanent ones must not be retried.
    """


class ConfigurationError(RagIngestionError):
    """Misconfiguration detected at startup (fail fast, never silently)."""
