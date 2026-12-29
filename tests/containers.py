"""Pinned container images — the single source of truth for the Docker tier.

CLAUDE.md rule: image versions are pinned in one place per dependency; never
as ad-hoc strings scattered across tests. ``docker-compose.yml`` (local dev
infra) is validated against the constants below by
``tests/unit/test_compose_tags.py``, so "works in test" and "works locally"
mean the same thing.

When the Docker daemon is unreachable (e.g. the user is not in the ``docker``
group), the session fixtures below skip gracefully — contract suites that are
parameterized over fake + real still run their fake leg, so the everyday
quality gate stays green without Docker.
"""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from testcontainers.community.postgres import PostgresContainer
    from testcontainers.community.qdrant import QdrantContainer

# --- Pinned image tags (Docker Hub). Bump here only; Renovate/Dependabot. ---
# Qdrant server image matches the qdrant-client version in uv.lock.
QDRANT_IMAGE = "qdrant/qdrant:v1.21.0"
# Postgres image for the metrics-repository tier of tests/contracts.
POSTGRES_IMAGE = "postgres:16.16-alpine"

# Credentials for the ephemeral Postgres container. Test-only values, never
# production secrets (CLAUDE.md: secrets live in the deploy secret store).
POSTGRES_USER = "postgres"
POSTGRES_PASSWORD = "postgres"
POSTGRES_DB = "rag_metrics"

# Metrics tables created by PostgresMetricsRepository.initialize_schema().
# Pinned here so the contract suite can guarantee clean state per test and
# detect drift against the adapter's DDL (tests/contracts asserts it).
POSTGRES_TABLES = (
    "rag_retrieval_metrics",
    "rag_generation_metrics",
    "rag_full_metrics",
    "rag_chunking_metrics",
    "rag_chunking_metrics_manual",
    "rag_cost_metrics",
)

DOCKER_UNAVAILABLE_HINT = (
    "Docker daemon unreachable — Testcontainers tier skipped. "
    "To run it: sudo usermod -aG docker $USER, then re-login."
)


def docker_available() -> bool:
    """True when the Docker daemon answers a ping (Testcontainers tier can run)."""
    try:
        import docker

        docker.from_env().ping()
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def qdrant_container() -> Iterator["QdrantContainer"]:
    """Session-scoped Qdrant server; one container per test session (ryuk reaps it)."""
    if not docker_available():
        pytest.skip(DOCKER_UNAVAILABLE_HINT)
    from testcontainers.community.qdrant import QdrantContainer

    with QdrantContainer(image=QDRANT_IMAGE) as container:
        yield container


@pytest.fixture(scope="session")
def postgres_container() -> Iterator["PostgresContainer"]:
    """Session-scoped Postgres server for the metrics-repository contract tier."""
    if not docker_available():
        pytest.skip(DOCKER_UNAVAILABLE_HINT)
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(
        image=POSTGRES_IMAGE,
        username=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
        dbname=POSTGRES_DB,
    ) as container:
        yield container


def qdrant_url(container: "QdrantContainer") -> str:
    """REST URL of the running Qdrant container (host-mapped port)."""
    host = container.get_container_host_ip()
    port = container.get_exposed_port(6333)
    return f"http://{host}:{port}"


def postgres_env(container: "PostgresContainer") -> dict[str, str]:
    """METRICS_DB_* environment variables pointing at the running Postgres
    container — the values ``PostgresConfig.get_connection_params`` reads."""
    return {
        "METRICS_DB_HOST": container.get_container_host_ip(),
        "METRICS_DB_PORT": str(container.get_exposed_port(5432)),
        "METRICS_DB_NAME": POSTGRES_DB,
        "METRICS_DB_USER": POSTGRES_USER,
        "METRICS_DB_PASSWORD": POSTGRES_PASSWORD,
    }
