"""Shared test fixtures.

Container fixtures are re-exported from ``tests.containers`` so pytest picks
them up for every test tier; the pinned image tags live there only (one place
per dependency — CLAUDE.md).
"""

from tests.containers import (  # noqa: F401 — pytest fixtures must be re-exported here
    postgres_container,
    qdrant_container,
)
