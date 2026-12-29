"""docker-compose.yml must use the exact pinned image tags from tests/containers.py.

CLAUDE.md: the same container images back local development and the test
tier, so drift between docker-compose.yml and tests/containers.py fails the
gate instead of silently producing "works in test, broken locally".
"""

from pathlib import Path
from typing import Any

import yaml

from tests.containers import POSTGRES_IMAGE, QDRANT_IMAGE

COMPOSE_PATH = Path(__file__).resolve().parents[2] / "docker-compose.yml"


def _compose_services() -> dict[str, Any]:
    document = yaml.safe_load(COMPOSE_PATH.read_text(encoding="utf-8"))
    return document["services"]


def test_compose_images_match_pinned_tags() -> None:
    services = _compose_services()
    assert services["qdrant"]["image"] == QDRANT_IMAGE
    assert services["postgres"]["image"] == POSTGRES_IMAGE


def test_compose_exposes_default_local_ports() -> None:
    services = _compose_services()
    assert "6333:6333" in services["qdrant"]["ports"]
    assert "5432:5432" in services["postgres"]["ports"]
