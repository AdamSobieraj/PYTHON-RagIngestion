"""Architecture boundary tests (CLAUDE.md: configuration rules).

Rule: ``rag_ingestion/config_loader.py`` is the ONLY module that touches
``os.environ`` / ``os.getenv`` for library code. Everything else reads env
through ``config_loader.get_env``. The CLI scripts under ``tools/`` and
``manual_metrics/`` are a documented boundary (entry points, not libraries)
and are excluded from the scan.
"""

from __future__ import annotations

import pathlib

import pytest

PKG_DIR = pathlib.Path(__file__).resolve().parents[2] / "rag_ingestion"
BOUNDARY_FILES = {"config_loader.py"}
BOUNDARY_DIRS = {"tools", "manual_metrics"}
FORBIDDEN = ("os.getenv", "os.environ")


def _library_files() -> list[pathlib.Path]:
    files = []
    for path in sorted(PKG_DIR.rglob("*.py")):
        rel_parts = path.relative_to(PKG_DIR).parts
        if rel_parts[0] in BOUNDARY_DIRS:
            continue
        if path.name in BOUNDARY_FILES:
            continue
        files.append(path)
    assert files, "scan found no library files — boundary test is vacuous"
    return files


def test_only_config_loader_reads_environ() -> None:
    offenders = []
    for path in _library_files():
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN:
            if token in text:
                offenders.append(f"{path.relative_to(PKG_DIR)}:{token}")
    assert not offenders, (
        f"env reads must go through rag_ingestion.config_loader.get_env; found: {offenders}"
    )


def test_get_env_reads_env_with_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from rag_ingestion.config_loader import get_env

    monkeypatch.setenv("BOUNDARY_TEST_VAR", "value")
    assert get_env("BOUNDARY_TEST_VAR") == "value"
    assert get_env("BOUNDARY_TEST_VAR_MISSING", "fallback") == "fallback"
    assert get_env("BOUNDARY_TEST_VAR_MISSING") is None
