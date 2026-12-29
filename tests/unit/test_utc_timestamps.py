"""Time rules (CLAUDE.md): time is always stored UTC; naive ``datetime.now()``
(no tz argument) is banned in library code — the Clock adapter and these
enforced fixes use ``datetime.now(UTC)``.

Two kinds of checks:
- AST scan: no zero-argument ``datetime.now()`` / ``datetime.today()`` /
  ``datetime.utcnow()`` calls anywhere in ``rag_ingestion/`` (comments and
  docstrings are ignored because the scan parses the tree).
- Behaviour: timestamps produced by the metrics layer are tz-aware UTC, and
  the file repository's hours filter tolerates legacy naive rows.
"""

from __future__ import annotations

import ast
import json
import pathlib
from datetime import UTC, datetime, timedelta

PKG_DIR = pathlib.Path(__file__).resolve().parents[2] / "rag_ingestion"
NAIVE_FACTORY_NAMES = {"now", "today", "utcnow"}


def _naive_datetime_calls() -> list[str]:
    offenders = []
    for path in sorted(PKG_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr in NAIVE_FACTORY_NAMES
                and isinstance(func.value, ast.Name)
                and func.value.id == "datetime"
                and not node.args
            ):
                offenders.append(f"{path.relative_to(PKG_DIR)}:{node.lineno}")
    return offenders


def test_no_naive_datetime_now_in_package() -> None:
    offenders = _naive_datetime_calls()
    assert not offenders, f"naive datetime factories (use UTC): {offenders}"


def test_cost_metrics_default_timestamp_is_utc_aware() -> None:
    from rag_ingestion.metrics.models import CostMetrics

    metrics = CostMetrics(
        model="m", section="embedding", input_tokens=1, output_tokens=2, total_tokens=3
    )
    parsed = datetime.fromisoformat(metrics.timestamp)
    assert parsed.tzinfo is not None, "metrics timestamps must be tz-aware"
    assert parsed.utcoffset() == timedelta(0), "metrics timestamps must be UTC"


def test_file_repo_hours_filter_tolerates_naive_and_aware_rows(tmp_path: pathlib.Path) -> None:
    from rag_ingestion.adapters.metrics.repository_file import FileMetricsRepository

    file_path = tmp_path / "metrics.jsonl"
    now_utc = datetime.now(UTC)
    rows = [
        {"collection_name": "c", "strategy": "dense", "timestamp": now_utc.isoformat()},
        # legacy rows written before the UTC fix: naive local ISO strings
        {
            "collection_name": "c",
            "strategy": "dense",
            "timestamp": now_utc.replace(tzinfo=None).isoformat(),
        },
        {
            "collection_name": "c",
            "strategy": "dense",
            "timestamp": (now_utc - timedelta(days=400)).isoformat(),
        },
    ]
    file_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    repo = FileMetricsRepository(str(file_path))
    found = repo.get_retrieval_metrics(limit=100, hours=1, collection_name="c")
    assert len(found) == 2, "fresh aware + fresh naive rows pass, 400-day-old row is filtered"
