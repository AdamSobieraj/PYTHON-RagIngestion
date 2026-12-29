"""In-memory/fake implementations of ports, shared across test tiers.

Every port gets a fake here (CLAUDE.md: "Every port has an in-memory/fake
implementation"); contract suites in tests/contracts/ are parameterized over
fake + real implementations.
"""

import math
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any


class FakeClock:
    """Deterministic clock: fixed start time, advanced manually by tests.

    No sleep-based waiting anywhere (CLAUDE.md testing rule).
    """

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start if start is not None else datetime(2026, 1, 1, tzinfo=UTC)

    def now_utc(self) -> datetime:
        return self._now

    def now_ms(self) -> int:
        return int(self._now.timestamp() * 1000)

    def advance(self, *, seconds: float = 0.0) -> None:
        """Move the clock forward (test control)."""
        self._now += timedelta(seconds=seconds)


class InMemoryVectorStore:
    """In-memory VectorStore fake — pure-Python cosine top-k search.

    Mirrors the semantics of ``adapters.vectorstore.qdrant.QdrantDatabaseStore``
    (point IDs derived from ``phrase_metadata_id``, upsert by ID, payload =
    metadata copy with a ``phrase`` fallback, ``search`` returning
    ``[{"text", "metadata", "score"}]``), so the same contract suite in
    tests/contracts/ runs against both the fake and the real Qdrant.
    """

    def __init__(self) -> None:
        # point id -> (dense vector, payload)
        self._points: dict[str, tuple[list[float], dict[str, Any]]] = {}

    def count(self) -> int:
        return len(self._points)

    def insert_batch(self, items: list[dict[str, Any]]) -> None:
        for item in items:
            metadata = item["metadata"]
            point_id = self._resolve_point_id(metadata.get("phrase_metadata_id"))
            payload = dict(metadata)
            # The Qdrant adapter falls back to item["text"] when the payload
            # has no "phrase" key; keep that behaviour identical here.
            payload.setdefault("phrase", item.get("text", ""))
            self._points[point_id] = (list(item["vector"]), payload)

    def search(self, query_vector: list[float], limit: int = 3) -> list[dict[str, Any]]:
        scored = [
            (self._cosine(query_vector, vector), payload)
            for vector, payload in self._points.values()
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {
                "text": payload.get("phrase") or payload.get("text") or "",
                "metadata": payload,
                "score": score,
            }
            for score, payload in scored[:limit]
        ]

    @staticmethod
    def _resolve_point_id(raw_id: str | None) -> str:
        """Same ID rules as the Qdrant adapter: 32-char MD5 hex -> UUID, else new UUID."""
        if raw_id:
            try:
                return str(uuid.UUID(hex=raw_id))
            except ValueError:
                pass
        return str(uuid.uuid4())

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)
