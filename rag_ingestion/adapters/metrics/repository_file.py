import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rag_ingestion.metrics.models import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    MetricsStats,
    RetrievalMetrics,
)
from rag_ingestion.metrics.repository_interface import IMetricsRepository

logger = logging.getLogger(__name__)


class FileMetricsRepository(IMetricsRepository):
    """Repository implementation for a JSONL file"""

    def __init__(self, file_path: str = "rag_metrics.jsonl"):
        self.file_path = Path(file_path)
        self._ensure_file_exists()

    def _ensure_file_exists(self):
        """Ensure the file exists"""
        if not self.file_path.exists():
            self.file_path.touch()
            logger.info(f"Created metrics file: {self.file_path}")

    def initialize_schema(self) -> bool:
        """Implementation: a file has no schema"""
        self._ensure_file_exists()
        return True

    def test_connection(self) -> bool:
        """Implementation: check whether we can write to the file"""
        try:
            self._ensure_file_exists()
            return self.file_path.exists() and self.file_path.is_file()
        except Exception as e:
            logger.error(f"Test file connection failed: {e}")
            return False

    def insert_retrieval_metrics(self, metrics: RetrievalMetrics) -> int | None:
        """Implementation: append to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            # For a file, we return the timestamp as the "ID"
            return int(datetime.now(UTC).timestamp() * 1000)
        except Exception as e:
            logger.error(f"Failed to write to file: {e}")
            return None

    def insert_generation_metrics(
        self, metrics: GenerationMetrics, retrieval_id: int | None = None
    ) -> int | None:
        """Implementation: append generation metrics"""
        try:
            data = {**metrics.to_dict(), "retrieval_id": retrieval_id}
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(data) + "\n")
            return int(datetime.now(UTC).timestamp() * 1000)
        except Exception as e:
            logger.error(f"Failed to write generation metrics: {e}")
            return None

    def insert_full_metrics(self, metrics: FullRAGMetrics) -> int | None:
        """Implementation: append full metrics"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            return int(datetime.now(UTC).timestamp() * 1000)
        except Exception as e:
            logger.error(f"Failed to write full metrics: {e}")
            return None

    def get_retrieval_metrics(
        self,
        limit: int = 100,
        collection_name: str | None = None,
        hours: int | None = None,
        strategy: str | None = None,
    ) -> list[dict[str, Any]]:
        """Implementation: read from the file with filtering"""
        metrics = []

        try:
            with open(self.file_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)

                        # File is shared with other metric types - fetch only
                        # retrieval records (identified by their collection_name)
                        if "collection_name" not in data:
                            continue

                        # Filter by collection_name
                        if collection_name and data.get("collection_name") != collection_name:
                            continue

                        # Filter by retrieval strategy (dense/hybrid, E5)
                        if strategy and data.get("strategy") != strategy:
                            continue

                        # Filter by time
                        if hours:
                            timestamp = datetime.fromisoformat(data.get("timestamp", ""))
                            # Legacy rows may carry naive local timestamps; the
                            # project rule is UTC, so interpret naive as UTC.
                            if timestamp.tzinfo is None:
                                timestamp = timestamp.replace(tzinfo=UTC)
                            cutoff = datetime.now(UTC) - timedelta(hours=hours)
                            if timestamp < cutoff:
                                continue

                        metrics.append(data)

            # Sort by timestamp (DESC) and limit
            metrics.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
            return metrics[:limit]

        except FileNotFoundError:
            logger.warning(f"Metrics file does not exist: {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"Failed to read metrics: {e}")
            return []

    def get_aggregated_stats(
        self, hours: int | None = 24, collection_name: str | None = None
    ) -> MetricsStats:
        """Implementation: compute statistics from the file"""
        metrics = self.get_retrieval_metrics(
            limit=10000,  # Get all
            collection_name=collection_name,
            hours=hours,
        )

        if not metrics:
            return MetricsStats(
                total_queries=0,
                avg_latency_ms=0,
                p50_latency_ms=0,
                p95_latency_ms=0,
                p99_latency_ms=0,
                avg_score=0,
                avg_results=0,
                queries_no_results=0,
            )

        # A retrieval row always carries these; skip any malformed row so a
        # single bad line cannot zero out the whole aggregation.
        rows = [
            m
            for m in metrics
            if m.get("latency_ms") is not None
            and m.get("avg_score") is not None
            and m.get("num_results") is not None
        ]
        if not rows:
            return MetricsStats(
                total_queries=0,
                avg_latency_ms=0,
                p50_latency_ms=0,
                p95_latency_ms=0,
                p99_latency_ms=0,
                avg_score=0,
                avg_results=0,
                queries_no_results=0,
            )

        # Compute statistics
        latencies = sorted([m['latency_ms'] for m in rows])
        scores = [m['avg_score'] for m in rows]
        results = [m['num_results'] for m in rows]

        def percentile(data, p):
            if not data:
                return 0
            if len(data) == 1:
                return data[0]
            k = (len(data) - 1) * p
            f = int(k)
            c = int(k) + 1
            if f == c:
                return data[f]
            return data[f] * (c - k) + data[c] * (k - f)

        return MetricsStats(
            total_queries=len(rows),
            avg_latency_ms=sum(latencies) / len(latencies),
            p50_latency_ms=percentile(latencies, 0.5),
            p95_latency_ms=percentile(latencies, 0.95),
            p99_latency_ms=percentile(latencies, 0.99),
            avg_score=sum(scores) / len(scores),
            avg_results=sum(results) / len(results),
            queries_no_results=sum(1 for r in results if r == 0),
        )

    def insert_chunking_metrics(self, metrics: ChunkingRunMetrics) -> int | None:
        """Implementation: append chunking metrics to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            return int(datetime.now(UTC).timestamp() * 1000)
        except Exception as e:
            logger.error(f"Failed to write chunking metrics: {e}")
            return None

    def get_chunking_metrics(
        self, limit: int = 100, experiment_id: str | None = None, strategy: str | None = None
    ) -> list[dict[str, Any]]:
        """Implementation: read chunking metrics with filtering"""
        records: list[dict[str, Any]] = []
        try:
            with open(self.file_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    # File shared with other metric types -
                    # fetch only production chunking records
                    # (manual rows carry the "manual" marker)
                    if "experiment_id" not in data or data.get("manual"):
                        continue
                    if experiment_id and data.get("experiment_id") != experiment_id:
                        continue
                    if strategy and data.get("strategy") != strategy:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning(f"Metrics file does not exist: {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"Failed to read chunking metrics: {e}")
            return []

        records.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return records[:limit]

    def insert_chunking_metrics_manual(self, metrics: ChunkingRunMetrics) -> int | None:
        """Implementation: append manual chunking metrics to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                # "manual" marker separates manual rows from production rows
                f.write(json.dumps({**metrics.to_dict(), "manual": True}) + "\n")
            return int(datetime.now(UTC).timestamp() * 1000)
        except Exception as e:
            logger.error(f"Failed to write manual chunking metrics: {e}")
            return None

    def get_chunking_metrics_manual(
        self, limit: int = 100, experiment_id: str | None = None, strategy: str | None = None
    ) -> list[dict[str, Any]]:
        """Implementation: read manual chunking metrics with filtering"""
        records: list[dict[str, Any]] = []
        try:
            with open(self.file_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "experiment_id" not in data or not data.get("manual"):
                        continue
                    if experiment_id and data.get("experiment_id") != experiment_id:
                        continue
                    if strategy and data.get("strategy") != strategy:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning(f"Metrics file does not exist: {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"Failed to read manual chunking metrics: {e}")
            return []

        records.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return records[:limit]

    def insert_cost_metrics(self, metrics: CostMetrics) -> int | None:
        """Implementation: append cost metrics to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            return int(datetime.now(UTC).timestamp() * 1000)
        except Exception as e:
            logger.error(f"Failed to write cost metrics: {e}")
            return None

    def get_generation_metrics(self, limit: int = 100) -> list[dict[str, Any]]:
        """Implementation: read generation metrics from the JSONL file"""
        records: list[dict[str, Any]] = []
        try:
            with open(self.file_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    # File shared with other metric types -
                    # fetch only generation records
                    if "context_length" not in data:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning(f"Metrics file does not exist: {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"Failed to read generation metrics: {e}")
            return []

        records.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return records[:limit]

    def get_cost_metrics(
        self, limit: int = 100, section: str | None = None, model: str | None = None
    ) -> list[dict[str, Any]]:
        """Implementation: read cost metrics with filtering"""
        records: list[dict[str, Any]] = []
        try:
            with open(self.file_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    # File shared with other metric types -
                    # fetch only cost records
                    if "section" not in data:
                        continue
                    if section and data.get("section") != section:
                        continue
                    if model and data.get("model") != model:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning(f"Metrics file does not exist: {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"Failed to read cost metrics: {e}")
            return []

        records.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return records[:limit]

    def close(self) -> None:
        """Implementation: nothing to close for a file"""
        pass
