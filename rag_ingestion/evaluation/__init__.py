"""
Chunking quality metrics (runtime, automatic).

Note: the manually-run tools (statistics, experiment runner,
thesis pipeline) have moved to rag_ingestion.manual_metrics.
The statistics names below are re-exported for backward
compatibility of old import paths.
"""

# Backward compatibility (moved to manual_metrics)
from rag_ingestion.manual_metrics.statistics import (
    bootstrap_ci,
    export_csv,
    mean,
    std,
    summary_table,
    to_latex_table,
    wilcoxon_test,
)

from .chunk_metrics import ChunkingQuality, compute_chunk_metrics

__all__ = [
    "ChunkingQuality",
    "bootstrap_ci",
    "compute_chunk_metrics",
    "export_csv",
    "mean",
    "std",
    "summary_table",
    "to_latex_table",
    "wilcoxon_test",
]
