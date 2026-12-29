"""Unit tests for the chunking quality metrics (E1) — evaluation/chunk_metrics."""

import math

import pytest

from rag_ingestion.evaluation.chunk_metrics import (
    ChunkingQuality,
    _chunk_coherence,
    _cosine,
    _normalize,
    compute_chunk_metrics,
)


class FakeEmbeddings:
    """Returns a fixed vector (or cycles a list) per embedded text."""

    def __init__(self, vectors):
        self.vectors = vectors

    def embed_documents(self, texts):
        return [self.vectors[i % len(self.vectors)] for i in range(len(texts))]


# ---------------------------------------------------------------------------
# Length statistics
# ---------------------------------------------------------------------------


def test_length_stats():
    q = compute_chunk_metrics([{"text": "aaaa"}, {"text": "bbbbbbbb"}], "")
    assert q.num_chunks == 2
    assert q.avg_chunk_len == 6.0
    assert q.max_chunk_len == 8
    # sample std (n-1) of [4, 8] -> sqrt(8)
    assert q.std_chunk_len == pytest.approx(round(math.sqrt(8), 2))


def test_single_chunk_std_is_zero():
    q = compute_chunk_metrics([{"text": "abcdef"}], "")
    assert q.std_chunk_len == 0.0
    assert q.avg_chunk_len == 6.0
    assert q.max_chunk_len == 6


def test_empty_chunk_list():
    q = compute_chunk_metrics([], "")
    assert q.num_chunks == 0
    assert q.avg_chunk_len == 0.0
    assert q.max_chunk_len == 0
    assert q.std_chunk_len == 0.0
    assert q.coverage == 1.0  # nothing to cover


def test_empty_and_missing_text_chunks_counted():
    # both "   " (whitespace) and a missing key -> "" count as empty
    q = compute_chunk_metrics([{"text": "   "}, {"no_text": True}], "")
    assert q.num_chunks == 2
    assert q.empty_chunks == 2


def test_too_short_threshold():
    q = compute_chunk_metrics([{"text": "x" * 10}, {"text": "x" * 100}], "", min_chunk_len=50)
    assert q.too_short_chunks == 1  # only the 10-char chunk


# ---------------------------------------------------------------------------
# Over-limit accounting (only active when chunk_size is given)
# ---------------------------------------------------------------------------


def test_over_limit_counted_when_limit_given():
    q = compute_chunk_metrics([{"text": "x" * 4}, {"text": "x" * 8}], "", chunk_size=5)
    assert q.over_limit_chunks == 1
    assert q.over_limit_ratio == 0.5


def test_over_limit_disabled_without_limit():
    q = compute_chunk_metrics([{"text": "x" * 1000}], "")
    assert q.over_limit_chunks == 0
    assert q.over_limit_ratio == 0.0


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def test_coverage_full():
    source = "First sentence. Second sentence."
    q = compute_chunk_metrics([{"text": "First sentence. Second sentence."}], source)
    assert q.coverage == 1.0


def test_coverage_partial():
    source = "First sentence. Second sentence."
    q = compute_chunk_metrics([{"text": "First sentence."}], source)
    assert q.coverage == 0.5


def test_coverage_is_whitespace_insensitive():
    source = "First sentence. Second sentence."
    # extra spaces / different line wrapping must not lower coverage
    q = compute_chunk_metrics([{"text": "First   sentence.\nSecond\tsentence."}], source)
    assert q.coverage == 1.0


def test_coverage_empty_source():
    q = compute_chunk_metrics([{"text": "anything"}], "")
    assert q.coverage == 1.0


# ---------------------------------------------------------------------------
# Semantic coherence
# ---------------------------------------------------------------------------


def test_coherence_none_without_embeddings():
    q = compute_chunk_metrics([{"text": "One two. Three four."}], "")
    assert q.coherence is None


def test_coherence_none_when_all_chunks_single_sentence():
    q = compute_chunk_metrics(
        [{"text": "Jedno zdanie."}],
        "",
        embeddings=FakeEmbeddings([[1.0, 0.0]]),
    )
    assert q.coherence is None


def test_coherence_identical_vectors_is_one():
    q = compute_chunk_metrics(
        [{"text": "One two three. Four five six."}],
        "",
        embeddings=FakeEmbeddings([[1.0, 0.0, 0.0]]),
    )
    assert q.coherence == pytest.approx(1.0)


def test_coherence_opposite_vectors_is_minus_one():
    q = compute_chunk_metrics(
        [{"text": "One two three. Four five six."}],
        "",
        embeddings=FakeEmbeddings([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    )
    assert q.coherence == pytest.approx(-1.0)


def test_coherence_averages_over_chunks():
    # 2 sentences per chunk -> 4 embedded sentences in order:
    # chunk 1: [1,0] & [1,0] -> cosine 1.0
    # chunk 2: [0,1] & [1,0] -> cosine 0.0
    # average coherence = (1.0 + 0.0) / 2 = 0.5
    texts = ["One two. Three four.", "Alpha beta. Gamma delta."]
    q = compute_chunk_metrics(
        [{"text": t} for t in texts],
        "",
        embeddings=FakeEmbeddings([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
    )
    assert q.coherence == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_normalize_zero_vector_stays_zero():
    assert _normalize([0.0, 0.0]) == [0.0, 0.0]


def test_normalize_unit_length():
    v = _normalize([3.0, 4.0, 0.0])
    assert v[0] == pytest.approx(0.6)
    assert v[1] == pytest.approx(0.8)
    assert math.sqrt(sum(x * x for x in v)) == pytest.approx(1.0)


def test_cosine_on_normalized_vectors():
    a = _normalize([1.0, 0.0])
    b = _normalize([0.0, 1.0])
    assert _cosine(a, a) == pytest.approx(1.0)
    assert _cosine(a, b) == pytest.approx(0.0)


def test_chunk_coherence_single_vector_is_zero():
    assert _chunk_coherence([[1.0, 0.0]]) == 0.0
    assert _chunk_coherence([]) == 0.0


def test_chunk_coherence_pairwise_average():
    # two identical vectors -> 1.0
    v = _normalize([1.0, 1.0])
    assert _chunk_coherence([v, v]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------


def test_chunking_quality_to_dict():
    q = ChunkingQuality(
        num_chunks=1,
        avg_chunk_len=1.0,
        max_chunk_len=1,
        std_chunk_len=0.0,
        empty_chunks=0,
        too_short_chunks=0,
        over_limit_chunks=0,
        over_limit_ratio=0.0,
        coverage=1.0,
        coherence=0.5,
    )
    d = q.to_dict()
    assert d["num_chunks"] == 1
    assert d["coherence"] == 0.5
    assert set(d) == {
        "num_chunks",
        "avg_chunk_len",
        "max_chunk_len",
        "std_chunk_len",
        "empty_chunks",
        "too_short_chunks",
        "over_limit_chunks",
        "over_limit_ratio",
        "coverage",
        "coherence",
    }
