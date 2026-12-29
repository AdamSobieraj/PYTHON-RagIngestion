"""Unit tests for NewFixedSizeStrategy (strict size-driven chunking)."""

import pytest
from langchain_core.documents import Document

from rag_ingestion.textchunker.langchain.strategies.new_fixed_size import NewFixedSizeStrategy

# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "chunk_size,chunk_overlap",
    [
        (0, 0),
        (-5, 0),
        (10, -1),
        (10, 10),  # overlap must be < chunk_size
        (10, 11),
    ],
)
def test_invalid_parameters_raise(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        NewFixedSizeStrategy(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


# ---------------------------------------------------------------------------
# Splitting behaviour
# ---------------------------------------------------------------------------


def test_overlap_size_is_shared_between_chunks():
    out = NewFixedSizeStrategy(chunk_size=4, chunk_overlap=1).split_documents(
        [Document(page_content="abcdefghij")]
    )
    assert [d.page_content for d in out] == ["abcd", "defg", "ghij"]


def test_start_index_metadata_tracks_offsets():
    out = NewFixedSizeStrategy(chunk_size=4, chunk_overlap=1).split_documents(
        [Document(page_content="abcdefghij")]
    )
    assert [d.metadata["start_index"] for d in out] == [0, 3, 6]


def test_no_overlap_reassembles_source_exactly():
    text = "abcdefghij"
    out = NewFixedSizeStrategy(chunk_size=4, chunk_overlap=0).split_documents(
        [Document(page_content=text)]
    )
    assert "".join(d.page_content for d in out) == text
    assert [d.metadata["start_index"] for d in out] == [0, 4, 8]


def test_all_chunks_respect_chunk_size():
    text = "x" * 101 + " " * 10 + "y" * 50
    out = NewFixedSizeStrategy(chunk_size=37, chunk_overlap=5).split_documents(
        [Document(page_content=text)]
    )
    assert out
    assert all(len(d.page_content) <= 37 for d in out)


def test_unicode_text_counted_in_characters():
    out = NewFixedSizeStrategy(chunk_size=3, chunk_overlap=0).split_documents(
        [Document(page_content="ażęćśćń")]
    )
    assert [d.page_content for d in out] == ["ażę", "ćść", "ń"]


def test_metadata_is_copied_to_chunks():
    out = NewFixedSizeStrategy(chunk_size=4, chunk_overlap=0).split_documents(
        [Document(page_content="abcdefgh", metadata={"page_number": 2, "title": "t"})]
    )
    for d in out:
        assert d.metadata["page_number"] == 2
        assert d.metadata["title"] == "t"


def test_empty_document_yields_no_chunks():
    out = NewFixedSizeStrategy(chunk_size=4, chunk_overlap=0).split_documents(
        [Document(page_content="")]
    )
    assert out == []


def test_multiple_documents_split_independently():
    out = NewFixedSizeStrategy(chunk_size=3, chunk_overlap=0).split_documents(
        [Document(page_content="abcd"), Document(page_content="efg")]
    )
    assert [d.page_content for d in out] == ["abc", "d", "efg"]
