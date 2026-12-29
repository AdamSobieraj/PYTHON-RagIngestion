"""Unit tests for NewSentenceBasedStrategy (boundary-aware chunking)."""

import pytest
from langchain_core.documents import Document

from rag_ingestion.textchunker.langchain.strategies.new_sentence_based import (
    NewSentenceBasedStrategy,
)


@pytest.fixture
def splitter():
    return NewSentenceBasedStrategy(chunk_size=0, chunk_overlap=0)


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


def test_negative_overlap_raises():
    with pytest.raises(ValueError):
        NewSentenceBasedStrategy(chunk_size=100, chunk_overlap=-1)


@pytest.mark.parametrize("chunk_size,chunk_overlap", [(5, 5), (5, 6)])
def test_overlap_not_smaller_than_size_raises(chunk_size, chunk_overlap):
    with pytest.raises(ValueError):
        NewSentenceBasedStrategy(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_zero_size_allows_any_overlap():
    # chunk_size <= 0 disables the limit, so only the sign matters
    NewSentenceBasedStrategy(chunk_size=0, chunk_overlap=100)


# ---------------------------------------------------------------------------
# split_into_sentence_units
# ---------------------------------------------------------------------------


def test_basic_sentence_split(splitter):
    units = splitter.split_into_sentence_units("Pierwsze zdanie. Drugie zdanie.")
    assert len(units) == 2
    assert units[0].startswith("Pierwsze zdanie.")
    assert "".join(units) == "Pierwsze zdanie. Drugie zdanie."


def test_joining_units_reproduces_source(splitter):
    text = "A. B.\n\nNowy akapit. Koniec!"
    assert "".join(splitter.split_into_sentence_units(text)) == text


def test_english_initials_do_not_split(splitter):
    # "e.g" is dotted initials -> not a sentence end, even before a capital
    units = splitter.split_into_sentence_units("See e.g. The rest.")
    assert units == ["See e.g. The rest."]


def test_polish_abbreviation_np_does_not_split(splitter):
    units = splitter.split_into_sentence_units("Zobacz np. Przykład dalej.")
    assert units == ["Zobacz np. Przykład dalej."]


def test_list_numbering_is_not_a_boundary(splitter):
    units = splitter.split_into_sentence_units("1. Item. Koniec")
    assert units == ["1. Item. ", "Koniec"]


def test_number_abbreviations_with_digit_do_not_split(splitter):
    units = splitter.split_into_sentence_units("Szczegół No. 5 Koniec.")
    assert units == ["Szczegół No. 5 Koniec."]


def test_linebreak_is_always_a_boundary(splitter):
    units = splitter.split_into_sentence_units("abc\ndef")
    assert units == ["abc\n", "def"]


def test_lowercase_continuation_is_not_split(splitter):
    # boundary needs a sentence-opening next character
    units = splitter.split_into_sentence_units("Koniec zdania. i ciąg dalej")
    assert units == ["Koniec zdania. i ciąg dalej"]


def test_whitespace_only_text_is_one_unit(splitter):
    text = "  \n "
    assert splitter.split_into_sentence_units(text) == [text]


def test_exclamation_and_question_marks(splitter):
    units = splitter.split_into_sentence_units("Czy tak? Tak! Nie.")
    assert len(units) == 3
    assert "".join(units) == "Czy tak? Tak! Nie."


# ---------------------------------------------------------------------------
# group_units
# ---------------------------------------------------------------------------


def test_group_units_empty(splitter):
    assert splitter.group_units([]) == []


def test_group_units_zero_size_is_single_chunk(splitter):
    s = NewSentenceBasedStrategy(chunk_size=0, chunk_overlap=0)
    assert s.group_units(["a. ", "b. "]) == ["a. b. "]


def test_group_units_never_exceeds_limit():
    s = NewSentenceBasedStrategy(chunk_size=10, chunk_overlap=0)
    chunks = s.group_units(["ab. ", "cd. ", "ef. "])
    assert all(len(c) <= 10 for c in chunks)
    assert "".join(chunks) == "ab. cd. ef. "


def test_group_units_carries_overlap_sentences():
    s = NewSentenceBasedStrategy(chunk_size=10, chunk_overlap=4)
    chunks = s.group_units(["ab. ", "cd. ", "ef. "])
    # "cd. " (4 chars) fits into the 4-char overlap budget and is carried
    # into the next chunk.
    assert chunks == ["ab. cd. ", "cd. ef. "]


def test_group_units_oversized_unit_becomes_own_chunk():
    s = NewSentenceBasedStrategy(chunk_size=10, chunk_overlap=2)
    big = "X" * 20
    chunks = s.group_units(["ab. ", big, "cd. "])
    assert big in chunks


# ---------------------------------------------------------------------------
# split_documents
# ---------------------------------------------------------------------------


def test_split_documents_skips_empty_docs():
    s = NewSentenceBasedStrategy(chunk_size=0, chunk_overlap=0)
    out = s.split_documents(
        [
            Document(page_content=""),
            Document(page_content="   \n  "),
            Document(page_content="Prawdziwa treść."),
        ]
    )
    assert len(out) == 1
    assert out[0].page_content == "Prawdziwa treść."


def test_split_documents_copies_metadata_and_adds_line_numbers():
    s = NewSentenceBasedStrategy(chunk_size=0, chunk_overlap=0)
    out = s.split_documents(
        [
            Document(page_content="Pierwsze. Drugie.", metadata={"page_number": 3}),
        ]
    )
    for d in out:
        assert d.metadata["page_number"] == 3
        assert "md_start_line" in d.metadata
        assert "md_end_line" in d.metadata
