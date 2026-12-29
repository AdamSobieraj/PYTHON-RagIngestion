"""Unit tests for LineNumberCalculator (line numbers for chunks)."""

from langchain_core.documents import Document

from rag_ingestion.textchunker.langchain.strategies.line_calculator import LineNumberCalculator


def chunk(text: str, **metadata) -> Document:
    return Document(page_content=text, metadata=metadata)


# ---------------------------------------------------------------------------
# calculate_line_numbers — exact match
# ---------------------------------------------------------------------------


def test_exact_match_middle_of_parent():
    parent = "alpha\nbeta\ngamma\ndelta\n"
    start, end, pos = LineNumberCalculator.calculate_line_numbers(
        chunk("beta\ngamma"), parent, parent_line_start=1
    )
    assert start == 2
    assert end == 4
    assert pos == 16  # search position advances past the match


def test_exact_match_chunk_ending_with_newline():
    parent = "a\nb\nc\n"
    start, end, pos = LineNumberCalculator.calculate_line_numbers(
        chunk("b\n"), parent, parent_line_start=1
    )
    assert start == 2
    assert end == 3  # trailing \n -> no extra line
    assert pos == 4


def test_exact_match_respects_parent_line_start_offset():
    parent = "x\ny\nz\n"
    start, _, _ = LineNumberCalculator.calculate_line_numbers(
        chunk("y"), parent, parent_line_start=100
    )
    assert start == 101


# ---------------------------------------------------------------------------
# calculate_line_numbers — fuzzy match (text altered by normalisation)
# ---------------------------------------------------------------------------


def test_fuzzy_match_uses_first_nonempty_line():
    parent = "one two\nthree four\nfive six\n"
    # "three four \n" is NOT an exact substring (trailing space), so the
    # fuzzy path must kick in via the first non-empty line.
    start, end, pos = LineNumberCalculator.calculate_line_numbers(
        chunk("three four \n"), parent, parent_line_start=1, current_position=0
    )
    assert start == 2
    assert end == 3
    assert pos == 19  # approximate: first two lines of the parent


def test_fallback_when_chunk_not_found_at_all():
    parent = "a\nb\nc\n"
    start, end, pos = LineNumberCalculator.calculate_line_numbers(
        chunk("zzz-not-here"), parent, parent_line_start=1, current_position=0
    )
    assert start == 1
    assert end == 1 + parent.count("\n")
    assert pos == 0  # position unchanged


def test_whitespace_only_chunk_returns_fallback_point():
    parent = "a\nb\n"
    start, end, pos = LineNumberCalculator.calculate_line_numbers(
        chunk(" \n "), parent, parent_line_start=1, current_position=7
    )
    assert (start, end, pos) == (1, 1, 7)


# ---------------------------------------------------------------------------
# add_line_numbers_to_chunks
# ---------------------------------------------------------------------------


def test_add_line_numbers_per_parent_page():
    parent = Document(
        page_content="L1\nL2\nL3\nL4\n", metadata={"page_number": 1, "document_line_start": 10}
    )
    chunks = [
        chunk("L1\nL2", page_number=1),
        chunk("L3\nL4", page_number=1),
    ]
    LineNumberCalculator.add_line_numbers_to_chunks(chunks, [parent], sequential=True)
    assert chunks[0].metadata["md_start_line"] == 10
    assert chunks[0].metadata["md_end_line"] == 12
    assert chunks[1].metadata["md_start_line"] == 12
    assert chunks[1].metadata["md_end_line"] == 14


def test_add_line_numbers_sequential_distinguishes_repeats():
    parent = Document(page_content="X\nX\n", metadata={"page_number": 1, "document_line_start": 1})
    seq = [chunk("X", page_number=1), chunk("X", page_number=1)]
    LineNumberCalculator.add_line_numbers_to_chunks(seq, [parent], sequential=True)
    assert seq[0].metadata["md_start_line"] == 1
    assert seq[1].metadata["md_start_line"] == 2

    parallel = [chunk("X", page_number=1), chunk("X", page_number=1)]
    LineNumberCalculator.add_line_numbers_to_chunks(parallel, [parent], sequential=False)
    assert parallel[0].metadata["md_start_line"] == 1
    assert parallel[1].metadata["md_start_line"] == 1  # independent search


def test_chunk_without_parent_falls_back_to_document_line_start():
    parent = Document(page_content="L1\n", metadata={"page_number": 1})
    orphan = chunk("ghost", document_line_start=77)
    LineNumberCalculator.add_line_numbers_to_chunks([orphan], [parent], sequential=True)
    assert orphan.metadata["md_start_line"] == 77
    assert orphan.metadata["md_end_line"] == 77


def test_chunk_without_any_hints_defaults_to_line_1():
    parent = Document(page_content="L1\n", metadata={"page_number": 1})
    orphan = chunk("ghost")
    LineNumberCalculator.add_line_numbers_to_chunks([orphan], [parent], sequential=True)
    assert orphan.metadata["md_start_line"] == 1
    assert orphan.metadata["md_end_line"] == 1
