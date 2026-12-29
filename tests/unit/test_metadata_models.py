"""Unit tests for BaseMetadata / FileMetadata / ChunkMetadata (pydantic v2 contracts)."""

import pytest
from pydantic import ValidationError

from rag_ingestion.MetadataModels import (
    ChunkMetadata,
    FileMetadata,
)

# ---------------------------------------------------------------------------
# Defaults and construction
# ---------------------------------------------------------------------------


def test_file_metadata_defaults():
    m = FileMetadata(source="file://docs/a.pdf")
    assert m.domain == "general"
    assert m.tags == []
    assert m.page_number is None
    assert m.pdf_page is None


def test_metadata_fields_are_independent_per_instance():
    a = FileMetadata(source="s1")
    b = FileMetadata(source="s2")
    a.tags.append("x")
    assert b.tags == []  # default_factory, not a shared list


# ---------------------------------------------------------------------------
# FileMetadata.to_dict
# ---------------------------------------------------------------------------


def test_to_dict_keeps_set_values():
    m = FileMetadata(
        source="s3://bkt/doc.pdf",
        title="Tytuł",
        domain="standards",
        tags=["iso", "19075"],
        page_number=4,
        pdf_page=9,
    )
    d = m.to_dict()
    assert d["source"] == "s3://bkt/doc.pdf"
    assert d["title"] == "Tytuł"
    assert d["domain"] == "standards"
    assert d["tags"] == ["iso", "19075"]
    assert d["page_number"] == 4
    assert d["pdf_page"] == 9


def test_to_dict_removes_none_values():
    d = FileMetadata(source="file://x").to_dict()
    assert "title" not in d
    assert "url" not in d
    assert "page_number" not in d
    assert "md_start_line" not in d
    # non-None fields stay, even falsy ones
    assert d["tags"] == []
    assert d["domain"] == "general"


# ---------------------------------------------------------------------------
# ChunkMetadata.to_payload
# ---------------------------------------------------------------------------


def test_to_payload_flattens_extra_data():
    cm = ChunkMetadata(
        source="file://x",
        phrase="fragment",
        phrase_metadata_id="id-1",
        extra_data={"custom": 42, "language": "pl"},
    )
    p = cm.to_payload()
    assert p["custom"] == 42
    assert p["language"] == "pl"
    assert p["phrase"] == "fragment"
    assert "extra_data" not in p


def test_to_payload_schema_has_priority_over_extras():
    cm = ChunkMetadata(
        source="file://win",
        title="schema-title",
        extra_data={"source": "extra-lose", "title": "extra-lose"},
    )
    p = cm.to_payload()
    assert p["source"] == "file://win"
    assert p["title"] == "schema-title"


def test_to_payload_removes_none_schema_fields():
    cm = ChunkMetadata(source="file://x", url=None, title=None)
    p = cm.to_payload()
    assert "url" not in p
    assert "title" not in p


def test_to_payload_is_flat():
    cm = ChunkMetadata(source="file://x", extra_data={"k": [1, 2]})
    p = cm.to_payload()
    assert all(not isinstance(v, dict) for v in p.values())
    assert p["k"] == [1, 2]


def test_all_expected_schema_fields_present():
    field_names = set(ChunkMetadata.model_fields.keys())
    assert {"source", "phrase", "phrase_metadata_id", "extra_data"} <= field_names
    assert "md_start_line" in field_names
    assert "pdf_page" in field_names


# ---------------------------------------------------------------------------
# Pydantic validation (contract enforcement at the boundary)
# ---------------------------------------------------------------------------


def test_source_is_required():
    with pytest.raises(ValidationError):
        ChunkMetadata()  # type: ignore[call-arg]  # source has no default — must raise


def test_wrong_field_type_is_rejected():
    with pytest.raises(ValidationError):
        ChunkMetadata(source="file://x", page_number="not-an-int")


def test_tags_are_validated_as_list_of_str():
    with pytest.raises(ValidationError):
        ChunkMetadata(source="file://x", tags=[1, 2])


def test_assignment_validation_is_on():
    m = FileMetadata(source="file://x")
    with pytest.raises(ValidationError):
        m.page_number = "oops"
