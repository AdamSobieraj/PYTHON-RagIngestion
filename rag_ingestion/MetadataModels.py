from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class BaseMetadata(BaseModel):
    """
    Common fields for files and chunks.
    Defines the metadata 'backbone' in the system.

    Pydantic v2 contract: every payload crossing a layer boundary is
    validated here (types, required fields); assignment is validated too.
    """

    model_config = ConfigDict(validate_assignment=True)

    source: str  # Mandatory URI (file:// or s3://)
    title: str | None = None
    url: str | None = None
    extension: str | None = None
    domain: str | None = "general"
    tags: list[str] = Field(default_factory=list)
    page_number: int | None = None

    # Original PDF page number the chunk was taken from
    pdf_page: int | None = None

    # Line range of the entire source page in the original markdown file
    document_line_start: int | None = None
    document_line_end: int | None = None

    # Line range of this specific chunk in the markdown file
    md_start_line: int | None = None
    md_end_line: int | None = None


class FileMetadata(BaseMetadata):
    """
    Model used by Loaders (S3/Local).
    Represents the entire file before splitting.
    """

    def to_dict(self) -> dict[str, Any]:
        """Flat dict without unset (None) fields — the loader→chunker contract."""
        return self.model_dump(exclude_none=True)


class ChunkMetadata(BaseMetadata):
    """
    Model used by Chunkers (LangChain).
    Represents a single vector in the Qdrant database.
    """

    phrase: str = ""  # Fragment content
    phrase_metadata_id: str = ""  # Unique ID

    # Container for overflow/undefined data
    extra_data: dict[str, Any] = Field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        """
        Generates a flat dictionary ready for insertion into Qdrant.
        """
        data = self.model_dump()

        # 1. Extract and flatten extra_data
        extras = data.pop("extra_data", {})

        # 2. Remove None values (if page_number is e.g. 1, it stays in the dict)
        clean_data = {k: v for k, v in data.items() if v is not None}

        # 3. Merge (Schema has priority over extras)
        return {**extras, **clean_data}
