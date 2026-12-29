"""DocumentLoader port — data-source abstraction.

Unifies how files are fetched from S3 (``adapters.loaders.s3_file``) and
from local disk (``adapters.loaders.local_file``). The port itself is pure
logic: the langchain ``Document`` type is referenced only behind a
``TYPE_CHECKING`` guard (data contract, never runtime infrastructure).
"""

from collections.abc import Generator
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from langchain_core.documents import Document


@runtime_checkable
class DocumentLoader(Protocol):
    """Lists source objects and loads one object with its metadata."""

    def list_objects(self) -> Generator[str, None, None]:
        """Returns a generator of file keys/paths."""
        ...

    def load_file_with_metadata(self, key: str) -> tuple[list["Document"], dict[str, Any]]:
        """Fetches file content and its metadata based on the key.

        Returns:
            Tuple of (list_of_pages_as_documents, base_metadata_dict).
        """
        ...
