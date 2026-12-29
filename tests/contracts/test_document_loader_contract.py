"""DocumentLoader port contract suite — parameterized over all implementations.

Implementations under test (CLAUDE.md: one suite run against every impl):
- ``adapters.loaders.local_file.DataLoaderLocalFileLoader`` (local disk)
- ``adapters.loaders.s3_file.DataLoaderS3FileLoader`` (S3 wire protocol mocked
  in-process by moto — no Docker, no network, fast enough for the everyday gate)

The suite asserts only port-level behaviour: listing filters out non-markdown
and metadata files, and loading returns ``(list_of_Documents, metadata dict)``.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from moto import mock_aws

from rag_ingestion.adapters.loaders.local_file import DataLoaderLocalFileLoader
from rag_ingestion.adapters.loaders.s3_file import DataLoaderS3FileLoader
from rag_ingestion.ports.documents import DocumentLoader

BUCKET = "contract-bucket"
PREFIX = "kb"
MARKDOWN_BODY = "# Alpha document\n\nBody text for the contract suite.\n"
SIDE_METADATA: dict[str, Any] = {"title": "Alpha", "domain": "HR", "extension": "md"}


@pytest.fixture(params=["local", "s3"])
def loader(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch) -> Iterator[DocumentLoader]:
    """The loader under test, seeded with one .md + its _metadata.json sibling."""
    if request.param == "local":
        directory = tmp_path / "data_markdown"
        directory.mkdir()
        (directory / "alpha.md").write_text(MARKDOWN_BODY, encoding="utf-8")
        (directory / "alpha_metadata.json").write_text(json.dumps(SIDE_METADATA), encoding="utf-8")
        (directory / "notes.txt").write_text("not markdown", encoding="utf-8")
        yield DataLoaderLocalFileLoader(str(directory))
    else:
        # moto mocks botocore in-process; fake credentials satisfy the adapter's
        # "Missing AWS credentials" guard (test-only values, never real secrets).
        monkeypatch.setenv("S3_AKID", "testing-key")
        monkeypatch.setenv("S3_SK", "testing-secret")
        monkeypatch.setenv("AWS_REGION", "eu-north-1")
        monkeypatch.delenv("S3_ENDPOINT", raising=False)
        with mock_aws():
            import boto3

            client = boto3.client("s3", region_name="eu-north-1")
            # moto enforces the real AWS rule: non-us-east-1 buckets need an
            # explicit LocationConstraint matching the client region.
            client.create_bucket(
                Bucket=BUCKET,
                CreateBucketConfiguration={"LocationConstraint": "eu-north-1"},
            )
            client.put_object(Bucket=BUCKET, Key=f"{PREFIX}/alpha.md", Body=MARKDOWN_BODY.encode())
            client.put_object(
                Bucket=BUCKET,
                Key=f"{PREFIX}/alpha_metadata.json",
                Body=json.dumps(SIDE_METADATA).encode(),
            )
            client.put_object(Bucket=BUCKET, Key=f"{PREFIX}/notes.txt", Body=b"not markdown")
            yield DataLoaderS3FileLoader(BUCKET, PREFIX)


class TestDocumentLoaderContract:
    """Behaviour every DocumentLoader implementation must exhibit."""

    def test_satisfies_port(self, loader: DocumentLoader) -> None:
        assert isinstance(loader, DocumentLoader)

    def test_list_objects_yields_only_markdown(self, loader: DocumentLoader) -> None:
        keys = [Path(key).name for key in loader.list_objects()]
        assert keys == ["alpha.md"]  # skips _metadata.json and non-markdown files

    def test_list_objects_empty_source(self, loader: DocumentLoader, tmp_path: Path) -> None:
        # An empty source yields nothing — local: empty directory, S3: empty prefix.
        if isinstance(loader, DataLoaderLocalFileLoader):
            empty = tmp_path / "empty_markdown"
            empty.mkdir()
            assert list(DataLoaderLocalFileLoader(str(empty)).list_objects()) == []
        else:
            assert list(DataLoaderS3FileLoader(BUCKET, "does-not-exist").list_objects()) == []

    def test_load_file_with_metadata_round_trip(self, loader: DocumentLoader) -> None:
        (md_key,) = loader.list_objects()
        documents, metadata = loader.load_file_with_metadata(md_key)
        assert len(documents) == 1
        assert documents[0].page_content == MARKDOWN_BODY
        # The side-car _metadata.json content reaches the returned metadata.
        assert metadata["title"] == "Alpha"
        assert metadata["domain"] == "HR"
        # Document metadata is the enriched copy of the same mapping.
        assert documents[0].metadata["title"] == "Alpha"

    def test_load_missing_key_degrades_to_empty(self, loader: DocumentLoader) -> None:
        documents, metadata = loader.load_file_with_metadata("does/not/exist.md")
        assert documents == []
        assert metadata == {}
