import logging
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from rag_ingestion.Bm25Index import Bm25Index, index_path_for

logger = logging.getLogger(__name__)


class QdrantDatabaseStore:
    def __init__(self, url: str, api_key: str, collection_name: str, vector_size: int = 1536):
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.client = QdrantClient(url=url, api_key=api_key)
        self._ensure_collection()

    def _ensure_collection(self):
        """Creates the collection only if it does not exist.

        New schema: named dense vector ("dense") + named sparse vector
        ("sparse", BM25 weights computed in the application -- see
        rag_ingestion/Bm25Index.py). The sparse config allows hybrid
        queries (prefetch + RRF); collections without sparse weights
        simply work in pure vector mode.
        """
        try:
            if not self.client.collection_exists(self.collection_name):
                logger.info(
                    f"Creating collection: {self.collection_name} (dim: {self.vector_size})"
                )
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        "dense": VectorParams(size=self.vector_size, distance=Distance.COSINE)
                    },
                    sparse_vectors_config={"sparse": SparseVectorParams()},
                )
            else:
                logger.info(f"Collection {self.collection_name} already exists.")
        except Exception as e:
            logger.error(f"Qdrant initialization error: {e}")
            raise

    def dense_vector_name(self):
        """Returns the name of the dense vector in the collection schema,
        or None if the collection was created with the old schema
        (a single unnamed vector)."""
        try:
            info = self.client.get_collection(self.collection_name)
            vectors = info.config.params.vectors
            if isinstance(vectors, dict):
                return "dense"
            return None
        except Exception as e:
            logger.warning(f"Failed to read collection schema: {e}")
            return None

    def count(self) -> int:
        """Returns the number of vectors in the collection.

        Raises on a store error so callers can distinguish "empty" from
        "store unavailable" -- a bare 0 would hide a down or errored backend.
        """
        return self.client.count(collection_name=self.collection_name).count

    def insert_batch(self, items: list[dict[str, Any]]):
        """
        Inserts a batch of documents into Qdrant.
        Handles ID conversion (Hash -> UUID) and Phrase mapping.
        """
        if not items:
            return

        points = []

        for item in items:
            metadata = item["metadata"]
            raw_id = metadata.get("phrase_metadata_id")

            # 1. ID validation and formatting (Qdrant requires a hyphenated UUID or an int)
            point_id = str(uuid.uuid4())  # Fallback
            if raw_id:
                try:
                    # If the ID is a 32-character MD5 hash, convert it to UUID format (8-4-4-4-12)
                    point_id = str(uuid.UUID(hex=raw_id))
                except ValueError:
                    # If it is not hex, keep it as is (if it is a string) or generate a new one
                    logger.warning(f"Invalid ID format '{raw_id}', generating a new UUID.")
                    pass

            # 2. Prepare the Payload (flat structure)
            payload = metadata.copy()

            # Ensure the 'phrase' key (content) exists
            if "phrase" not in payload:
                payload["phrase"] = item.get("text", "")

            # 3. Create the point (named vectors: dense + optional sparse)
            # The sparse vector (BM25 weights) is optional -- when absent,
            # the point works in pure vector mode.
            vector: dict[str, Any] = {"dense": item["vector"]}
            sparse = item.get("sparse")
            if sparse is not None:
                vector["sparse"] = SparseVector(
                    indices=list(sparse.get("indices", [])),
                    values=list(sparse.get("values", [])),
                )
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))

        try:
            self.client.upsert(collection_name=self.collection_name, points=points)
            logger.info(f"Wrote {len(points)} vectors. Sample ID: {points[0].id}")
        except Exception as e:
            # Re-raise: a swallowed write would lose the whole batch while the
            # caller believes it was stored.
            logger.error(f"Qdrant write error: {e}")
            raise

    def search(self, query_vector: list[float], limit: int = 5) -> list[dict]:
        """
        Searches for similar vectors and returns the mapped results.
        Updated to support the new schema ('phrase' and 'metadata').
        """
        try:
            query_kwargs = {}
            dense_name = self.dense_vector_name()
            if dense_name is not None:
                query_kwargs["using"] = dense_name
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=limit,
                with_payload=True,
                **query_kwargs,
            ).points

            output = []
            for p in results:
                payload = p.payload or {}

                # Fetch the content (phrase takes priority over text)
                content = payload.get("phrase") or payload.get("text") or ""

                # Return a consistent structure
                output.append(
                    {
                        "text": content,  # For backward compatibility
                        "metadata": payload,  # Full metadata (source, title, etc.)
                        "score": p.score,
                    }
                )

            return output

        except Exception as e:
            # Re-raise: an empty list would be indistinguishable from a
            # legitimate zero-hit search.
            logger.error(f"Search error: {e}")
            raise


def build_sparse_vectors(
    client,
    collection_name: str,
    index_path: Path | None = None,
    scroll_batch: int = 512,
    update_batch: int = 500,
) -> Bm25Index:
    """
    Post-ingestion BM25 pass (NOT part of the chunking pipeline,
    so E2 storage/total times are unaffected):

    1. scroll the collection (payload field "phrase"),
    2. build the index over the raw chunk text,
    3. save the index JSON (must be identical at query time),
    4. write per-point BM25 weights via update_vectors (sparse).

    The BM25 math and index persistence are the domain module's job
    (``rag_ingestion.Bm25Index``); this adapter wires them to Qdrant's
    scroll / update_vectors so the vendor coupling stays here and the
    feature code stays clean.
    """
    index_path = index_path or index_path_for(collection_name)

    # 1. Scroll the whole collection
    documents: list[tuple[str, str]] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=scroll_batch,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            payload = p.payload or {}
            text = payload.get("phrase") or payload.get("text") or ""
            documents.append((str(p.id), text))
        if offset is None:
            break
    if not documents:
        raise RuntimeError(f"Collection '{collection_name}' is empty -- nothing to index.")

    # 2. Build
    index = Bm25Index(collection_name)
    index.build(documents)

    # 3. Persist
    index.save(index_path)

    # 4. Write sparse vectors in batches
    updated = 0
    skipped = 0
    batch: list[dict] = []
    for point_id, text in documents:
        indices, values = index.point_weights(text)
        if not indices:
            # Empty sparse vector (chunk tokenizes to no vocab terms, e.g.
            # stopword-only / number-only text). Qdrant rejects an empty
            # sparse vector via update_vectors ("must specify vectors to
            # update for point"). Such a chunk carries no lexical signal and
            # is reachable via the dense path only, so it is skipped here.
            skipped += 1
            continue
        batch.append(
            {
                "id": point_id,
                "vector": {"sparse": SparseVector(indices=indices, values=values)},
            }
        )
        if len(batch) >= update_batch:
            client.update_vectors(collection_name=collection_name, points=batch)
            updated += len(batch)
            batch = []
            logger.info(f"BM25: wrote {updated}/{len(documents)} sparse vectors")
    if batch:
        client.update_vectors(collection_name=collection_name, points=batch)
        updated += len(batch)
    logger.info(
        f"BM25: done -- {updated} points with sparse weights in '{collection_name}'"
        + (f" ({skipped} empty skipped)" if skipped else "")
    )
    return index
