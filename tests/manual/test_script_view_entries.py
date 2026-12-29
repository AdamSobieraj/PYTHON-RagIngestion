import argparse
import json
import logging
import os

from dotenv import load_dotenv

from rag_ingestion.adapters.vectorstore import QdrantDatabaseStore
from rag_ingestion.config_loader import get_settings

# Manual verification script: stdout is the report interface (print is intentional).
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("DB-Viewer")

# Load .env so QDRANT_API / EMBEDDING_DIM are available to this script.
load_dotenv()


def resolve_collection_name() -> str:
    """Return the Qdrant collection to browse, from the active configuration.

    The profile (``--prof/--profile``) and the optional ``--collection-name``
    override are both resolved by the shared config loader
    (rag_ingestion/config_loader.py) — the same mechanism the pipeline uses.
    """
    name = get_settings().get("vector_db.collection_name")
    if not name:
        raise ValueError(
            "No collection resolved. Select a profile with --profile "
            "or set the collection with --collection-name."
        )
    return str(name)


def resolve_vector_size(store: QdrantDatabaseStore, collection_name: str, fallback: int) -> int:
    """Read the real dense-vector dimension from Qdrant (fallback if unavailable)."""
    try:
        vectors = store.client.get_collection(collection_name).config.params.vectors
        if isinstance(vectors, dict):  # named "dense" + "sparse" schema
            return int(next(iter(vectors.values())).size)
        return int(vectors.size)  # legacy single unnamed vector
    except Exception:
        return fallback


def view_entries(limit: int = 1000) -> None:
    """Fetch and display up to ``limit`` entries (full payload, JSON) from a collection."""
    qdrant_url = os.getenv("QDRANT_API")
    qdrant_key = os.getenv("QDRANT_API_KEY")
    collection_name = resolve_collection_name()

    if not qdrant_url:
        logger.error("Missing QDRANT_API in .env file")
        return

    # EMBEDDING_DIM only matters when (re)creating the collection; the true
    # stored dimension is read from Qdrant below for an accurate size report.
    fallback_dim = int(os.getenv("EMBEDDING_DIM", "1536"))
    try:
        store = QdrantDatabaseStore(
            url=qdrant_url,
            api_key=qdrant_key,
            collection_name=collection_name,
            vector_size=fallback_dim,
        )
        vector_size = resolve_vector_size(store, collection_name, fallback_dim)
    except Exception as e:
        logger.error(f"Failed to connect to Qdrant: {e}")
        return

    print(f"\n--- BROWSING COLLECTION: {collection_name} ---")
    print(f"Vector dimension:    {vector_size}")
    try:
        count = store.count()
        print(f"Number of documents in the database: {count}")
    except Exception:
        print("Failed to fetch the document count.")

    print(f"Fetching up to {limit} entries...\n")

    try:
        records, _ = store.client.scroll(
            collection_name=collection_name,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

        if not records:
            print("No entries in the database.")
            return

        for i, record in enumerate(records, 1):
            print(f"[{i}] Qdrant UUID: {record.id}")
            print("FULL DATA (PAYLOAD):")
            # ensure_ascii=False keeps Polish characters readable.
            print(json.dumps(record.payload, indent=4, ensure_ascii=False))
            print("-" * 80)

    except Exception as e:
        logger.error(f"Error while fetching data: {e}")

    print_db_summary(store, collection_name, vector_size)


def print_db_summary(store: QdrantDatabaseStore, collection_name: str, vector_size: int) -> None:
    """Display a database summary: chunk count, payload size, vector size, total."""
    print(f"\n{'=' * 80}")
    print(f"DATABASE SUMMARY: {collection_name}")
    print(f"{'=' * 80}")

    def human(n: float) -> str:
        for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
            if n < 1024.0 or unit == "PB":
                return f"{int(n)} B" if unit == "B" else f"{n:,.2f} {unit}"
            n /= 1024.0

    try:
        points_count = store.count()
        if points_count == 0:
            print("Chunk count:         0")
            print("Database size:       0 B (empty database)")
            print(f"{'=' * 80}")
            return

        payload_bytes = 0
        offset = None
        page_size = 1000
        while True:
            records, offset = store.client.scroll(
                collection_name=collection_name,
                limit=page_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload_bytes += len(json.dumps(record.payload, ensure_ascii=False).encode("utf-8"))
            if offset is None:
                break

        vector_bytes = points_count * vector_size * 4
        total_bytes = payload_bytes + vector_bytes

        print(f"Chunk count:         {points_count:,}")
        print(f"Payload size:        {human(payload_bytes)} ({payload_bytes:,} B)")
        print(f"Vector size:         {human(vector_bytes)} ({vector_bytes:,} B)")
        print(f"TOTAL DATABASE SIZE: {human(total_bytes)} ({total_bytes:,} B)")
        print(f"{'=' * 80}")

    except Exception as e:
        logger.error(f"Error while generating database summary: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="List entries (full payload) from a Qdrant collection.",
        epilog=(
            "Example: uv run tests/manual/test_script_view_entries.py "
            "--profile business_general_markdown 50"
        ),
    )
    # Declared so argparse consumes their values correctly next to the positional
    # `limit`; the shared config loader (config_loader.py) applies them by reading
    # the same command line, which is why they are not used directly here.
    parser.add_argument(
        "--prof",
        "--profile",
        dest="profile",
        default=None,
        help="Configuration profile; selects vector_db.collection_name from config/<profile>.yaml.",
    )
    parser.add_argument(
        "--collection-name",
        dest="collection_name",
        default=None,
        help="Qdrant collection to browse (overrides the profile's collection_name).",
    )
    parser.add_argument(
        "limit",
        nargs="?",
        type=int,
        default=1000,
        help="How many entries to list (default: 1000).",
    )
    args, _ = parser.parse_known_args()
    view_entries(limit=args.limit)
