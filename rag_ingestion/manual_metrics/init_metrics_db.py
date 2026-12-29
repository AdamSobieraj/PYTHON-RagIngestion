import contextlib
import logging
import sys

from dotenv import load_dotenv

from rag_ingestion.metrics import get_repository
from rag_ingestion.observability import setup_logging

logger = logging.getLogger(__name__)
load_dotenv()


def main():
    """Initialize the RAG metrics storage."""
    setup_logging()

    print("=" * 70)
    print("         RAG METRICS DATABASE INITIALIZATION")
    print("=" * 70)

    repository = None
    try:
        repository = get_repository()

        print(f"\n[INFO] Storage type: {repository.__class__.__name__}")

        print("\n[1/2] Testing connection...")
        if not repository.test_connection():
            print("\n[ERROR] Cannot connect to storage.")
            print("Check the configuration in .env")
            sys.exit(1)

        print("[OK] Connection works")

        print("\n[2/2] Initializing schema...")
        if not repository.initialize_schema():
            print("\n[ERROR] Cannot initialize schema.")
            sys.exit(1)

        print("[OK] Schema initialized")

        print("\n" + "=" * 70)
        print("         INITIALIZATION COMPLETED SUCCESSFULLY")
        print("=" * 70)
        print("\nYou can now run experiments:")
        print("  python -m rag_ingestion.manual_metrics.run_experiments")
        print("  python -m rag_ingestion.manual_metrics.thesis_pipeline")
        print("\nMetrics analysis:")
        print("  python tests/manual/test_view_metrics_analyzer.py")
        print("=" * 70)

    except Exception as exc:
        print(f"\n[ERROR] Initialization error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if repository is not None:
            with contextlib.suppress(Exception):
                repository.close()


if __name__ == "__main__":
    main()
