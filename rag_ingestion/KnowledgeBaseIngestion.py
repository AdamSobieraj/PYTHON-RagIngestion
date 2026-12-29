import logging
import sys

from dotenv import load_dotenv

from rag_ingestion.observability import setup_logging

logger = logging.getLogger("ETL-Process")

load_dotenv()


def main():
    setup_logging()
    logger.info("=== STARTING DATA INGESTION PROCESS (ETL) ===")

    try:
        # 1. Obtain the knowledge base instance (connected to Qdrant and OpenAI)
        from rag_ingestion import InitialConfig

        InitialConfig.get_knowledge_base()
        logger.info("=== INGESTION PROCESS COMPLETED SUCCESSFULLY ===")
    except Exception as exc:
        logger.error("CRITICAL ERROR DURING INGESTION: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
