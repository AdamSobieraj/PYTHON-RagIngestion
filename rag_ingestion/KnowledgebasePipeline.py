import logging
import time
from collections.abc import Callable
from typing import Any

from langchain_core.documents import Document

from rag_ingestion.adapters.clock import SystemClock
from rag_ingestion.config_loader import get_env, get_settings
from rag_ingestion.ports import Clock, DocumentLoader, EmbeddingProvider, VectorStore

# Chunkings
from rag_ingestion.textchunker.langchain.LangChainChunker import LangChainChunker

logger = logging.getLogger(__name__)


# ==============================================================================
# ORCHESTRATOR CLASS
# ==============================================================================
class SearchKnowledgebase:
    """
    ### Orchestrator Class (Coordinator Class)

    Executes the process in 3 steps:
    1. **Data Setup:** Selecting the appropriate Loader (S3 or Local).
    2. **Logic Setup:** Selecting the chunking strategy (LangChain).
    3. **Execution (Pipeline):** Unified processing loop (Load -> Chunk -> Embed -> Store).
    """

    def __init__(
        self,
        client: EmbeddingProvider,
        database_store: VectorStore,
        data_loader: DocumentLoader,
        embedding_model: str,
        batch_size: int = 50,
        force_refresh: bool = False,
        strategy_name: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        on_document: Callable | None = None,
        persist_metrics: bool = True,
        metrics_run_id: str | None = None,
        clock: Clock | None = None,
    ):
        self.client = client
        self.store = database_store
        self.model = embedding_model
        self.batch_size = batch_size
        self.data_loader = data_loader
        self._force_refresh = force_refresh

        # Explicit overrides (used by the experiment runner); when None,
        # the strategy/size/overlap come from the YAML configuration.
        self.strategy_override = strategy_name
        self.chunk_size_override = chunk_size
        self.chunk_overlap_override = chunk_overlap

        # Optional quality hook (evaluation layer):
        # on_document(object_key, documents_list, processed_chunks) -> dict
        # returned fields are merged into the per-document record
        self.on_document = on_document

        # Per-document records are persisted to the metrics DB on every
        # ingestion (metrics are always on). The experiment runner disables
        # this (persist_metrics=False) because it persists with its own
        # experiment_id.
        self.persist_metrics = persist_metrics
        # "Now" comes from the Clock port (CLAUDE.md), never datetime.now()
        # inside feature logic. SystemClock is the default; the composition
        # root or tests may inject a deterministic fake instead.
        self.clock: Clock = clock if clock is not None else SystemClock()
        self.metrics_run_id = metrics_run_id or (
            "ingestion_" + self.clock.now_utc().strftime("%Y%m%d_%H%M%S")
        )

        # E2 metrics: per-document results (phase timings + cost counters)
        self.document_results: list[dict] = []
        # Accumulated storage time in ms (all insert_batch calls)
        self._storage_ms_total = 0.0
        # Chunker used for the last processed document (counter access)
        self.last_chunker = None
        self.last_strategy_name = None

        # ======================================================================
        # PHASE: Verification and Startup
        # ======================================================================
        count = self.store.count()
        logger.info("Vector database state: %d documents.", count)

        if count > 0 and not force_refresh:
            logger.info("SKIP: Database not empty. Ingestion skipped.")
        else:
            logger.info("START: Launching unified ETL process...")
            self.perform_ingestion()

    def perform_ingestion(self):
        batch_items = []
        files_processed = 0
        files_skipped = 0
        files_failed = 0

        object_generator = self.data_loader.list_objects()

        for object_key in object_generator:
            logger.info("Processing: %s", object_key)

            try:
                # Loader now returns a list of pages (List[Document])
                documents_list, file_metadata = self.data_loader.load_file_with_metadata(object_key)

                if not documents_list:
                    files_skipped += 1
                    continue

                # Add line numbering before chunking
                self._add_line_numbers_to_documents(documents_list)

                # Enrich each page with general file metadata (if loader hasn't done so).
                # Although updated loaders already do this, this step is a great safeguard.
                for doc in documents_list:
                    for key, value in file_metadata.items():
                        # If key is missing from the page, OR if the page has None under this key
                        if key not in doc.metadata or doc.metadata.get(key) is None:
                            doc.metadata[key] = value

                # Counter baselines (for per-document deltas).
                # Note: only the embedding client and storage counters persist
                # across documents; the strategy object is created anew for
                # each document by the LangChainChunker factory, so its cost
                # counters (llm_calls, fallbacks) are read as absolutes below.
                emb_requests_before = getattr(self.client, "http_requests", 0)
                emb_texts_before = getattr(self.client, "texts_embedded", 0)
                storage_before = self._storage_ms_total

                doc_start = time.perf_counter()

                # 3. CHUNKING (Transform) - Pass LIST OF DOCUMENTS and file metadata
                t0 = time.perf_counter()
                processed_chunks = self._transform_to_chunks(
                    object_key, documents_list, file_metadata
                )
                chunking_ms = (time.perf_counter() - t0) * 1000

                # 4. EMBEDDING & BATCHING
                t0 = time.perf_counter()
                self._embed_and_queue_batch(object_key, processed_chunks, batch_items)
                embedding_ms = (time.perf_counter() - t0) * 1000

                total_ms = (time.perf_counter() - doc_start) * 1000

                # Quality hook (evaluation layer): computes e.g. coverage /
                # coherence and returns fields merged into the record
                extra: dict = {}
                if self.on_document:
                    extra = self.on_document(object_key, documents_list, processed_chunks) or {}

                record = {
                    "source": object_key,
                    "strategy": self.last_strategy_name,
                    "num_chunks": len(processed_chunks),
                    "chunking_ms": round(chunking_ms, 2),
                    "embedding_ms": round(embedding_ms, 2),
                    "storage_ms": round(self._storage_ms_total - storage_before, 2),
                    "total_ms": round(total_ms, 2),
                    "embedding_http_requests": getattr(self.client, "http_requests", 0)
                    - emb_requests_before,
                    "texts_embedded": getattr(self.client, "texts_embedded", 0) - emb_texts_before,
                    "llm_calls": self._strategy_counters()["llm_calls"],
                    "fallbacks": self._strategy_counters()["fallbacks"],
                    "timestamp": self.clock.now_utc().isoformat(),
                }
                record.update(extra)
                self.document_results.append(record)

                # Metrics are always on: the per-document record
                # is stored in the metrics database (best-effort, does not block ingestion)
                if self.persist_metrics:
                    self._persist_document_record(record)

                files_processed += 1

            except Exception as e:
                files_failed += 1
                logger.error("Error processing file %s: %s", object_key, e)
                continue

        if batch_items:
            t0 = time.perf_counter()
            self.store.insert_batch(batch_items)
            final_flush_ms = (time.perf_counter() - t0) * 1000
            self._storage_ms_total += final_flush_ms
            # Attribute the final flush to the last processed document
            if self.document_results:
                self.document_results[-1]["storage_ms"] = round(
                    self.document_results[-1]["storage_ms"] + final_flush_ms, 2
                )

        if files_processed == 0 and (files_skipped > 0 or files_failed > 0):
            # No file was ingested although the loader reported work: surface the
            # failure instead of reporting a misleading green "0 files" run.
            raise RuntimeError(
                "Ingestion attempted "
                f"{files_skipped + files_failed} file(s) but ingested none "
                f"(skipped={files_skipped}, failed={files_failed}); "
                "check the data source (loader, S3 prefix, or local directory)."
            )

        logger.info(
            "PROCESS COMPLETE. Files processed: %d, skipped: %d, failed: %d",
            files_processed,
            files_skipped,
            files_failed,
        )

    def _strategy_counters(self) -> dict:
        """Read cost counters from the last used chunking strategy (if any)."""
        strategy = getattr(getattr(self, "last_chunker", None), "last_strategy", None)
        return {
            "llm_calls": getattr(strategy, "llm_calls", 0),
            "fallbacks": getattr(strategy, "fallbacks", 0),
        }

    def _persist_document_record(self, record: dict) -> None:
        """
        Best-effort save of the per-document record to the metrics database
        (rag_chunking_metrics). A save error does not abort ingestion.
        """
        try:
            import platform
            from dataclasses import fields

            from rag_ingestion.metrics import ChunkingRunMetrics, get_repository

            valid = {f.name for f in fields(ChunkingRunMetrics)}
            data = {k: v for k, v in record.items() if k in valid}
            data["experiment_id"] = self.metrics_run_id
            data.setdefault("num_chunks", 0)
            data.setdefault("timestamp", self.clock.now_utc().isoformat())
            data["batch_size"] = self.batch_size
            data["force_refresh"] = self._force_refresh
            data["embedding_model"] = self.model
            data["llm_model"] = get_env("CHAT_MODEL")
            data["python_version"] = platform.python_version()

            get_repository().insert_chunking_metrics(ChunkingRunMetrics(**data))
        except Exception as e:
            logger.warning("Failed to save document metrics for '%s': %s", record.get("source"), e)

    def _transform_to_chunks(
        self, object_key: str, documents_list: list[Document], base_metadata: dict
    ) -> list[dict]:
        """
        Transforms pages into a list of chunks with unified metadata.

        Note: All incoming files are pre-converted .md files from Project 1.
        The original file extension is read from metadata (field 'extension')
        so that the correct chunking strategy can be selected.
        Falls back to 'def' if the original extension is unknown.
        """
        settings = get_settings()
        chunk_module = settings.get("chunking.module", "langchain")

        # All files arriving here are .md (pre-converted by Project 1).
        # We read the ORIGINAL extension from metadata to select the correct
        # chunking strategy (e.g., pdf -> recursive, xlsx -> def).
        # Falls back to 'def' if original extension is not stored in metadata.
        original_ext = base_metadata.get("extension", "")
        ext = original_ext if original_ext and original_ext != ".md" else ".md"

        chunk_size, chunk_overlap, strategy = self._get_chunk_config(chunk_module, ext)

        logger.info("LOGIC LAYER: LangChainChunker selected. Strategy: %s", strategy)
        chunker_engine = LangChainChunker(
            strategy, chunk_size, chunk_overlap, embedding_client=self.client
        )
        self.last_chunker = chunker_engine
        self.last_strategy_name = strategy
        processed_chunks = chunker_engine.process_content(documents_list)

        # Add line numbers to chunks
        self._add_line_numbers_to_chunks(processed_chunks, documents_list)

        return processed_chunks

    def _embed_and_queue_batch(
        self, object_key: str, processed_chunks: list[dict], batch_items: list[dict]
    ) -> None:
        """
        Generates embeddings for chunks and adds them to the queue (batch).
        """
        for item in processed_chunks:
            text_content = item["text"]
            metadata = item["metadata"]

            # Generate vector
            try:
                vec = self.client.embed_query(text_content)
            except Exception as e:
                # Embedding outage: the chunk cannot be indexed - skip it
                # but keep the document alive so the per-document metrics
                # record is still written (texts_embedded reflects the loss)
                logger.error("Embedding failed, chunk not indexed (%s): %s", object_key, e)
                continue

            batch_items.append({"text": text_content, "vector": vec, "metadata": metadata})

            # Check batch size and send (timed: part of storage phase)
            if len(batch_items) >= self.batch_size:
                t0 = time.perf_counter()
                self.store.insert_batch(batch_items)
                self._storage_ms_total += (time.perf_counter() - t0) * 1000
                batch_items.clear()

    def _get_chunk_config(self, module_name: str, ext: str) -> tuple[int, int, str]:
        """
        Universal method for fetching chunking configuration from the settings object.
        Replaces hardcoded match/case.

        Logic:
        0. If an explicit override was provided (experiment runner), use it.
        1. Looks for config at: chunking.strategies.{module_name}.{ext_without_dot}
        2. If not found, looks at: chunking.strategies.{module_name}.def (module fallback)
        3. Fetches parameters, filling gaps with global default values.
        """
        settings = get_settings()

        if self.strategy_override is not None:
            size = (
                self.chunk_size_override
                if self.chunk_size_override is not None
                else settings.get("chunking.default_size")
            )
            overlap = (
                self.chunk_overlap_override
                if self.chunk_overlap_override is not None
                else settings.get("chunking.default_overlap")
            )
            return int(size), int(overlap), self.strategy_override

        clean_ext = ext.lstrip(".").lower()
        if not clean_ext:
            clean_ext = "def"

        base_path = f"chunking.strategies.{module_name}"
        ext_config = settings.get(f"{base_path}.{clean_ext}")

        if not ext_config:
            logger.debug(
                "No strategy for '%s' in module '%s'. Using 'def' fallback.", clean_ext, module_name
            )
            ext_config = settings.get(f"{base_path}.def")

        if not ext_config:
            logger.warning("CRITICAL: No 'def' fallback config for module '%s'!", module_name)
            ext_config = {}

        global_default_size = settings.get("chunking.default_size")
        global_default_overlap = settings.get("chunking.default_overlap")

        chunk_size = ext_config.get("size", global_default_size)
        chunk_overlap = ext_config.get("overlap", global_default_overlap)

        strategy = ext_config.get("strategy", "recursive")

        return int(chunk_size), int(chunk_overlap), str(strategy)

    def _add_line_numbers_to_documents(self, documents_list: list[Document]) -> None:
        """
        Adds to each page's metadata the line range in the original Markdown file.
        document_line_start/end = range of the entire page
        """
        current_line = 1

        for doc in documents_list:
            line_count = doc.page_content.count('\n') + 1

            doc.metadata['document_line_start'] = current_line
            doc.metadata['document_line_end'] = current_line + line_count - 1

            current_line += line_count

        logger.info(
            "Page numbering: %d pages, %d lines total", len(documents_list), current_line - 1
        )

    def _add_line_numbers_to_chunks(
        self, chunks: list[dict[str, Any]], documents_list: list[Document]
    ) -> None:
        """
        Adds to each chunk:
        1. document_line_start/end - range of the SOURCE PAGE (copied)
        2. embedding_line_start/end - range of the CHUNK in the original file (calculated)
        """
        # Track the search position per page so a chunk whose text repeats on a page
        # is located at its own occurrence, not always the first one in the page.
        page_last_position: dict[int, int] = {}

        for chunk in chunks:
            chunk_text = chunk["text"]
            chunk_metadata = chunk["metadata"]

            chunk_page_number = chunk_metadata.get("page_number")

            if chunk_page_number is None:
                logger.warning("Chunk without page_number - skipping line numbering")
                continue

            # Find the source page
            original_doc = None
            for doc in documents_list:
                if doc.metadata.get("page_number") == chunk_page_number:
                    original_doc = doc
                    break

            if original_doc is None:
                logger.warning("Page %s not found", chunk_page_number)
                continue

            # 1. COPY page range to chunk (document_line_*)
            page_line_start = original_doc.metadata.get("document_line_start", 1)
            page_line_end = original_doc.metadata.get("document_line_end", 1)

            chunk_metadata["document_line_start"] = page_line_start  # Range of entire page
            chunk_metadata["document_line_end"] = page_line_end  # Range of entire page

            # 2. CALCULATE chunk range (embedding_line_*)
            page_text = original_doc.page_content
            start = page_last_position.get(chunk_page_number, 0)
            chunk_position = page_text.find(chunk_text, start)

            if chunk_position == -1:
                # Fallback - if chunk not found, use entire page range and allow the
                # next chunk on this page to search from the start again.
                logger.debug("Chunk not found in page %s text", chunk_page_number)
                page_last_position[chunk_page_number] = 0
                chunk_metadata["embedding_line_start"] = page_line_start
                chunk_metadata["embedding_line_end"] = page_line_end
                continue

            # Advance the per-page cursor so the next chunk (which may share text)
            # is located at its own position rather than the first occurrence.
            page_last_position[chunk_page_number] = chunk_position + len(chunk_text)

            # Count lines before the chunk (within the page)
            text_before_chunk = page_text[:chunk_position]
            lines_before = text_before_chunk.count('\n')

            # Count lines in the chunk itself
            lines_in_chunk = chunk_text.count('\n')

            # Calculate GLOBAL chunk range in the file
            chunk_line_start = page_line_start + lines_before
            chunk_line_end = chunk_line_start + lines_in_chunk

            # If chunk has content and does not end with \n, it occupies one more line
            if chunk_text and not chunk_text.endswith('\n'):
                chunk_line_end += 1

            chunk_metadata["embedding_line_start"] = chunk_line_start  # Chunk range
            chunk_metadata["embedding_line_end"] = chunk_line_end  # Chunk range

        logger.info("Chunk numbering: %d chunks processed", len(chunks))
