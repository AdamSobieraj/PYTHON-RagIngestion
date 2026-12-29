import logging
import random
import time
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings

from rag_ingestion.config_loader import get_env

logger = logging.getLogger(__name__)


class LocalEmbeddingClient(Embeddings):
    """
    Embedding client for local servers (LM Studio, LocalAI, Ollama),
    which bypasses the strict validations of the `langchain_openai` library.

    Sends raw HTTP requests, handling specific JSON formatting errors (HTTP 400).
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int | None = None,
    ):

        # Configuration from arguments or environment variables (.env)
        self.base_url = base_url or get_env("EMBEDDING_BASE_URL")
        self.api_key = api_key or get_env("EMBEDDING_API_KEY")
        self.model = model or get_env("EMBEDDING_MODEL")
        try:
            self.dimensions = int(dimensions or get_env("EMBEDDING_DIM"))
        except (TypeError, ValueError):
            # No explicit dimension and no EMBEDDING_DIM in the environment:
            # fall back to the common OpenAI default (mirrors InitialConfig).
            self.dimensions = 1536

        # Retry mechanism configuration
        self.max_retries = int(get_env("EMBEDDING_MAX_RETRIES", "3"))
        self.base_delay = float(get_env("EMBEDDING_DELAY", "1.0"))

        # Read timeout (seconds) for one embedding HTTP request.
        # Local models (e.g. 4B on LM Studio) can need minutes per batch.
        self.timeout = int(get_env("EMBEDDING_TIMEOUT", "600"))

        # Limit on the number of texts sent in a single HTTP request
        self.batch_size = batch_size or int(get_env("EMBEDDING_BATCH_SIZE", "16"))

        # EOS token workaround. Some local embedding models (e.g. Qwen3-Embedding
        # via llama.cpp) use last-token pooling and were trained with an EOS/SEP at
        # the end of the text. When the GGUF header does not declare
        # add_eos_token=true, llama.cpp computes the vector from the last word
        # instead of the EOS state (lower retrieval quality) and warns about it.
        # Instead of patching the GGUF we can append the model's EOS token to every
        # text on the client side. Toggle with EMBEDDING_APPEND_EOS; the token
        # string itself is read from EMBEDDING_EOS_TOKEN.
        self.append_eos = get_env("EMBEDDING_APPEND_EOS", "false").lower() in ('true', '1', 't')
        self.eos_token = get_env("EMBEDDING_EOS_TOKEN", "")

        self.endpoint_url = f"{self.base_url}"

        # 2. Initialize a persistent HTTP client (connection pooling speeds up
        # the ingestion loop). httpx is the project-standard outbound HTTP stack
        # (CLAUDE.md), replacing requests.
        # SSL verification disabled by default (bypassing corporate network
        # blocks), unless explicitly enabled in .env
        self._verify = get_env("SSL_VERIFY", "False").lower() in ("true", "1", "t")

        # Trust environment CA configuration by default; TRUST_ENV_FALSE forces
        # ignoring system/Python CA certificates, TRUST_ENV_TRUE forces trusting
        # them (same precedence as the previous requests-based implementation).
        self._trust_env = True
        if get_env("TRUST_ENV_FALSE", "False").lower() in ("true", "1", "t"):
            self._trust_env = False
        if get_env("TRUST_ENV_TRUE", "False").lower() in ("true", "1", "t"):
            self._trust_env = True

        self._client = httpx.Client(
            verify=self._verify,
            trust_env=self._trust_env,
            timeout=self.timeout,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )

        # Cost counters (E2 metrics): number of successful HTTP calls
        # and number of texts sent for embedding.
        self.http_requests = 0
        self.texts_embedded = 0

        eos_info = (
            f" | EOS append: ON (token={self.eos_token!r})"
            if (self.append_eos and self.eos_token)
            else ""
        )
        logger.info(
            f"Initialized LocalEmbeddingClient: {self.model} @ {self.endpoint_url}{eos_info}"
        )

    def reset_counters(self) -> None:
        """Reset cost counters (call between documents / experiments)."""
        self.http_requests = 0
        self.texts_embedded = 0

    def _clean_text(self, text: Any) -> str:
        """Private method for cleaning a single text."""
        if hasattr(text, 'page_content'):
            text = text.page_content

        clean = str(text).replace("\n", " ").strip()
        # Guard against an empty string within a batch
        return clean if clean else " "

    def _append_eos(self, text: str) -> str:
        """Append the configured EOS token when EMBEDDING_APPEND_EOS is enabled.

        The token is appended directly (no separator): EOS is a boundary token,
        so it must stand alone at the very end of the text. Empty placeholders
        are left untouched.
        """
        if self.append_eos and self.eos_token and text.strip():
            return f"{text}{self.eos_token}"
        return text

    def _post_with_retry(self, payload: dict) -> list[list[float]]:
        """
        Main engine sending HTTP requests with built-in Retry, Backoff and Jitter.
        Returns a list of embedding vectors.
        """

        for attempt in range(self.max_retries):
            try:
                logger.info(f"Sending POST to {self.endpoint_url} with verify={self._verify}")
                response = self._client.post(
                    self.endpoint_url,
                    json=payload,
                    timeout=self.timeout,
                )

                if response.status_code == 200:
                    self.http_requests += 1
                    data = response.json()

                    # Cost usage hook: the OpenAI-compatible embeddings API
                    # reports prompt (input) tokens in "usage"; when the
                    # server reports nothing (e.g. local LM Studio), the
                    # tokens are estimated from the payload texts
                    try:
                        from rag_ingestion.tools.rag_metrics import (
                            estimate_tokens,
                            log_cost_usage,
                        )

                        usage = data.get("usage") or {}
                        reported = int(usage.get("prompt_tokens") or 0)
                        if reported > 0:
                            input_tokens = reported
                            estimated = False
                        else:
                            raw_input = payload.get("input", "")
                            texts = raw_input if isinstance(raw_input, list) else [raw_input]
                            input_tokens = sum(estimate_tokens(t) for t in texts)
                            estimated = True
                        if input_tokens > 0:
                            log_cost_usage(
                                model=self.model,
                                section="embedding",
                                input_tokens=input_tokens,
                                output_tokens=0,
                                provider=get_env("EMBEDDING_PROVIDER", "local"),
                                estimated=estimated,
                            )
                    except Exception as cost_err:
                        logger.warning(f"Cost usage (embedding): {cost_err}")

                    if "data" in data and len(data["data"]) > 0:
                        # Return the list of vectors (whether it is a single text or a batch)
                        # The OpenAI API orders results in the 'data' array, we must extract them correctly
                        sorted_data = sorted(data["data"], key=lambda x: x.get("index", 0))
                        return [item["embedding"] for item in sorted_data]
                    else:
                        raise ValueError(f"Invalid response format: {data}")

                # HTTP 400 - some servers reject a raw string, requiring a single-element list
                if response.status_code == 400 and isinstance(payload["input"], str):
                    logger.warning(
                        "HTTP 400. Switching payload to a list (['text']) for subsequent attempts."
                    )
                    payload["input"] = [payload["input"]]

                if attempt == self.max_retries - 1:
                    raise RuntimeError(
                        f"Server error after {self.max_retries} attempts: HTTP {response.status_code} - {response.text}"
                    )

                sleep_time = (self.base_delay * (2**attempt)) + random.uniform(0.1, 1.5)
                logger.warning(
                    f"Server refused (HTTP {response.status_code}). Retrying attempt {attempt + 1}/{self.max_retries - 1} in {sleep_time:.2f}s..."
                )
                time.sleep(sleep_time)

            except httpx.RequestError as e:
                if attempt == self.max_retries - 1:
                    logger.error(f"CRITICAL NETWORK ERROR after {self.max_retries} attempts: {e}")
                    raise e

                sleep_time = (self.base_delay * (2**attempt)) + random.uniform(0.1, 1.5)
                logger.warning(
                    f"Network problem: {e}. Retrying attempt {attempt + 1}/{self.max_retries - 1} in {sleep_time:.2f}s..."
                )
                time.sleep(sleep_time)

        return []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Generates embeddings for a list of texts using BATCHING (grouping).
        Significantly reduces the number of HTTP requests and speeds up the process.
        """
        if not texts:
            return []

        all_embeddings = []
        clean_texts = [self._append_eos(self._clean_text(t)) for t in texts]

        # Split the large list of texts into smaller packs (chunks) according to self.batch_size
        for i in range(0, len(clean_texts), self.batch_size):
            batch = clean_texts[i : i + self.batch_size]

            payload = {"input": batch, "model": self.model}

            logger.debug(f"Sending batch {i // self.batch_size + 1} (size: {len(batch)} texts)")
            batch_embeddings = self._post_with_retry(payload)
            self.texts_embedded += len(batch)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """
        Generates an embedding for a single text.
        """
        clean_text = self._clean_text(text)

        # Guard against empty text (returns all zeros for a fast response)
        if clean_text == " ":
            return [0.0] * self.dimensions

        clean_text = self._append_eos(clean_text)

        payload = {
            "input": [clean_text],  # We usually send it as a single-element array
            "model": self.model,
        }

        embeddings = self._post_with_retry(payload)
        self.texts_embedded += 1
        return embeddings[0] if embeddings else [0.0] * self.dimensions
