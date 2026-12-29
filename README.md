# PYTHON-RagIngestion

**RAG ingestion (ETL) service** — builds the ISO 20022 knowledge base: loads
documents (S3/MinIO or a local directory) → chunks them (strategies
`fixedSize` / `sentenceBased` / `semanticChunker` / `agentic`) → embeds them →
writes vectors and metadata into Qdrant. It also ships a **chunking-experiment
suite** (`manual_metrics/`) that measures the quality and cost of each strategy.

> Carved out of `PYTHON-Agent-MCP` (the donor project). It is a standalone
> service — it depends on no other project under `RAG-projects/`, and talks to
> the outside world only over the network (Qdrant, S3, the embedding model, the
> LLM used by the `agentic` chunking strategy, and Postgres for metrics).

## Entry points

| Goal | Command |
|---|---|
| One-shot ETL ingestion | `uv run python -m rag_ingestion` |
| All experiments | `uv run python -m rag_ingestion.manual_metrics.run_experiments --exp all` |
| A single experiment | `uv run python -m rag_ingestion.manual_metrics.run_experiments --exp E3` |
| Thesis pipeline (experiments → statistics → CSV/LaTeX export) | `uv run python -m rag_ingestion.manual_metrics.thesis_pipeline` |
| Rebuild the BM25 sparse index for a collection | `uv run python -m rag_ingestion.manual_metrics.build_bm25_index <collection>` |
| List / clean up Qdrant collections (maintenance) | `uv run python -m rag_ingestion.manual_metrics.maintain_list_collections` / `maintain_collection_cleanup` |

Ingestion is **one-shot** (it starts, loads, chunks, embeds, upserts into Qdrant
and exits). Re-run it whenever you need to ingest again (exit code `0` = success,
`1` = error).

## Layout
```
rag_ingestion/
├── __main__.py                # python -m rag_ingestion -> KnowledgeBaseIngestion.main()
├── KnowledgeBaseIngestion.py  # ETL entry point
├── KnowledgebasePipeline.py   # pipeline: load -> chunk -> embed -> upsert (Qdrant)
├── InitialConfig.py           # composition root: config -> adapters -> orchestrator
├── ports/                     # contracts (typing.Protocol): Clock, DocumentLoader,
│                              #   EmbeddingProvider, VectorStore, MetricsRepository + domain errors
├── adapters/                  # implementations (the only layer that imports infra/vendor SDKs)
│   ├── clock/                 # SystemClock (production clock)
│   ├── embeddings/            # embedding client (httpx, batch, retry, cost counters)
│   ├── vectorstore/           # QdrantDatabaseStore (upsert, metadata) + build_sparse_vectors
│   ├── loaders/               # S3/MinIO loader, local loader, S3 layer (boto3)
│   └── metrics/               # Postgres (psycopg2) / file (JSONL) metrics repositories
├── MetadataModels.py          # metadata contracts (pydantic v2)
├── Bm25Index.py               # pure BM25 statistics (domain) — no vendor imports
├── config_loader.py           # config (config/*.yaml + env + CLI); the only os.environ reader
├── observability/             # PII masking + central logging setup (structlog)
├── textchunker/               # chunking strategies (LangChain)
├── evaluation/                # chunk-quality metrics (chunk_metrics)
├── metrics/                   # metrics domain: models, repository interface + factory
├── tools/                     # helper CLI tools (rag_metrics, tool_iso_rag)
├── manual_metrics/            # experiments (run_experiments, thesis_pipeline, build_bm25_index, …)
│   └── results/               # sample experiment outputs (CSV/Tex/JSON)
├── inputs/                    # ISO 20022 corpus (3 .md + metadata .json)
└── init/*.sql                 # reference DDL (the source of truth is the Postgres adapter)
config/                        # YAML profiles + experiment config (one level ABOVE the package)
tests/
├── containers.py              # pinned image tags (Qdrant, Postgres) + session fixtures
├── fakes.py                   # fake port implementations (FakeClock, InMemoryVectorStore, …)
├── unit/                      # unit tests (pytest, no infrastructure)
├── contracts/                 # per-port contract suites (parameterized: fake + real)
└── manual/                    # integration scripts (strategies, S3, metrics)
docker-compose.yml             # local infra (Qdrant + Postgres); tags match tests/containers.py
Makefile                       # `make check` = quality gate, `make coverage`, `make format`
.github/workflows/             # ci.yml (gate on every PR), release.yml (on v* tags)
```
The architecture rules (ports/adapters, single `os.environ` reader, UTC times,
coverage thresholds) live in `CLAUDE.md`.

> `config_loader.py` looks for `config/` **one level above** the package — so
> `config/` sits at the project root and `config_loader.py` lives directly inside
> the package. In Docker: `PYTHONPATH=/app`, code under `/app/rag_ingestion/`,
> `config/` under `/app/config/`.

## Data source
- **S3/MinIO** — `data_s3_source.input_path` (prefix), `S3_*` in `.env`.
- **Local** — `data_source.local_input_path` (a directory); by default
  `rag_ingestion/inputs/` (3 `.md` documents + their `.json` metadata).
- The mode is chosen by `data_source.type` (`s3` / `local`) in the active profile
  (`default.yaml` / `dev.yaml`, overridden by `--prof` / `APP_PROFILE`).

Profiles are deep-merged in order: `default.yaml` → `<profile>.yaml`. The active
profile comes from `--prof/--profile` (CLI) > `APP_PROFILE` (env) > `default`.
Config can also be overridden per key with `APP__SECTION__KEY` env vars.

## Networking (env vars)
| Variable(s) | Purpose |
|---|---|
| `S3_*`, `AWS_CA_BUNDLE` | S3/MinIO (document source) |
| `QDRANT_API`, `QDRANT_API_KEY` | vector store (destination) |
| `EMBEDDING_*` | embedding model (provider, base URL, model, dim, batch, …) |
| `CHAT_*` | LLM used by the `agentic` chunking strategy |
| `METRICS_STORAGE_TYPE`, `METRICS_DB_*` / `RAG_METRICS_FILE` | metrics (Postgres or JSONL) |
| `MANUAL_METRICS_*` | experiments (data source: S3 vs local, S3 bucket/prefix) |
| `COST_*` | token-pricing (USD per 1M tokens) for cost metrics |
| `ISO20022_*_COLLECTION_NAME` | Qdrant collection names |
| `SSL_VERIFY`, `TRUST_ENV_*` | TLS / trust-store overrides for outbound HTTP |
| `APP_PROFILE` | config profile (`default` / `dev`) |

The full list, with placeholder values, is in `.env.example`.

## Local setup
```bash
cp .env.example .env                     # fill in the real values
uv sync                                  # install dependencies (creates .venv)
uv run python -m rag_ingestion           # run the ETL
uv run python -m rag_ingestion.manual_metrics.run_experiments --exp E1   # one experiment
```

For local development you need Qdrant and (for Postgres metrics) Postgres:
```bash
docker compose up -d                     # Qdrant + Postgres (tags from tests/containers.py)
```

## Docker
```bash
docker build -t python-rag-ingestion .
docker run --env-file .env python-rag-ingestion
```

## Tests & quality gate
The single quality gate (`make check` = ruff format + ruff check + mypy strict +
pytest with a 90% coverage threshold for `observability/`, `config_loader` and
`MetadataModels`):
```bash
make check      # or, without make:
uv run ruff format --check && uv run ruff check && uv run mypy && uv run pytest -q --cov --cov-report=term
```
Coverage report with the missing-line list: `make coverage`.

The **Testcontainers** tier (Qdrant + Postgres, image tags pinned in
`tests/containers.py`) only runs when a Docker daemon is reachable — without one
those contract legs are **skipped** (intentional, not an error). To run them
locally, add your user to the docker group and log out/in again:
```bash
sudo usermod -aG docker $USER           # then fully log out / log back in
```
S3 in the contract suite is mocked in-process (`moto`) — no Docker, no network.
Unit tests (`tests/unit/`) need no infrastructure, including the architecture
boundary tests: the single `os.environ` reader (`test_env_boundary.py`) and the
ban on naive `datetime.now()` (`test_utc_timestamps.py`).

Scripts under `tests/manual/` are **integration** scripts — they need live
infrastructure (Qdrant, S3, the embedding model / LLM):
```bash
uv run python tests/manual/check_s3.py                    # S3 access
uv run python tests/manual/verify_sentence_strategy.py    # sentence_based strategy
uv run python tests/manual/verify_semantic_strategy.py    # semantic strategy
uv run python tests/manual/verify_agentic_strategy.py     # agentic strategy (LLM)
uv run python tests/manual/verify_etap2_counters.py       # cost counters
```
Run them directly (not through `pytest`) — they are verification scripts, not
unit tests.

## Conventions
- All project text — code comments, docstrings, log lines, user-facing strings —
  is written in **English**. (Test *data* that exercises the chunker on Polish
  input, e.g. the `sentence_based` / `fixed_size` fixtures, stays in Polish on
  purpose — it is input, not UI text.)
- Python `>=3.12`, managed with `uv` (always `uv run …`, never system Python).
- Secrets (API keys, credentials) come from the environment / deploy secret store
  at runtime — never from YAML profiles or the repo.
- Time is always UTC; every `datetime.now()` / `today()` / `utcnow()` in the
  package is banned (enforced by `tests/unit/test_utc_timestamps.py`).
