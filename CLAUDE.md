# CLAUDE.md — PYTHON-RagIngestion (batch RAG-ingestion ETL)

Project-tailored instance of the organization's universal template. The template's
HTTP-serving sections (FastAPI routers, `Depends` graph, OpenAPI contracts, CORS,
OAuth2, REST semantics, Redis, rate limiting, i18n email copy) were dropped — this
service is a **batch ETL pipeline**: load markdown from S3/local → chunk (experiment
strategies) → embed → store in Qdrant, with metrics persistence and chunking
experiments. Rules below are the ones that apply here.

## Per-project values

- Python: `>=3.12` (Dockerfile: `uv:python3.12-bookworm-slim`).
- Vector store: **Qdrant** (image tag pinned in `tests/containers.py`, matched by
  `qdrant-client` in `uv.lock`).
- Metrics store: **Postgres** (optional; `file` JSONL fallback) behind the
  `MetricsRepository` port, selected by `METRICS_STORAGE_TYPE`.
- Source storage: S3-compatible (contracts use `moto` in-process; official MinIO
  image is gone from Docker Hub, so no MinIO in `docker-compose.yml`).
- Config profiles: **YAML** (not JSON) in `config/`: `default.yaml` +
  `<profile>.yaml`, deep-merged; profile from `--prof/--profile` CLI > `APP_PROFILE`
  env > `default`.
- No HTTP layer, no user-facing API: no routers, no OpenAPI export, no CORS.

## Toolchain & quality gates

- `uv` for dependencies (`uv.lock` committed; CI uses `uv sync --frozen`). Always
  `uv run …`, never system python.
- `ruff` for lint **and** format; `mypy` strict. Quality gate (one command,
  `make check`): `uv run ruff format --check && uv run ruff check && uv run mypy
  && uv run pytest -q --cov --cov-report=term`. A task is done only when the gate
  is green.
- Coverage thresholds (pyproject `[tool.coverage.report] fail_under = 90`) are
  enforced for `rag_ingestion.observability`, `rag_ingestion.config_loader`,
  `rag_ingestion.MetadataModels`. `[tool.coverage.run] source` takes **dotted
  module names** — file paths there are silently not measured.
- Tests first, then implementation. No `Any` in signatures, no bare
  `# type: ignore`, no `# noqa` without a justification comment.
- No new dependency without justification in the PR (bundle size, maintenance,
  license, alternatives considered).

## Architecture: ports and adapters

- `ports/` — `typing.Protocol` definitions (`Clock`, `DocumentLoader`,
  `EmbeddingProvider`, `VectorStore`, `MetricsRepository`) + domain error types.
  Zero infrastructure imports: may import only stdlib/pydantic types.
- `adapters/` — one subpackage per concern (`clock/`, `embeddings/`,
  `loaders/`, `vectorstore/`). Only place where vendor SDKs (`qdrant_client`,
  `psycopg2`, `boto3`, `httpx`, `langchain_*`) are imported.
- `ports/clock.py` + `adapters/clock/system.py` — "now" always comes from the
  `Clock` port (`SystemClock.now_utc()` → `datetime.now(UTC)`); feature code never
  calls `datetime.now()` directly. **Time is always UTC**: every naive
  `datetime.now()`/`today()`/`utcnow()` call in the package is banned and enforced
  by an AST scan in `tests/unit/test_utc_timestamps.py`.
- Composition root: `InitialConfig.py` — chooses concrete adapters from config
  (`data_source.type` → S3 vs local loader; `METRICS_STORAGE_TYPE` → Postgres vs
  file). Features/pipelines never construct vendors directly.
- `textchunker/` strategies and `evaluation/` are experiment slices: they consume
  ports, not adapters. `Bm25Index`, `KnowledgebasePipeline` orchestrate through
  ports and the `Clock`.
- Swapping an implementation (different vector store, DB, embedding provider) =
  new adapter + config value, zero changes in pipelines. If a swap forces changes
  there, the port boundary is wrong — fix the port.

## Configuration (single boundary, enforced)

- **`config_loader.py` is the only module that touches `os.environ`/`os.getenv`**
  in library code. Everything else reads env via `config_loader.get_env(...)`.
  Enforced by the scan in `tests/unit/test_env_boundary.py` (boundary test fails
  the gate on any new direct read).
- Documented exception: `rag_ingestion/tools/` and `rag_ingestion/manual_metrics/`
  are CLI entry points (experiment scripts), not libraries — they may read env
  directly. New library modules must not copy that pattern.
- Secrets (API keys, credentials) come from the environment / deploy secret store
  at runtime, never from YAML profiles or the repo. `.env.example` documents every
  variable with an empty/placeholder value.
- `config_loader` also supports `APP__SECTION__KEY` env overrides (deep-merge into
  the YAML config) and `APP_PROFILE`.
- Non-secret, per-environment values live in `config/*.yaml` profiles; each profile
  is a named, committed artifact.

## Data

- Metrics models are plain dataclasses in `metrics/models.py`; timestamps are
  **tz-aware UTC ISO strings**. `FileMetricsRepository` treats legacy naive rows
  as UTC when filtering.
- Postgres DDL lives with its adapter (`CREATE TABLE IF NOT EXISTS` inside
  `metrics/repository_postgres.py`); the table-name list in `tests/containers.py`
  is pinned and contract-tested (`test_metrics_repository_contract.py` inspects the
  adapter source for every table). No manual DDL in pipelines.
- Every `MetricsRepository` implementation must pass the same contract suite
  (`tests/contracts/test_metrics_repository_contract.py`, params: file + postgres).

## Privacy, security & observability

- Never log sensitive content (documents, PII, tokens). `print` is banned in
  library code; structured logging via structlog (`observability/logging_setup.py`).
- PII masking (`observability/masking.py`) is pure logic, applied as a structlog
  processor before anything reaches logs/error trackers.
- Outbound URLs (embedding/chat base URLs) come from config, not user input; if a
  user-provided URL is ever fetched, validate scheme/host first (SSRF guard).
- S3/Qdrant/Postgres credentials are read from env at runtime only.

## Testing

- Layout: `tests/unit/` (pure logic, no I/O), `tests/contracts/` (port contract
  suites parameterized over fakes + real backends), `tests/manual/` (interactive
  experiment verifiers), `tests/fakes.py` (in-memory fakes), `tests/containers.py`
  (pinned image tags + session fixtures).
- Every port has a fake and a contract suite run over fake + real. Vector store
  contract: `tests/fakes.py::InMemoryVectorStore` (pure-Python cosine top-k
  mirroring Qdrant semantics) + real Qdrant via Testcontainers.
- Docker tier: Testcontainers legs skip with a hint when the Docker daemon is
  unreachable (this is expected on dev machines without the `docker` group —
  `sudo usermod -aG docker $USER` + re-login enables them). In CI they run for
  real. No sleep-based waiting; session-scoped containers; clean state per test.
- Image tags pinned once in `tests/containers.py`; `tests/unit/test_compose_tags.py`
  asserts `docker-compose.yml` uses exactly those tags.
- Outbound HTTP in tests is mocked at the boundary (httpx transport guard); S3 is
  mocked in-process with `moto`.
- No testing of library internals.

## CI/CD

- `.github/workflows/ci.yml`: uv sync (frozen, cache on lock) → ruff format →
  ruff check → mypy → pytest with coverage thresholds. `.github/workflows/release.yml`
  on version tags. Conventional commits; branch names `<type>/<short-slug>`.
- Build output is versioned; the Dockerfile runs non-root and uses
  `uv sync --frozen --no-dev` for the runtime layer.

## Working style

- All project text is written in **English**: code comments, docstrings, log
  lines, user-facing strings, and docs (README, CLAUDE.md, `.env.example`
  comments). Test *data* that exercises the chunker on Polish input (the
  `sentence_based` / `fixed_size` fixtures) stays in Polish — it is input, not
  UI text.
- Work in phases: one phase = one session = one commit/PR. Do not exceed a phase's
  scope.
- When a rule here conflicts with the task, stop and ask rather than silently
  breaking the rule.