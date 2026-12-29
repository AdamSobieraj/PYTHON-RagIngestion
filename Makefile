# Single quality gate (CLAUDE.md): make check = ruff format + ruff check + mypy
# + pytest with enforced coverage thresholds (pyproject [tool.coverage.report]).
# The Testcontainers tier (Qdrant/Postgres contract legs) runs inside pytest and
# skips gracefully when the Docker daemon is unreachable (local: add yourself to
# the docker group — `sudo usermod -aG docker $USER` + re-login; CI: always runs).
.PHONY: check format lint test coverage

check: ## run the full quality gate
	uv run ruff format --check
	uv run ruff check
	uv run mypy
	uv run pytest -q --cov --cov-report=term

format: ## auto-fix lint + reformat
	uv run ruff check --fix
	uv run ruff format

lint: ## lint only (check, no fixes)
	uv run ruff check
	uv run ruff format --check

test: ## unit + contract tests (no coverage gate)
	uv run pytest -q

coverage: ## coverage report for pure-logic modules (thresholds in pyproject)
	uv run pytest -q --cov --cov-report=term-missing