# Developer commands. `make check` must pass before every commit.
#
# Commands run through uv so they use the locked environment. CI overrides RUN
# to use its slimmer environment (see .github/workflows/ci.yml).
RUN ?= uv run --frozen

.PHONY: check lint test test-integration format eval-smoke

## Lint and unit tests: what CI runs.
check: lint test

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

## Unit tests only: offline, no database, no models.
test:
	$(RUN) pytest -m "not integration"

## Tests against a real Postgres with pgvector. Start it first: docker compose up -d
## They create and drop their own databases; TEST_DATABASE_URL picks the server.
test-integration:
	$(RUN) pytest -m integration

## Rewrite files to fix formatting and auto-fixable lint findings.
format:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

## A live 5-question check of the whole eval: generate, judge, compare. Needs
## Ollama and the database running. Uses a scratch folder (gitignored) and
## --allow-dirty, so it never counts as a benchmark.
SMOKE_DIR := evals/runs/smoke
eval-smoke:
	$(RUN) python -m evals.run_eval --strategy closed_book --limit 5 --allow-dirty \
		--runs-dir $(SMOKE_DIR) --results-dir $(SMOKE_DIR)/results
	$(RUN) python -m evals.run_eval --strategy hybrid --limit 5 --allow-dirty \
		--runs-dir $(SMOKE_DIR) --results-dir $(SMOKE_DIR)/results
	$(RUN) python -m evals.compare --results-dir $(SMOKE_DIR)/results
