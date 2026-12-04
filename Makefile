# Developer commands. `make check` must pass before every commit.
#
# Commands run through uv so they use the locked environment. CI overrides RUN
# to use its slimmer environment (see .github/workflows/ci.yml).
RUN ?= uv run --frozen

.PHONY: check lint test test-integration format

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
