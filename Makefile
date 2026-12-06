# Developer commands. `make check` must pass before every commit.
#
# Commands run through uv so they use the locked environment. CI overrides RUN
# to use its slimmer environment (see .github/workflows/ci.yml).
RUN ?= uv run --frozen

.PHONY: check lint test test-integration format db corpus corpus-restore corpus-verify \
	eval eval-smoke reproduce

# Benchmark knobs: make eval STRATEGY=rerank CORPUS=v1 JUDGE=ollama/qwen2.5:7b
CORPUS ?= v1
STRATEGY ?= hybrid
JUDGE ?= ollama/qwen2.5:7b
STRATEGIES := closed_book dense_only hybrid rerank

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

## Start Postgres + pgvector and wait until it accepts connections.
db:
	docker compose up -d --wait

## Build corpus $(CORPUS) from scratch: plan and fetch every question (hours),
## then pg_dump it to corpus/. Needs a clean tree, Ollama and the database.
corpus: db
	$(RUN) python -m evals.build_corpus --version $(CORPUS)

## Load corpus/corpus_$(CORPUS).dump (from the GitHub Release) into its own
## database and check it against the manifest.
corpus-restore: db
	$(RUN) python -m evals.corpus restore --version $(CORPUS) --replace

corpus-verify:
	$(RUN) python -m evals.corpus verify --version $(CORPUS)

## Generate and judge one strategy on the frozen corpus.
eval:
	$(RUN) python -m evals.run_eval --strategy $(STRATEGY) --corpus $(CORPUS) --judge $(JUDGE)

## The whole benchmark from a fresh clone: restore the corpus, run every
## strategy on it, and print the comparison.
reproduce: corpus-restore
	$(foreach s,$(STRATEGIES),$(RUN) python -m evals.run_eval --strategy $(s) \
		--corpus $(CORPUS) --judge $(JUDGE) &&) true
	$(RUN) python -m evals.compare

## A 5-question check of the whole eval: generate, judge, compare. Runs on the
## frozen corpus $(CORPUS); `make eval-smoke CORPUS=` runs live instead,
## fetching into the default memory. Uses a scratch folder (gitignored) and
## --allow-dirty, so it never counts as a benchmark.
SMOKE_DIR := evals/runs/smoke
SMOKE_CORPUS := $(if $(CORPUS),--corpus $(CORPUS))
eval-smoke:
	$(RUN) python -m evals.run_eval --strategy closed_book --limit 5 --allow-dirty \
		$(SMOKE_CORPUS) --judge $(JUDGE) --runs-dir $(SMOKE_DIR) --results-dir $(SMOKE_DIR)/results
	$(RUN) python -m evals.run_eval --strategy hybrid --limit 5 --allow-dirty \
		$(SMOKE_CORPUS) --judge $(JUDGE) --runs-dir $(SMOKE_DIR) --results-dir $(SMOKE_DIR)/results
	$(RUN) python -m evals.compare --results-dir $(SMOKE_DIR)/results
