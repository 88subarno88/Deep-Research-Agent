# Developer commands. `make check` must pass before every commit.
#
# Commands run through uv so they use the locked environment. CI overrides RUN
# to use its slimmer environment (see .github/workflows/ci.yml).
RUN ?= uv run --frozen

.PHONY: check lint test test-integration retrieval-gate format db corpus corpus-restore corpus-verify \
	eval eval-smoke reproduce label api

# Benchmark knobs: make eval STRATEGY=rerank CORPUS=v1 JUDGE=ollama/qwen2.5:7b
# The default judge is the benchmark's (Claude Haiku through a Claude Code
# sign-in). JUDGE=ollama/qwen2.5:7b judges locally for free, but its scores
# can't be compared with the README's table.
CORPUS ?= v1
STRATEGY ?= hybrid
JUDGE ?= claude-code/claude-haiku-5-5
RUNS ?= 3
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
	$(RUN) pytest -m integration --ignore=tests/integration/test_retrieval_gate.py

## Retrieval regression gate: dense and hybrid search on the mini corpus must
## not score below tests/fixtures/retrieval_mini/expected.json. Needs Postgres.
retrieval-gate:
	$(RUN) pytest -m integration tests/integration/test_retrieval_gate.py

## Rewrite files to fix formatting and auto-fixable lint findings.
format:
	$(RUN) ruff format .
	$(RUN) ruff check --fix .

## Start Postgres + pgvector and wait until it accepts connections.
db:
	docker compose up -d --wait

## The research API on http://localhost:8000 (docs at /docs). Needs the database
## and the configured model; see docs/adr/0005-api-and-jobs.md.
api:
	$(RUN) python -m src.api

## Build corpus $(CORPUS) from scratch: plan and fetch every question (hours),
## then pg_dump it to corpus/. Needs a clean tree, Ollama and the database.
corpus: db
	$(RUN) python -m evals.build_corpus --version $(CORPUS)

## Load corpus/corpus_$(CORPUS).dump (available on request) into its own
## database and check it against the manifest.
corpus-restore: db
	$(RUN) python -m evals.corpus restore --version $(CORPUS) --replace

corpus-verify:
	$(RUN) python -m evals.corpus verify --version $(CORPUS)

## Generate and judge one strategy on the frozen corpus.
eval:
	$(RUN) python -m evals.run_eval --strategy $(STRATEGY) --corpus $(CORPUS) --judge $(JUDGE)

## The whole benchmark from a fresh clone: restore the corpus, then $(RUNS)
## passes over every strategy, in turn, and the comparison (about 7 hours on a
## 6 GB laptop GPU). Results go to their own folder, so they are compared with
## each other, not pooled with the committed ones in evals/results/.
REPRO_RESULTS := evals/runs/reproduce-results
reproduce: corpus-restore
	for pass in $$(seq $(RUNS)); do for s in $(STRATEGIES); do \
		$(RUN) python -m evals.run_eval --strategy $$s --corpus $(CORPUS) --judge $(JUDGE) \
			--results-dir $(REPRO_RESULTS) || exit 1; \
	done; done
	$(RUN) python -m evals.compare --results-dir $(REPRO_RESULTS)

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

# Hand-label the judge-calibration sample (needs the benchmark v1 runs in
# evals/runs/). Labels go to evals/labels/human_v1.jsonl.
label:
	$(RUN) streamlit run evals/label_app.py
