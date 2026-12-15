# Changelog

Each version is a git tag. Results are in the [README](README.md), and why
each choice was made is in the [ADRs](docs/adr/README.md).

## Unreleased

### Added
- **A research loop** (`MAX_ITERATIONS`, off by default): a gap finder lists
  what the report still doesn't answer, and the agent researches that and
  writes again, up to `MAX_TOTAL_SUBQUESTIONS`
  ([ADR 0008](docs/adr/0008-research-loop.md)). Progress streams as
  `gaps_found` events in the API, UI and MCP server. On corpus v1 a second and
  third round took two to three times as long and didn't improve the answers.
- `evals/iterations.py` splits one looping run into a run per round, so the
  rounds are judged and compared on the same questions and research.
- **A choice of effort per question** (`RESEARCH_EFFORT`: `full`, `single` or
  `auto`, default `full`): `auto` asks a short classifier whether one search is
  enough ([ADR 0009](docs/adr/0009-research-effort.md)). On corpus v1 it is as
  correct as the full research and 20% faster, but cites original sources less
  often, so it stays an option. `evals/effort.py` scores it against always
  doing either and against chance.
- **Research over the user's own documents** (PDF, Markdown, text):
  `PUT /documents/{name}`, a "My documents" section in the UI, and a `scope`
  of `web`, `docs` or `both` on questions, memory search and the MCP tools,
  with a new `list_documents` tool ([ADR 0010](docs/adr/0010-own-documents.md)).
  Documents live in their own namespace with their own vector index, and no
  web query is ever written from their text. PDF passages cite their page.
  `API_DOCUMENTS=false` turns them off; the Docker image does.
- **The plan as a live diagram** in the UI: sub-questions in the waves they
  run in, arrows for dependencies, and each box going from waiting to
  searching to done with its passages and time.

### Changed
- **The claim check is on by default** (`VERIFY_CLAIMS`); the Docker image,
  which has no GPU, turns it off. The default strategy is now a setting
  (`DEFAULT_STRATEGY`, `hybrid`): `rerank` ranks best, but doesn't fit beside
  the 7B and the NLI model on a 6 GB GPU.
- **The memory shortcut is checked**: memory answers a sub-question only from
  pages fetched before the current question started and within
  `MEMORY_MAX_AGE_DAYS` (7), and only if the grader finds them sufficient.
- The grader reads whole passages, not their first 600 characters.
- A corrective retry's passages are added to the first attempt's; the writer
  is told which sub-questions the search may have missed. The mark first
  said "the search found too little on this", which made the 7B deny facts
  it had been given (42 of 54 right answers against 51).
- Passages from the user's documents are graded with their own prompt, page
  titles and the reason before the verdict: the web grader accepted 1 of 54
  sets of document passages that held the answer, this one 45.
- The writer sees the sub-questions; every agent is told today's date
  (`TODAY`; a frozen-corpus benchmark uses the corpus's build date). The
  planner asks for only as many sub-questions as needed, up to
  `MAX_SUBQUESTIONS`.
- arXiv papers are stored with their full text where arXiv has an HTML
  version, instead of the abstract alone.

### Fixed
- The planner prompt never showed `MAX_SUBQUESTIONS`; it always asked for 3–6.
- The API warmed up the default strategy even when `API_STRATEGIES` didn't
  offer it.

### Documented
- Why hybrid doesn't beat dense: its keyword side requires every word to
  match, so 84 of 254 sub-questions get no keyword results.

## 1.1.0 (2026-12-14): the writer, the claim check, injection

### Added
- **Writer comparison** on corpus v1: local `qwen2.5:3b` and `qwen2.5:7b`,
  Claude Haiku and Claude Sonnet as the model that writes the report, with a
  cost-against-correctness chart (`evals/routing.py`). Haiku is the best
  value: correctness 0.68 → 0.85 for $0.0025 an answer.
- **Claim check after writing** (`VERIFY_CLAIMS`, off by default): an NLI
  model checks each sentence against the passages, adds the citation a
  sentence was missing, and marks the rest "not confirmed" in the API, UI and
  MCP results. The local 7B's faithfulness rises from 0.74 to 0.87.
  `evals/verify_replay.py` re-runs it on a saved run's answers.
- **Prompt-injection suite**: 18 attacks and 2 planted claims in 3 host pages,
  scored by a canary in the report, with no judge (`evals/injection_eval.py`).
- **Injection defences**, all on by default (`INJECTION_DEFENCES`): passages
  fenced in tags, a prompt rule, orders stripped, and links that aren't
  sources removed ([ADR 0007](docs/adr/0007-injection-defences.md)). The 7B's
  attack success falls from 15% to 0% with no measurable quality cost. A CI
  gate runs the suite with a writer that obeys everything.
- Judged results keep each answer's tokens and cost.
- The [technical report](docs/report.md), this changelog, and an
  [ADR index](docs/adr/README.md).

### Changed
- The writer's prompt now fences each passage and says passages are data.
  The other results in the README were measured before this change.

### Fixed
- Claude Code calls counted the tokens of a helper call Claude Code makes on
  its own, about doubling the cost recorded for them.
- The UI crashed when another server answered at the API's address.
- The claim check imported torch to clear the GPU cache even when running on
  the CPU.

## 1.0.0 (2026-12-10): an agent other agents can use

### Added
- **MCP server** with `research`, `search_memory` and `get_sources`, for
  Claude Code, Claude Desktop and Cursor, as a client of the research API
  ([ADR 0006](docs/adr/0006-mcp-server.md)); `GET /memory/search`.
- A demo GIF recorded from a real run, and a guide to running the system
  yourself ([docs/deploy.md](docs/deploy.md)) in place of a hosted demo.

### Fixed
- The UI's progress box closed while research was still running.

## 0.4.0 (2026-12-10): runs as a service

### Added
- **Research API** (FastAPI): jobs stored in Postgres, polling and progress
  streamed as server-sent events that resume after a dropped connection,
  input limits and per-IP rate limits
  ([ADR 0005](docs/adr/0005-api-and-jobs.md)).
- The Streamlit UI as a client of the API, with live progress.
- A multi-stage Docker image, compose for the database, API and UI, the
  image built in CI and pushed to GHCR on version tags.
- Latency through the API: the plan after 4.8 s, the report after 43.6 s
  (medians).

## 0.3.0 (2026-12-10): a trustworthy eval

### Added
- **Provider adapters** for Ollama, Gemini, Anthropic, Claude Code and any
  OpenAI-compatible server, a model per role, and JSON constrained to a
  schema ([ADR 0004](docs/adr/0004-provider-adapters.md)).
- **Judge calibration** against Claude Opus, and a blind labelling tool for
  human labels. Haiku agrees with Opus at sentence κ 0.91.
- **Retrieval scored on its own**: pooled relevance labels, recall@5, MRR
  and nDCG@5; the memory threshold chosen from the labels; a retrieval
  regression gate in CI.
- **Per-stage tracing** with OpenTelemetry spans and a time and cost page.
- **Dependency passing** (off by default: its apparent gain was run-to-run
  noise).

### Changed
- The reranker runs on the GPU in half precision, sources are searched in
  parallel, and the GPU is shared one model call at a time: live answers
  take 41 s instead of 71 s (median).

### Fixed
- Gemini's thinking tokens are counted as output.
- A Claude usage limit stops the judge instead of hanging it.

## 0.2.0 (2026-12-08): benchmark v1

### Added
- **Eval harness**: generate, judge and compare as separate stages, with a
  manifest per run, faithfulness judged sentence by sentence against the
  cited passages only, citation metrics, bootstrap intervals and paired
  tests ([ADR 0001](docs/adr/0001-two-stage-eval.md)).
- **Dataset v2**: 78 questions with ids and types, and a
  [datasheet](evals/DATASHEET.md).
- **Frozen corpus v1** with saved plans
  ([ADR 0002](docs/adr/0002-frozen-corpus-and-plans.md)), and
  `make reproduce`.
- **Benchmark v1**: four strategies, including a closed-book baseline, three
  runs each, judged by Claude Haiku.

### Fixed
- Ollama's default context cut off the writer's prompt; the context is now
  set and the passages capped to fit.
- A reranker that failed to load fell back silently to hybrid's order; it
  now loads once or the run fails.
- Whole pages are chunked (not the first 5,000 characters), chunks are sized
  with the embedder's tokenizer, and `bge-small-en-v1.5` embeds whole chunks
  ([ADR 0003](docs/adr/0003-embedding-model.md)).
- One worker's failure no longer fails the question; a lost LLM or database
  server stops the run, which `--resume` continues.

## 0.1.0 (2026-12-04): a clean foundation

### Added
- `pyproject.toml` with locked dependencies, CI running lint and unit tests
  on every push, with actions pinned to exact commits.

### Fixed
- Chunks stay within the chunk size and honour an overlap of 0.
- Grouped and ranged citation markers (`[1, 2]`, `[1-3]`) are counted.
- Logging instead of print.
