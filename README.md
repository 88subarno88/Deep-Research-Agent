# Deep Research Agent with Memory & Evals

[![CI](https://github.com/88subarno88/Deep-Research-Agent/actions/workflows/ci.yml/badge.svg?branch=v2-deep-research)](https://github.com/88subarno88/Deep-Research-Agent/actions/workflows/ci.yml)

A multi-agent research engine. You give it a question; it breaks the question
into smaller sub-questions, decides what it already knows versus what it needs to
look up, searches the web in parallel, remembers what it learns, writes a single
answer with citations, and then **scores its own answers** against a labelled
test set so the quality is a real measured number, not a guess.

The point of this project is not just "it works." The point is that it is run as
an experiment: several retrieval strategies are each scored on the same 78
questions ([datasheet](evals/DATASHEET.md)), and the results are compared in a
table so you can see what each upgrade actually bought.

---

## Headline result

> **Being re-measured.** An audit found problems in the pipeline and the eval
> harness that bias the numbers in this section and the benchmark table below.
> They are kept for reference only; see
> [evals/results/legacy/README.md](evals/results/legacy/README.md) for what's
> wrong. New results will replace them.

Adding **hybrid retrieval** (vector search + keyword search, fused together)
raised faithfulness from **0.30 to 0.47** and cut the hallucination rate from
**0.70 to 0.53** compared to a plain vector-search baseline.

Adding a **cross-encoder reranker** on top did **not** improve quality on this
set of conceptual questions, and it made each query about **2.4× slower**. That
is a real, measured finding (explained in the report section below), not a bug.

The whole pipeline runs **fully locally** on a single laptop GPU with a local
model (qwen2.5:7b via Ollama), so the **API cost is effectively zero**.

---

## Benchmark

<!-- results:start -->
_No results from the new eval harness yet. `python -m evals.compare --write-readme`
fills in this section from judged runs._
<!-- results:end -->

### Legacy numbers (kept for reference)

All three configurations were scored on the same 50-question labelled set, using
the same local model (`qwen2.5:7b`) for both the agent and the judge.

| Strategy            | Faithfulness | Answer Relevance | Citation Accuracy | Hallucination Rate | Avg Latency (s) |
|---------------------|:------------:|:----------------:|:-----------------:|:------------------:|:---------------:|
| `dense_only` (v2)   | 0.301        | 0.192            | 0.66              | 0.699              | 113             |
| `hybrid` (v3)       | **0.467**    | **0.360**        | 0.64              | **0.533**          | **97**          |
| `rerank` (v4)       | 0.458        | 0.348            | 0.66              | 0.542              | 230             |

Higher is better for everything **except** Hallucination Rate and Latency, where
lower is better. The raw per-question results are stored in `evals/results/legacy/`
(the `dense_only` row above doesn't match its file; the legacy README explains).

**Best configuration: hybrid retrieval.** It had the highest faithfulness and
relevance, the lowest hallucination, and was actually the fastest of the three.

---

## What each metric means (in plain words)

- **Correctness** (the headline) — How well does the answer match the
  hand-written reference answer? A judge model rates it 1–5, mapped to 0–1.
- **Faithfulness** — The answer is split into sentences by code, and each one is
  checked against only the passages it cites. Faithfulness is the share of
  factual sentences those passages support. A factual sentence that cites
  nothing counts as unsupported.
- **Answers with an unsupported claim** — The share of answers that contain at
  least one unsupported sentence: how often a reader can't trust the whole
  answer.
- **Citation recall** — For questions with hand-labelled required sources: how
  many of them the answer actually cites.
- **Citation precision** — Of the (sentence, cited source) pairs, how many have
  the source supporting the sentence.
- **Invalid markers** — Citations like `[9]` when there are only 6 sources.
- **Errors** — Questions where the agent crashed. They are counted, not scored
  as zero, and the means above cover the questions that succeeded.
- **Latency** — How long one question takes end to end.

The legacy table above used older metrics (answer relevance, citation accuracy,
hallucination rate = 1 − faithfulness); see the legacy README for why they were
replaced.

---

## How the system works (the four "planes")

The system is built in four parts. Think of them as four jobs.

```mermaid
flowchart TB
    Q(["User question"]) --> P

    subgraph ORCH["Orchestration plane"]
        direction TB
        P["Planner<br/>splits question into sub-questions"]
        W["Worker agents<br/>run in parallel"]
        S["Synthesizer<br/>writes the cited report"]
        P --> W
        W --> S
    end

    subgraph MEM["Memory plane (RAG)"]
        direction TB
        M1["chunk and embed"]
        M2[("pgvector store")]
        M3["semantic search"]
        M1 --> M2 --> M3
    end

    subgraph TOOL["Tooling plane"]
        direction TB
        T1["Tavily search"]
        T2["Wikipedia / arXiv"]
        T3["Scraper + Jina fallback"]
    end

    W -->|"check memory first"| M3
    W -->|"fetch what is missing"| T1
    W --> T2
    W --> T3
    T1 -->|"write back"| M1
    T2 --> M1
    T3 --> M1

    S --> R(["Cited report"])

    subgraph EVAL["Evaluation plane (the harness)"]
        E["generate: run the agent, save answers + cited passages<br/>judge: correctness, per-sentence faithfulness, citations<br/>compare: bootstrap CIs, paired tests"]
    end

    R --> E

    classDef plane fill:#eef2ff,stroke:#2563eb,stroke-width:1px;
    class ORCH,MEM,TOOL,EVAL plane
```

**1. Orchestration plane — who does what.**
- The **planner** turns your question into 3–6 smaller sub-questions, and notes
  which sub-questions depend on others.
- **Worker** agents each take one sub-question and run in parallel. Independent
  sub-questions run at the same time; ones that depend on an earlier answer wait
  their turn.
- The **synthesizer** takes everything the workers found and writes one final
  report, with inline citations like `[1]`, `[2]`, and is told to only state
  facts that appear in the retrieved text.

**2. Memory plane — what the system remembers (this is the RAG part).**
- Scraped pages are split into ~500-word **chunks** (with a small overlap so a
  fact split across a boundary is not lost).
- Each chunk is turned into a **vector** (a list of numbers representing its
  meaning) using a local embedding model, and stored in **pgvector** (a vector
  database that lives inside Postgres).
- Before a worker hits the web, it first **checks memory**. If it already has
  good-enough chunks, it skips searching entirely. This is the key efficiency
  win over a naive "always re-search" agent.

**3. Tooling plane — how it reaches the outside world.**
- **Tavily** for web search (and it can return cleaned page content directly).
- **Wikipedia** and **arXiv** as free, reliable sources that never block us —
  great for the technical/conceptual questions in this project.
- A **scraper** (httpx + BeautifulSoup) for normal pages, with a **Jina Reader**
  fallback that rescues pages which block direct scraping.

**4. Evaluation plane — proving it works.** Three separate stages
([ADR 0001](docs/adr/0001-two-stage-eval.md)):
- **Generate** runs the agent over the test set and saves every answer with the
  exact passages behind each citation number, plus a manifest of the git
  commit, settings, models and dataset hash (`evals/runs/<run_id>/`).
- **Judge** scores a saved run with any judge model, without re-running the
  agent (`evals/results/<run_id>__<judge>.json`).
- **Compare** puts strategies side by side with bootstrap confidence intervals
  and paired significance tests.

Benchmarks run on a **frozen corpus** ([ADR 0002](docs/adr/0002-frozen-corpus-and-plans.md)):
every page the questions need is fetched once into a snapshot database, with
each question's plan saved. Every strategy then reads that snapshot with those
plans and never touches the web, so two strategies differ only in how they rank
the same chunks.

---

## How one question flows through the system

1. **Plan.** The planner splits the question into sub-questions.
2. **Check memory first.** Each sub-question is embedded and searched against the
   vector store. If strong matches already exist, reuse them — no web call.
3. **Fetch what's missing.** Otherwise: search (Tavily) → gather content from
   Tavily/Wikipedia/arXiv (scrape only when needed) → chunk → embed → write back
   into memory so next time is cheaper.
4. **Grade and correct.** A lightweight LLM call grades whether the retrieved
   context actually answers the sub-question. If it's weak, the worker rewrites
   the query and retries (a bounded number of times so it can't loop forever).
   This is the "corrective RAG" idea.
5. **Synthesize.** The synthesizer writes the final cited report using only the
   retrieved context.
6. **Evaluate.** When run through the harness, the answer is saved, then judged.

---

## File structure

```
deep-research-agent/
├── README.md                  # this file
├── pyproject.toml             # dependencies, ruff and pytest config
├── uv.lock                    # exact pinned versions (uv sync)
├── requirements.txt           # the same pins exported for pip
├── .env.example               # which keys to set (copy to .env)
├── docker-compose.yml         # one command to start Postgres + pgvector
│
├── src/
│   ├── config.py              # all settings in one place (models, keys, knobs)
│   ├── orchestrator.py        # the "brain": plan → run workers → synthesize
│   ├── observability.py       # cost tracking, timing, per-query budget
│   │
│   ├── models/
│   │   ├── llm.py             # talks to Gemini or Ollama (one interface)
│   │   └── embeddings.py      # local sentence-transformers embedder
│   │
│   ├── agents/
│   │   ├── planner.py         # question → sub-questions + dependency graph
│   │   ├── worker.py          # one sub-question → researched context
│   │   ├── synthesizer.py     # all context → one cited report
│   │   └── prompts/           # the system prompts, as plain .txt files
│   │       ├── planner.txt
│   │       ├── worker_grader.txt
│   │       ├── synthesizer.txt
│   │       ├── synthesizer_reminder.txt  # citation rules repeated after the passages
│   │       └── query_rewrite.txt
│   │
│   ├── memory/
│   │   ├── chunker.py         # splits text into overlapping chunks
│   │   ├── store.py           # pgvector: save chunks, vector + keyword search
│   │   ├── retrieval.py       # the 3 strategies: dense / hybrid / rerank
│   │   ├── migrate.py         # applies the numbered SQL migrations at startup
│   │   └── migrations/        # 001_init.sql, ...: tables (sources, documents, chunks)
│   │
│   ├── tools/
│   │   ├── search.py          # Tavily + Wikipedia + arXiv
│   │   └── scrape.py          # web scraper with Jina Reader fallback
│
├── evals/
│   ├── dataset.jsonl          # 78 labelled questions, 4 types (DATASHEET.md)
│   ├── generate.py            # stage 1: run the agent, save outputs + manifest
│   ├── judge.py               # stage 2: score a saved run with a judge model
│   ├── claims.py              # answer -> sentences, citation markers (code, not LLM)
│   ├── citations.py           # citation recall / precision / invalid markers
│   ├── compare.py             # stage 3: bootstrap CIs, paired tests, README table
│   ├── run_eval.py            # generate + judge in one command
│   ├── build_corpus.py        # fetch every question's pages once, then pg_dump
│   ├── corpus.py              # restore and verify a frozen corpus
│   ├── runs/                  # raw run outputs (gitignored)
│   └── results/               # judged results; legacy/ holds the pre-S5 files
│
├── corpus/                    # frozen corpus manifests + saved plans (dumps on Releases)
│
├── app/
│   └── streamlit_app.py       # simple UI to watch the agent + see eval results
│
├── tests/
│   ├── fakes.py               # offline stand-ins: LLM, embedder, memory store
│   ├── test_chunker*.py       # chunk size bound (also with the real tokenizer)
│   ├── test_worker_store.py   # whole pages stored, duplicates skipped
│   ├── test_retrieval.py      # Reciprocal Rank Fusion, hybrid strategy
│   ├── test_claims.py         # sentence splitting, citation markers
│   ├── test_judge.py          # judge metrics with a scripted judge
│   ├── test_compare.py        # bootstrap, Wilcoxon, Holm on known data
│   ├── test_corpus.py         # corpus build, manifest checks, frozen runs
│   └── integration/           # migrations, store, frozen mode, dump/restore on pgvector
│
├── docs/adr/                  # architecture decision records
├── Makefile                   # check, tests, db, corpus, eval, reproduce
└── .github/workflows/ci.yml   # lint, unit and integration tests on every push and PR
```

### What the most important files do

- **`src/config.py`** — every setting lives here so experiments are repeatable:
  which model to use, chunk size, how many chunks to retrieve, the per-query
  budget, etc.
- **`src/orchestrator.py`** — ties everything together. Runs the planner, then
  the workers (in dependency order), then the synthesizer.
- **`src/memory/retrieval.py`** — the heart of the benchmark. It implements the
  three strategies you can switch between:
  - `dense_only`: vector search only.
  - `hybrid`: vector search + keyword search, fused with Reciprocal Rank Fusion.
  - `rerank`: hybrid, then a cross-encoder re-scores the shortlist.
- **`src/models/llm.py`** — one wrapper that can talk to either Gemini (cloud) or
  Ollama (local), so the rest of the code doesn't care which model is used.
- **`evals/generate.py`, `evals/judge.py`, `evals/compare.py`** — the measuring
  stick: run the agent once, judge the saved outputs, compare strategies with
  confidence intervals.

---

## Tech stack

| Layer            | Choice                                              |
|------------------|-----------------------------------------------------|
| Language         | Python 3.11+, `asyncio`                             |
| LLM (agent+judge)| `qwen2.5:7b` via **Ollama** (local, free)           |
| LLM (alternative)| Gemini 2.5 Flash (cloud) — supported via `--provider gemini` |
| LLM (2nd judge)  | Claude Haiku 5.5 / Sonnet 5.5 via the `anthropic` SDK (optional) |
| Embeddings       | `BAAI/bge-small-en-v1.5` (sentence-transformers, local, 384-dim, 512-token window) |
| Reranker         | `bge-reranker-base` cross-encoder (local)           |
| Vector store     | **pgvector** on Postgres                            |
| Web tools        | Tavily, Wikipedia API, arXiv API, httpx + BeautifulSoup, Jina Reader |
| Evaluation       | custom LLM-as-judge + deterministic citation check  |
| UI               | Streamlit                                           |

---

## How to run it

**1. Install dependencies** with [uv](https://docs.astral.sh/uv/), which creates
`.venv/` and installs the exact versions in `uv.lock`:
```bash
uv sync --all-extras          # core + Streamlit UI + optional tracing
source .venv/bin/activate
```
Without uv, `pip install -r requirements.txt` installs the same pinned versions.

**2. Set up your keys.** Copy the example file and fill it in:
```bash
cp .env.example .env
```
`.env` needs:
```
TAVILY_API_KEY=your_tavily_key
DATABASE_URL=postgresql://research:research@localhost:5433/research
# Optional, only if you use --provider gemini:
GEMINI_API_KEY=your_gemini_key
```

**3. Start the database** (Postgres + pgvector, one command):
```bash
docker compose up -d
```

**4. Install a local model** (only needed for the local/free path):
```bash
ollama pull qwen2.5:7b
```

**5. Try a single question** (the strategy is optional; `hybrid` is the default):
```bash
python -m src.orchestrator "What is Reciprocal Rank Fusion?"
python -m src.orchestrator "What is Reciprocal Rank Fusion?" closed_book
```

**6. Run the full benchmark** on the frozen corpus. Download `corpus_v1.dump`
from the GitHub Release into `corpus/`, then:
```bash
make reproduce        # restore the corpus, run all four strategies, compare
```
or step by step. Each strategy is generated (agent runs, slow) and then judged
(fast). A run needs a clean git tree, so its manifest's commit hash describes
the code that ran.
```bash
make corpus-restore                    # load and check corpus v1
make eval STRATEGY=closed_book         # no retrieval: the baseline
make eval STRATEGY=dense_only
make eval STRATEGY=hybrid
make eval STRATEGY=rerank
python -m evals.compare --write-readme # tables with CIs into this README
```
`make corpus CORPUS=v2` builds a new corpus from scratch (hours: it plans and
fetches every question). Without `--corpus`, `python -m evals.run_eval` runs the
agent live, fetching into the default memory; such runs aren't benchmarks.
To score a saved run with another judge (no agent calls):
```bash
python -m evals.judge --run <run_id> --judge anthropic/claude-haiku-5-5
```
A Claude judge needs `ANTHROPIC_API_KEY` in `.env` (or `ant auth login`). With
`--judge claude-code/claude-haiku-5-5` it runs through your Claude Code sign-in
instead (headless `claude -p`, with no tools, settings or project files).
`make eval-smoke` checks the whole loop on 5 questions.

**7. Optional — open the UI:**
```bash
streamlit run app/streamlit_app.py
```

### Development

```bash
make check             # ruff lint + format check + unit tests (what CI runs)
make test-integration  # tests against real Postgres + pgvector (docker compose up -d first)
make format            # fix formatting and auto-fixable lint findings
make eval-smoke        # generate, judge and compare 5 questions on corpus v1
                       # (make eval-smoke CORPUS= runs them live instead)
```

Unit tests run offline in about a second: the LLM, embedder and database are
replaced by fakes in `tests/fakes.py`, and network access is blocked.
Integration tests run the migrations and the memory store against a real
pgvector database. They create and drop their own throwaway databases, so your
data is never touched. CI runs both on every push and pull request.

The schema changes only through numbered migrations in `src/memory/migrations/`,
applied automatically at startup. Design decisions are recorded in `docs/adr/`.

---

# Technical Report

*What I tried, what moved the number, and what surprisingly didn't.*

## The setup

I evaluated the system on a hand-labelled set of **50 research questions** about
RAG, retrieval, and agent topics. Each question has a short ground-truth answer
and a list of sources that *should* be cited. Four metrics were computed per
question: faithfulness and answer relevance (scored by an LLM judge),
citation accuracy (a deterministic domain-match check), and hallucination rate
(1 − faithfulness).

Everything ran **locally** on a laptop with an RTX 4050 (6 GB VRAM): the agent
and the judge both used `qwen2.5:7b` through Ollama, embeddings used a local
sentence-transformers model, and the vector store was pgvector in Postgres.
**No paid API calls were used in the final benchmark.**

## What I compared

Three retrieval strategies, each scored on the same 50 questions:

1. **`dense_only`** — plain vector (semantic) search. This is the baseline that
   most simple RAG demos stop at.
2. **`hybrid`** — vector search **plus** keyword search, with the two ranked
   lists fused using Reciprocal Rank Fusion (RRF). The idea: vector search
   catches *meaning/paraphrase*, keyword search catches *exact terms and names*
   that vector search can miss.
3. **`rerank`** — start from hybrid, over-fetch 20 candidates, then use a
   cross-encoder reranker to re-score and keep the best 5. A cross-encoder reads
   the question and a chunk *together*, so it judges relevance more accurately
   than the first-pass search — but it's slower.

## What moved the number

**Hybrid retrieval was the big win.** Going from `dense_only` to `hybrid`:

- Faithfulness rose **0.30 → 0.47** (a 55% relative jump).
- Answer relevance rose **0.19 → 0.36** (nearly doubled).
- Hallucination dropped **0.70 → 0.53**.
- And it was actually slightly *faster* (113s → 97s).

The reason this makes sense: many of the questions contain exact technical terms
(BM25, HNSW, RRF, pgvector). Pure vector search sometimes retrieves chunks that
are *about the general topic* but miss the chunk that names the exact term. The
keyword arm catches those exact-term matches, and RRF lets the two methods vote
on the final ranking. Better chunks in → a more grounded answer out.

## What surprisingly didn't

**The cross-encoder reranker did not help here — and it cost a lot of time.**
Going from `hybrid` to `rerank`:

- Faithfulness slightly *dropped* (0.467 → 0.458).
- Relevance slightly *dropped* (0.360 → 0.348).
- Latency went **up 2.4×** (97s → 230s).

This was the most interesting result, because reranking is usually described as
"the single highest-ROI retrieval upgrade." On this workload it wasn't, and I
think the reasons are:

1. **The questions are mostly conceptual/definitional.** Hybrid already surfaces
   the right chunk; there isn't a long, noisy candidate list for the reranker to
   rescue.
2. **The corpus is small and fairly clean.** Reranking shines when you over-fetch
   from a large, messy pool. With a small memory store, the top hybrid results
   are already good, so re-ordering them barely changes the final 5.
3. **The reranker model is small** (`bge-reranker-base`), so its precision gain
   was not enough to beat the ordering RRF already produced.

The honest takeaway: **reranking is not free, and it is not always worth it.** On
a large, noisy corpus it would likely pay off; on this small conceptual set it
added latency for no quality gain.

## Cost and quality tradeoff

The whole system was designed to be swappable between a cloud model (Gemini) and
a local model (Ollama). During development the cloud free tiers ran out (rate
limits), so the final benchmark used a fully local model. The result is a
pipeline with **zero API cost**, at the price of **higher latency** (around 1–2
minutes per question on a 6 GB laptop GPU) and a **weaker judge and writer** than
a frontier cloud model would provide.

## Limitations (being honest)

- The **judge is a local 7B model**, which is noisier and more lenient than a
  frontier model. The absolute scores should be read as rough; the *relative*
  comparison across strategies is the trustworthy part, since every strategy was
  scored by the same judge.
- The 7B model is also a **weaker writer**, which is part of why relevance scores
  are modest.
- **Citation accuracy is roughly flat (~0.65)** across strategies, because the
  retrieval *method* doesn't change much about *which sources* end up cited.
- The **memory store was shared across the three runs**, so each strategy
  retrieved from the same accumulated corpus (a fair comparison of retrieval
  method, but not a from-scratch corpus per run).
- Some web sources block scraping; the system degrades gracefully by falling back
  to Wikipedia, arXiv, and a Jina Reader proxy, but a few pages are still missed.

## Engineering notes

A few things that were real work beyond the core RAG logic:

- **Provider-agnostic LLM client** with key rotation and exponential backoff on
  rate-limit (429) errors, so a long run survives a flaky free tier.
- **Graceful degradation** everywhere: a blocked scrape, an exhausted search
  quota, or a failed source never crashes a whole question — the system falls
  back to other sources and keeps going.
- **Local-inference tuning**: fitting a 7B model on 6 GB of VRAM required tuning
  the context window and using flash attention; too large a context pushed the
  model onto the CPU and made it ~10× slower.
- **Cost/latency tracking** on every run, with a per-query token budget that
  stops a runaway query cleanly instead of crashing.

## Conclusion

The measured conclusion is simple and defensible: **hybrid retrieval was a clear
win over plain vector search (faithfulness 0.30 → 0.47), while a cross-encoder
reranker was not worth its cost on this conceptual-question set.** Being able to
show both a positive result and a well-explained negative one — with the numbers
to back them — is the real output of this project.