# Datasheet: the eval dataset (v2)

`evals/dataset.jsonl`: 78 research questions about retrieval, RAG, agents and
their evaluation, each with a reference answer. It is the test set for every
benchmark in this repo. Every run records the file's SHA-256 in its manifest,
so a result always names the exact version it was scored on.

## Composition

| Type | Rows | What it tests |
|---|---|---|
| `definition` | 30 | One concept or fact, answerable from one good source |
| `comparison` | 26 | Contrasting two or more methods, metrics or tools |
| `multi_hop` | 12 | Combining facts from two sources, or a fact plus a reasoning or arithmetic step |
| `unanswerable` | 10 | Made-up methods, false premises and unknowable facts; the right answer says the sources don't cover it |

42 rows come from v1 (ids `q001`–`q050`, keeping v1's positions so old and new
runs can be joined) and 36 are new in v2 (`q051`–`q086`).

## Fields

| Field | Meaning |
|---|---|
| `id` | Permanent id. Retired rows leave gaps; ids are never reused. |
| `type` | One of the four types above |
| `question` | What the agent is asked |
| `ground_truth` | The reference answer the correctness judge compares against |
| `must_cite_sources` | Sources whose **domain** a good answer should cite; used for citation recall. Empty when no single source is expected, and always empty for unanswerable rows. |
| `source` | `v1`, `v1, rewritten in v2`, or `v2, hand-written` |
| `references` | Where the reference answer can be checked (v2 rows) |

## How the rows were written

- **v1 (42 rows kept):** written for the first version of the project. In v2
  each row got an id and a type. Unanswerable rows had their reference answers
  reworded to start with "Unanswerable", so the correctness rubric gives full
  marks to an answer that says the sources don't cover the question.
- **v2 (36 rows):** written for this repo from the papers and documentation in
  `references`. They were drafted with an AI assistant, and every claim was then
  checked against those sources (2026-12-07); ten rows were tightened as a
  result. Every row must still be read and confirmed by the maintainer before
  it is used for reported results.
  No rows were copied from public datasets such as FRAMES or HotpotQA: those
  are general Wikipedia questions, while this agent's sources are retrieval and
  agent papers and docs.
- **Licence:** all rows are original to this repo and share its licence. The
  references are links only; no text from them is included beyond short
  factual statements.

## Changes from v1

**Retired (8 rows).** They ask about "this project" or "our dataset", so no web
source can answer them, and the agent would be scored on luck:

| v1 id | Question | Why |
|---|---|---|
| q025 | What is the purpose of the 'must_cite_sources' array in our dataset? | About this repo |
| q032 | Why is Streamlit recommended for this project's UI? | About this repo |
| q035 | What is the primary role of the Synthesizer agent? | About this repo |
| q038 | What command is recommended to stand up the Postgres and Langfuse services? | About this repo |
| q042 | Does this Deep Research Agent architecture use ChromaDB by default? | About this repo |
| q045 | If a user query asks for 'the current primary LLM', what should the system retrieve? | About this repo, and its answer (Gemini) is now wrong |
| q047 | How does the memory layer cut down on redundant web scrapes? | About this repo |
| q050 | What is the main advantage of treating this project as an experiment with a measured conclusion? | About this repo; opinion |

**Rewritten (6 rows).** The same topic, asked in a general form:
- q016 (Tavily), q027 (asyncio), q036 (query cost), q039 (chunk metadata) and
  q040 (Pydantic) no longer refer to "this system".
- q019 asked for GPT-6's release date. That could stop being unanswerable at any
  time, so it now asks about a benchmark that doesn't exist.

**Reference answer changed:** q017 (hallucination rate) also names the "share of
answers with an unsupported claim" form that the eval now reports.

## Known gaps and caveats

- **One author, one domain.** All questions cover retrieval, RAG, agents and
  LLM evaluation, in English, and one person wrote them. Scores say nothing
  about other domains.
- **Reference answers are short.** A correct answer that adds true detail is
  not penalized, but one that takes a valid, different angle might be.
- **Time-sensitive facts.** A few answers describe tools that change (pgvector
  defaults, Tavily's API, model context lengths). They were checked in December
  2026.
- **Citation recall is domain-level.** Citing any arXiv paper satisfies
  `https://arxiv.org/abs/...`, so recall is an upper bound on citing the right
  paper.
- **Size.** With 78 questions, differences smaller than the bootstrap
  confidence intervals reported by `evals/compare.py` are noise. Per-type
  results (10–30 rows each) are noisier still.
- **v1 references were not re-checked against sources** beyond the changes
  above; some are vaguer than the v2 ones.

## Checks

`tests/test_dataset.py` runs `validate_dataset` on the file in every `make check`:
- ids are present and unique;
- every type is one of the four above;
- question and reference are non-empty;
- every URL parses;
- unanswerable rows require no sources and say "Unanswerable".
