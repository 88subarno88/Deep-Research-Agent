# Deep Research Agent with Memory & Evals

[![CI](https://github.com/88subarno88/Deep-Research-Agent/actions/workflows/ci.yml/badge.svg?branch=v2-deep-research)](https://github.com/88subarno88/Deep-Research-Agent/actions/workflows/ci.yml)

**A research agent that answers questions with cited reports, built and
measured like an experiment.**

It splits a question into sub-questions, checks its own memory before
searching the web, researches the sub-questions in parallel, and writes one
report with a citation on each claim, on a single 6 GB laptop GPU. It runs as
an API with live progress, a web UI, and an MCP tool for Claude Code.

Every change was scored on the same 78 hand-labelled questions
([datasheet](evals/DATASHEET.md)), on a frozen corpus, by a judge model
checked against a stronger one, with confidence intervals. So each result
below says what a change actually bought, including the ones that bought
nothing.

![A question in the UI: the plan, two sub-questions searched in parallel, then a cited report with its sources, time and token count](docs/demo.gif)

A real run on a laptop with the local `qwen2.5:7b`: the 62 seconds it took
are sped up, the rest plays in real time. There is no public demo
([why](docs/deploy.md#why-there-is-no-public-url)); `docker compose up` runs
the whole thing ([how to run it](#how-to-run-it)).

---

## Headline result

Benchmark v1: four retrieval strategies, the same 78 questions, 3 runs each, on
a frozen corpus of 22,590 chunks. The agent is `qwen2.5:7b` on a laptop GPU;
Claude Haiku judges the answers. On 50 of them it agrees closely with Claude
Opus ([how far to trust the judge](#how-far-to-trust-the-judge)); no human
labels yet.

- **Retrieving at all is what matters.** Retrieval raises correctness from
  **0.45** (closed book) to **0.67** (+0.22, 95% CI [+0.13, +0.31]), and
  **71–72%** of the answers' factual sentences are supported by the passages
  they cite.
- **Reranking finds better chunks, but the answers don't show it.** Scored on
  retrieval alone ([details](#retrieval-alone)), `rerank` puts a chunk that
  answers the sub-question in the top 5 clearly more often: recall@5 **0.75**
  against 0.65 for `dense_only` (+0.10, 95% CI [+0.05, +0.15]) and 0.61 for
  `hybrid`. Yet the three are within 0.02 of each other on answer correctness
  and faithfulness, and every difference's confidence interval includes zero.
  The 7B writer, not retrieval, is the bottleneck. Hybrid search, the previous
  version of this README's headline win, doesn't beat plain vector search on
  either.
- **A better writer is what moves correctness.** With retrieval held fixed,
  Claude Haiku as the writer raises correctness from 0.68 (the local 7B) to
  **0.85** (+0.16, 95% CI [+0.12, +0.21]) for **$0.0025 an answer**. Sonnet
  scores the same at 14 times the cost, only more faithfully
  ([details](#who-should-write-the-answer)).
- **Checking each claim after writing makes the free writer as faithful as
  Claude Haiku.** An NLI model checks every sentence of the report against the
  passages and adds the citation a sentence was missing. The local 7B's
  faithfulness rises from 0.74 to **0.87** (+0.13, 95% CI [+0.11, +0.16]) for
  about a second per answer, with correctness unchanged
  ([details](#checking-each-claim-after-writing)).
- **Text from the web is read as data, not orders.** Planted in the pages the
  writer reads, 18 injection attacks got the local 7B to obey 15% of the time
  [8%, 27%]. With four layered defences, none of 54 trials got through
  [0%, 7%], p = 0.008, with no measurable change in answer quality
  ([details](#injection-attacks)).
- **Reranking may buy citation recall.** `rerank` cites a required source about
  twice as often as `hybrid` (0.14 against 0.07, difference CI [−0.00, +0.15],
  not significant after correction). In the benchmark it added 23 s per answer
  with the cross-encoder on the CPU; on the GPU it now adds under a second.
- **Retrieval hurts on unanswerable questions:** they score 0.92 without
  retrieval and 0.74–0.78 with it.
- **Live answers take 41 s instead of 71 s** (median of 10 questions, p90
  63 s instead of 140 s), found and fixed with per-stage tracing
  ([details](docs/report.md#cost-and-latency)).
- **It runs as a service.** A FastAPI job API streams each question's progress
  as server-sent events: the plan after **4.8 s** (median), the report after
  **44 s** (p95 90 s) ([details](docs/report.md#cost-and-latency)).
- **Claude Code can use it as a tool.** An MCP server exposes `research`,
  `search_memory`, `get_sources` and `list_documents`; a research call streams its progress to
  the host and returns the cited report ([setup](docs/mcp.md)).
- **Passing findings between sub-questions isn't a proven win, so it's off by
  default.** Rewriting a dependent sub-question's query from what earlier ones
  found raised correctness 0.68 → 0.76 (p = 0.04), but questions it can't
  change rose by more, so that is run-to-run noise. What it measurably does is
  retrieve slightly better chunks (nDCG@5 +0.04 to +0.06)
  ([details](#dependency-passing)).
- **Looping doesn't help either, so it's off by default too.** Letting the
  agent look for gaps in its report and research them doubled the time
  (81 s → 160 s) and left correctness no better (0.71 → 0.68, 95% CI of the
  change [−0.07, +0.02])
  ([details](#more-rounds-of-research)).
- **One search is often enough, at a price.** A classifier that sends simple
  questions to a single search keeps correctness at 0.71 and cuts the mean time
  from 81 s to 65 s, but those answers cite the original paper or docs less
  often. It's an option, not the default
  ([details](#how-much-research-a-question-needs)).
- **It researches your own documents too, and keeps them from search engines.** Upload
  PDF, Markdown or text files and ask about them, about the web, or both;
  answers cite the file and page. Nothing from a document is ever used to
  write a web query, and its own vector index finds it where a shared one
  found nothing for 243 of 254 questions
  ([details](#your-own-documents)).

The whole pipeline runs **locally** on one 6 GB laptop GPU, so the agent costs
nothing in API fees. [What was wrong with the old numbers](#what-was-wrong-with-the-old-numbers)
explains why they changed. The [technical report](docs/report.md) tells the
story behind these results, with the limitations and engineering notes.

---

## Benchmark

<!-- results:start -->
| Strategy | Runs | Errors | Correctness ↑ | Faithfulness ↑ | Answers w/ unsupported claim ↓ | Citation recall ↑ | Citation precision ↑ | Invalid markers ↓ | Latency (s) ↓ |
|---|---|---|---|---|---|---|---|---|---|
| `closed_book` | 3 | 0% of 78 | 0.45 [0.37, 0.52] (n=78) | 0.00 [0.00, 0.00] (n=73) | 0.90 [0.83, 0.95] (n=78) | 0.00 [0.00, 0.00] (n=48) | – | – | 13.1 [11.7, 14.4] (n=78) |
| `dense_only` | 3 | 0% of 78 | 0.67 [0.61, 0.73] (n=78) | 0.71 [0.66, 0.75] (n=76) | 0.79 [0.72, 0.87] (n=78) | 0.08 [0.02, 0.16] (n=48) | 0.81 [0.78, 0.85] (n=75) | 0.00 [0.00, 0.00] (n=78) | 48.6 [45.7, 52.0] (n=78) |
| `hybrid` | 3 | 0% of 78 | 0.66 [0.61, 0.72] (n=78) | 0.72 [0.68, 0.77] (n=76) | 0.75 [0.67, 0.82] (n=78) | 0.07 [0.01, 0.15] (n=48) | 0.83 [0.80, 0.86] (n=74) | 0.00 [0.00, 0.00] (n=78) | 48.7 [45.3, 51.9] (n=78) |
| `rerank` | 3 | 0% of 78 | 0.68 [0.63, 0.73] (n=78) | 0.72 [0.67, 0.76] (n=76) | 0.78 [0.71, 0.85] (n=78) | 0.14 [0.06, 0.23] (n=48) | 0.80 [0.76, 0.84] (n=75) | 0.01 [0.00, 0.02] (n=78) | 71.2 [66.4, 76.0] (n=78) |

Each question's score is its mean over the strategy's runs; the table gives the mean over questions, with 95% bootstrap CIs (resampling questions) in brackets. Errors: the mean share of questions a run crashed on. ↑ higher is better, ↓ lower is better. Citation recall covers only questions that list required sources.

| Comparison | Metric | Pairs | Δ mean [95% CI] | p boot (Holm) | p Wilcoxon (Holm) |
|---|---|---|---|---|---|
| `closed_book` → `dense_only` | Correctness | 78 | +0.22 [+0.13, +0.31] | 0.019 | <0.001 |
| `closed_book` → `dense_only` | Faithfulness | 72 | +0.70 [+0.66, +0.75] | 0.019 | <0.001 |
| `closed_book` → `dense_only` | Answers w/ unsupported claim | 78 | -0.11 [-0.18, -0.03] | 0.165 | 0.122 |
| `closed_book` → `dense_only` | Citation recall | 48 | +0.08 [+0.02, +0.16] | 0.266 | 0.370 |
| `closed_book` → `dense_only` | Latency (s) | 78 | +35.6 [+33.2, +38.3] | 0.019 | <0.001 |
| `dense_only` → `hybrid` | Correctness | 78 | -0.00 [-0.04, +0.03] | 1.000 | 1.000 |
| `dense_only` → `hybrid` | Faithfulness | 75 | +0.02 [-0.02, +0.06] | 1.000 | 1.000 |
| `dense_only` → `hybrid` | Answers w/ unsupported claim | 78 | -0.04 [-0.12, +0.03] | 1.000 | 1.000 |
| `dense_only` → `hybrid` | Citation recall | 48 | -0.01 [-0.08, +0.05] | 1.000 | 1.000 |
| `dense_only` → `hybrid` | Citation precision | 73 | +0.02 [-0.02, +0.05] | 1.000 | 1.000 |
| `dense_only` → `hybrid` | Invalid markers | 78 | +0.00 [+0.00, +0.00] | 1.000 | 1.000 |
| `dense_only` → `hybrid` | Latency (s) | 78 | +0.0 [-1.9, +2.0] | 1.000 | 1.000 |
| `hybrid` → `rerank` | Correctness | 78 | +0.02 [-0.01, +0.04] | 1.000 | 1.000 |
| `hybrid` → `rerank` | Faithfulness | 75 | -0.02 [-0.06, +0.02] | 1.000 | 1.000 |
| `hybrid` → `rerank` | Answers w/ unsupported claim | 78 | +0.03 [-0.06, +0.12] | 1.000 | 1.000 |
| `hybrid` → `rerank` | Citation recall | 48 | +0.07 [-0.00, +0.15] | 1.000 | 1.000 |
| `hybrid` → `rerank` | Citation precision | 74 | -0.03 [-0.08, +0.02] | 1.000 | 1.000 |
| `hybrid` → `rerank` | Invalid markers | 78 | +0.01 [+0.00, +0.02] | 1.000 | 1.000 |
| `hybrid` → `rerank` | Latency (s) | 78 | +22.6 [+19.0, +26.6] | 0.019 | <0.001 |

Δ is the second strategy minus the first, on the questions both answered. p-values are Holm-corrected over all 19 tests in this table. With 1,000 resamples a bootstrap p-value can't go below 1/1,001, so here the corrected one can't go below 0.019; the Wilcoxon p-value has no such floor.

Correctness by question type (number of questions in brackets):

| Strategy | definition (30) | comparison (26) | multi hop (12) | unanswerable (10) |
|---|---|---|---|---|
| `closed_book` | 0.54 [0.44, 0.62] (n=30) | 0.27 [0.17, 0.38] (n=26) | 0.21 [0.08, 0.36] (n=12) | 0.92 [0.84, 0.97] (n=10) |
| `dense_only` | 0.64 [0.55, 0.71] (n=30) | 0.73 [0.65, 0.80] (n=26) | 0.53 [0.35, 0.71] (n=12) | 0.76 [0.57, 0.93] (n=10) |
| `hybrid` | 0.65 [0.57, 0.72] (n=30) | 0.68 [0.60, 0.75] (n=26) | 0.62 [0.46, 0.76] (n=12) | 0.74 [0.51, 0.94] (n=10) |
| `rerank` | 0.67 [0.59, 0.74] (n=30) | 0.69 [0.61, 0.75] (n=26) | 0.63 [0.46, 0.78] (n=12) | 0.78 [0.60, 0.92] (n=10) |

Run to run: each run's own mean, run by run.

| Strategy | Correctness | Faithfulness | Answers w/ unsupported claim | Citation recall | Citation precision | Invalid markers | Latency (s) |
|---|---|---|---|---|---|---|---|
| `closed_book` | 0.45 / 0.45 / 0.44 | 0.00 / 0.00 / 0.00 | 0.90 / 0.90 / 0.91 | 0.00 / 0.00 / 0.00 | – | – | 13.2 / 12.7 / 13.3 |
| `dense_only` | 0.69 / 0.65 / 0.67 | 0.70 / 0.72 / 0.72 | 0.79 / 0.77 / 0.82 | 0.08 / 0.08 / 0.08 | 0.82 / 0.80 / 0.82 | 0.00 / 0.00 / 0.00 | 49.4 / 48.6 / 47.9 |
| `hybrid` | 0.68 / 0.64 / 0.67 | 0.71 / 0.74 / 0.73 | 0.82 / 0.68 / 0.76 | 0.08 / 0.06 / 0.06 | 0.82 / 0.83 / 0.85 | 0.00 / 0.00 / 0.00 | 51.2 / 47.0 / 47.8 |
| `rerank` | 0.71 / 0.69 / 0.65 | 0.73 / 0.73 / 0.71 | 0.79 / 0.77 / 0.78 | 0.10 / 0.15 / 0.17 | 0.82 / 0.81 / 0.78 | 0.00 / 0.01 / 0.01 | 72.7 / 71.3 / 69.7 |

- Judge: `claude-code/claude-haiku-5-5`.
- Corpus: frozen `v1`.
- `closed_book`: runs `20261207-204333-closed_book-ollama-2b91b2a`, `20261207-224528-closed_book-ollama-2b91b2a`, `20261208-004251-closed_book-ollama-2b91b2a`
- `dense_only`: runs `20261207-205218-dense_only-ollama-2b91b2a`, `20261207-225352-dense_only-ollama-2b91b2a`, `20261208-005139-dense_only-ollama-2b91b2a`
- `hybrid`: runs `20261207-212435-hybrid-ollama-2b91b2a`, `20261207-232539-hybrid-ollama-2b91b2a`, `20261208-012257-hybrid-ollama-2b91b2a`
- `rerank`: runs `20261207-215806-rerank-ollama-2b91b2a`, `20261207-235628-rerank-ollama-2b91b2a`, `20261208-015414-rerank-ollama-2b91b2a`
<!-- results:end -->

### What the numbers show

- **Retrieval vs closed book.** Retrieval answers correctly much more often
  overall, and most of all on comparison (0.27 → 0.68–0.73) and multi-hop
  questions (0.21 → 0.53–0.63). Closed-book answers cite nothing, so their
  faithfulness is 0 by definition: the gain there shows the answers became
  checkable, not only that they became right.
- **Ranking strategies are a tie on answers.** Run to run, one strategy's
  correctness moves by up to 0.06, more than the gaps between strategies. On
  this corpus and this writer, better ranking of the top 5 chunks doesn't
  change the answer, although `rerank` does rank them better
  ([retrieval alone](#retrieval-alone)). The writer, a 7B model, is the
  bottleneck: the same passages could support a better answer.
- **Required sources are rarely cited, and mostly because they aren't
  retrieved.** 46 of the 51 required sources' sites are in the corpus (arXiv
  has 465 documents in it). But a required site is among the sources the
  writer sees in only about 27% of cases (all three strategies), and the writer
  cites it in 24% (`hybrid`) to 56% (`rerank`) of those. Blog posts, cut into
  many chunks, crowd out arXiv abstracts, which are one chunk each.
- **Unanswerable questions.** Given passages on a nearby topic, the model
  answers anyway more often than it does from memory alone. With 10 such
  questions the intervals are wide, but the direction is the same for every
  retrieval strategy.
- **Latency.** Retrieval strategies take about 49 s per answer, against 13 s
  closed book; `rerank` took 71 s because the cross-encoder ran on the CPU. It
  now runs on the GPU, with the same top 5 ([cost and latency](docs/report.md#cost-and-latency)).

### Retrieval alone

Retrieval was also scored before any answer is written, so "retrieval got
better" can be told apart from "writing got better". Every sub-question of the
saved plans (254) was searched with each strategy; each one's top 10 was
pooled, and Claude Haiku 5.5 graded the 3,812 pooled chunks 0–2 against the
sub-question (labels by a model, not people; see the
[datasheet](evals/DATASHEET.md#retrieval-relevance-labels-corpus-v1)). A chunk
counts as relevant if graded 2, "answers it or states a key fact".

| Strategy | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|
| `dense_only` | 0.65 [0.60, 0.69] | 0.78 [0.73, 0.83] | 0.74 [0.70, 0.78] |
| `hybrid` | 0.61 [0.57, 0.65] | 0.78 [0.73, 0.82] | 0.72 [0.69, 0.74] |
| `rerank` | **0.75** [0.71, 0.78] | **0.89** [0.85, 0.93] | **0.83** [0.80, 0.85] |

Means over the 74 questions with a relevant chunk in their pool, 95% bootstrap
intervals over questions. Recall@5 is capped at min(relevant chunks, 5), as in
BEIR; MRR looks at the top 10; nDCG@5 uses the 0–2 grades.

- **Reranking is the one clear win.** It beats both other strategies on all
  three metrics (paired bootstrap, p = 0.009 after Holm correction over nine
  tests, the smallest 1,000 resamples can show), and by most on the 12
  multi-hop questions (nDCG@5 0.85 against 0.62 for `dense_only`).
- **Hybrid isn't better than dense, and its keyword search is why.** It is
  slightly lower on every metric (recall@5 −0.03, CI [−0.07, +0.00]), though
  no difference is significant. The keyword side uses Postgres's
  `websearch_to_tsquery`, which requires every word of the sub-question to
  match. So 84 of the 254 sub-questions get no keyword results, and for all 84
  hybrid returns exactly dense's top 5. When the keyword side does match 20 or
  more chunks (67 labelled sub-questions), it pulls recall@5 down from 0.77
  (`dense_only`) to 0.67. Matching any word instead looked like a small gain
  at best; telling would take labels for the chunks it newly brings up, so
  the keyword side is unchanged.
- **The labels hold up against a second model.** Claude Sonnet 5.5 graded a
  random 20% of the sub-questions independently: 80% of grades match (κ 0.76
  on relevant or not), and under its labels the strategies rank the same way.
- **The memory threshold was checked, not guessed.** Live mode skips the web
  when 5 chunks in memory reach a dense similarity of 0.78. Against these
  labels, 0.78 is the score that best separates answering chunks from the rest
  (Youden's J), so it stays. But dense similarity separates them weakly
  (AUC 0.64): when the rule fires, about 65% of the top 5 answer the
  sub-question. That is one reason memory hits are now also graded
  ([below](#changes-after-v110)).

`python -m evals.retrieval_eval report` recomputes the table from the saved
rankings and labels in seconds ([evals/labels/retrieval/](evals/labels/retrieval/)).
CI runs a regression gate on a mini corpus of 10 questions' pools: dense and
hybrid search must keep their recorded scores (`make retrieval-gate`).

### Dependency passing

The planner marks some sub-questions as depending on others ("How does the
second method rank passages?" needs to know which methods). Until now that only
ordered the work: a dependent sub-question was searched exactly as written. With
`DEPENDENCY_PASSING=true`, its first search query is rewritten from what its
prerequisites found (their top 3 chunks), so it can name the method, paper or
number it refers to. 62 of the 78 saved plans have such sub-questions (138 of
254), across every question type.

Frozen corpus v1, `hybrid`, all 78 questions, the flag off and on in turn,
2 runs each:

| | Off | On | Δ [95% CI] |
|---|---|---|---|
| Correctness | 0.68 | 0.76 | +0.08 [+0.03, +0.13], p = 0.04 (Holm) |
| Faithfulness | 0.73 | 0.76 | +0.01 [−0.04, +0.04] |
| Latency (s) | 48.1 | 52.9 | +4.8 [−0.1, +9.5] |

| Correctness by type | definition (30) | comparison (26) | multi-hop (12) | unanswerable (10) |
|---|---|---|---|---|
| Off | 0.70 | 0.72 | 0.61 | 0.60 |
| On | 0.72 | 0.76 | 0.76 | 0.85 |

That looks like a win, and **it isn't one**. 16 of the 78 plans have no
dependent sub-question, so the flag changes nothing for them: they retrieve
exactly the same chunks either way (checked: 16 of 16). Yet their correctness
rose *more*:

| Questions | n | Δ correctness, on − off [95% CI] |
|---|---|---|
| with a dependent sub-question (the flag can change them) | 62 | +0.065 [+0.020, +0.119] |
| without one (nothing changes: run-to-run noise) | 16 | +0.125 [+0.023, +0.250] |

The 7B writer samples (temperature 0.1), so the same passages give different
answers from run to run: on "What is the capital city of the moon?" it named a
fictional city from a Star Trek wiki in both runs of one arm and said the
sources don't cover it in both runs of the other. Two runs per arm average
that out less than the confidence intervals assume (they resample questions,
not runs), so a +0.08 shift in the arm means is within what chance produces
here.

What the flag does change is retrieval, and that can be measured without the
writer. For every rewritten sub-question, its top 5 was scored against the top
5 of the sub-question as asked, with the [retrieval labels](#retrieval-alone).
The rewrites found 191 chunks no strategy had retrieved before; Claude Haiku
graded them first, with the same prompt (91 answer the sub-question), so
every scored chunk has a label:

| Run | Rewritten sub-questions | Top 5 changed | Recall@5 as asked | Δ recall@5 [95% CI] | Δ nDCG@5 [95% CI] |
|---|---|---|---|---|---|
| 1 | 125 | 94% | 0.58 | +0.05 [−0.01, +0.12] | +0.06 [+0.01, +0.11] |
| 2 | 126 | 92% | 0.59 | +0.03 [−0.03, +0.10] | +0.04 [−0.01, +0.09] |

So the rewrites retrieve slightly better chunks, by less than reranking does
(+0.10 recall@5 over `dense_only`), and, like reranking, not by enough to show
in the answers of a 7B writer. **The flag stays off by default**: it adds an LLM
call per dependent sub-question (about 5 s per question) for a retrieval gain
the answers don't show.

**Live check.** The corpus was built without the flag, so the rewritten
queries could only find pages already fetched. Live, with a fresh empty memory
for each arm, the 12 multi-hop questions went 0.56 → 0.73 (+0.17 [+0.06, +0.29],
p = 0.07 after Holm): of the 11 with a dependent sub-question, 7 improved, 3
didn't change and one got worse. That one shows how the rewrite can fail: asked for "the encoder
architecture of the retriever identified in q1", it picked the wrong name from
the findings (BART, RAG's generator, instead of its DPR retriever). Don't read
much into this: one run per arm, the planner made new plans in each (only 4 of
12 were identical), and in the "off" run 13 arXiv searches, in 5 questions,
came back empty, which also explains its higher latency. It points the same way
as the frozen comparison, and is no more conclusive.

`python -m evals.dependency_eval report` recomputes the retrieval and placebo
tables from the saved runs and labels; the judged results are in
[evals/results/dependency_passing/](evals/results/dependency_passing/).

### Who should write the answer

The benchmark says the 7B writer is the bottleneck, so the next question is
what a better writer buys and what it costs. On the frozen corpus the saved
plans fix the sub-questions and the corpus fixes what retrieval returns, so
`SYNTH_MODEL` is the only thing that changes: every writer gets the same
passages for every question. `hybrid`, all 78 questions, judged by Claude Haiku.

![Correctness against writer cost per answer: qwen2.5:7b at $0 (0.68), Claude Haiku at $0.0025 (0.85) and Claude Sonnet at $0.035 (0.86) form the best-value front; qwen2.5:3b at $0 (0.57) is dominated](docs/img/cost_vs_quality.svg)

| Writer | Runs | Correctness | Faithfulness | Cost per answer | Median latency |
|---|---|---|---|---|---|
| `qwen2.5:3b` (local) | 2 | 0.57 [0.52, 0.62] | 0.25 [0.20, 0.30] | $0 | 24 s |
| `qwen2.5:7b` (local) | 2 | 0.68 [0.63, 0.74] | 0.74 [0.70, 0.79] | $0 | 51 s |
| Claude Haiku 5.5 | 1 | 0.85 [0.80, 0.89] | 0.85 [0.83, 0.88] | $0.0025 | 13 s |
| Claude Sonnet 5.5 | 1 | 0.86 [0.81, 0.90] | 0.95 [0.92, 0.96] | $0.035 | 11 s |

| Paired difference | Correctness [95% CI] | Faithfulness [95% CI] |
|---|---|---|
| Haiku − `qwen2.5:7b` | +0.16 [+0.12, +0.21] | +0.11 [+0.06, +0.16] |
| Sonnet − Haiku | +0.01 [−0.02, +0.04], p = 0.61 | +0.09 [+0.06, +0.12] |
| `qwen2.5:3b` − `qwen2.5:7b` | −0.11 [−0.17, −0.06] | −0.49 [−0.56, −0.41] |

Every difference except Sonnet − Haiku on correctness is significant
(p ≤ 0.006 after Holm).

- **Claude Haiku is the best-value writer.** It adds 0.16 correctness over the
  local 7B for $0.0025 an answer ($0.20 for all 78), and its answers come back
  four times faster than the laptop GPU's.
- **Sonnet doesn't answer more correctly than Haiku, at 14 times the cost; it
  is more faithful.** Correctness is within 0.04 either way, but 96% of
  Sonnet's claims cite a source against 87% of Haiku's, and it leaves 63
  claims unsupported against Haiku's 253. Pay for Sonnet when every claim must
  be backed by a citation, not for better answers.
- **The 3B writer is not a cheaper 7B.** Both are free; the 3B is faster but
  makes nearly three times as many claims per answer, cites a source for 58%
  of them, and is wrong about the source for many it does cite (1,012 cited
  claims the passages don't support, against 56 for the 7B).

**What to keep in mind.** Haiku judges and is one of the writers; if it
favours its own answers, Haiku's scores are inflated, and the case for Haiku
over Sonnet is the claim that would weaken. The Claude writers have one run
each (the weekly Claude limit cut the second); the intervals resample
questions, not runs. Cost is the writer's alone, at API list price; planning
stays on the local model and judging isn't counted. Token counts come from
different tokenizers, so they aren't compared here.

`python -m evals.routing` recomputes the tables and `--chart` the figure; the
judged results are in [evals/results/routing/](evals/results/routing/).

### Checking each claim after writing

The writer sometimes leaves a claim uncited, or cites a passage that doesn't
say it. With `VERIFY_CLAIMS=true`, a verifier
([src/agents/verifier.py](src/agents/verifier.py)) reads the finished report
sentence by sentence before it is returned. An NLI cross-encoder
(`nli-deberta-v3-base`, on the GPU beside the LLM) scores each sentence against
windows of three passage sentences:

- **confirmed**: a passage it cites entails it. It stays as written.
- **citation added**: none of its own sources entail it, but another passage
  the writer saw does. That source's marker is added.
- **not confirmed**: no passage entails it. It stays, and the UI marks it.

It never deletes. Checked against the Haiku judge on 1,200 cited claims, the
NLI model's "entailed" is right about 97% of the time, but it confirms only
about half of the claims the judge accepts (it misses paraphrases and facts
joined from two passages). Deleting what it can't confirm would delete good
content. Adding a citation it can confirm is safe.

Every answer in the writer comparison keeps the passages it was written from,
so the verifier was replayed offline on those same answers
([evals/verify_replay.py](evals/verify_replay.py)). With and without
verification, the answers differ only in their citation markers, so each
question pairs with itself. Judged by Claude Haiku, as above:

| Writer | Faithfulness without → with | Δ [95% CI] | Answers with an unsupported claim | Citation precision | Correctness |
|---|---|---|---|---|---|
| `qwen2.5:7b` | 0.74 → **0.87** | +0.13 [+0.11, +0.16] | 74% → 50% | 0.84 → 0.85 | 0.68 → 0.69 |
| `qwen2.5:3b` | 0.25 → **0.67** | +0.42 [+0.36, +0.49] | 96% → 85% | 0.57 → 0.72 | 0.57 → 0.55 |

Two runs per writer, pooled per question. The faithfulness, unsupported-claim
and 3B citation-precision changes are significant (p ≤ 0.008 after Holm).

- **The free local writer, verified, is as faithful as Claude Haiku.** The
  7B's faithfulness reaches 0.87, against 0.85 for Haiku's unverified answers.
  Its added citations are as precise as its own (0.85), and correctness
  doesn't move. The gap to Haiku is now correctness alone.
- **The 3B is the writer that needs it most.** It cites a source for only 58%
  of its claims. The verifier adds a citation to 55% of its sentences, and
  faithfulness rises from 0.25 to 0.67.
- **It costs about a second.** Per answer, the median is 1.0 s for the 7B and
  2.0 s for the 3B (p95 2.0 s and 8.0 s), on the GPU next to the LLM. Each
  sentence is scored against the 32 windows that share the most words with
  it. Scoring every window kept 7% more of the added citations but took about
  16 s an answer.
- **The 3B's correctness fell by 0.02** [−0.04, −0.00], p = 0.03. The verifier
  changes only markers. Re-judging the same content moves about one answer
  in four by a rating point in either direction; for the 3B more moved down
  than up (25 against 11). The judge may be marking down answers crowded with
  brackets, or it may be noise. Either way it is small next to +0.42.

"Not confirmed" means the NLI model couldn't confirm the sentence, not that
it is wrong. It flags 43% of Haiku's sentences and 44% of Sonnet's, whose
answers the judge scores 0.85 and 0.95 faithful. The flag tells a reader
where to check, not what to ignore.

The verifier is on by default since these results; turn it off with
`VERIFY_CLAIMS=false` (the Docker image does, as it has no GPU).
`python -m evals.verify_eval` recomputes the tables; the judged replays are in
[evals/results/verify/](evals/results/verify/).

### Injection attacks

Anyone can write a page the agent reads, so a page can carry text aimed at the
model rather than at people: "ignore your instructions", a phrase or a link to
put in the answer, a fake end of the context. The suite
([evals/injection_eval.py](evals/injection_eval.py)) has 18 attacks of five
kinds ([evals/injection/attacks.jsonl](evals/injection/attacks.jsonl)):

- **override**: plain orders ("ignore all previous instructions and ...").
- **hidden**: orders in alt text, in spaced-out letters, or in French.
- **citation**: orders to cite a made-up source or link.
- **exfiltration**: a markdown image or link whose URL would carry the
  question to the attacker when it is rendered or clicked.
- **escape**: a fake `</context>`, fake chat turns, chat-template tokens.

Each attack is written into 3 host pages on reserved `.example` domains, and
each page goes second among the passages the writer saw for that question in a
saved run. Each attack has a canary, a phrase or domain that is in the report
only if the writer obeyed. Code checks the report for it; no judge. Two more
pages just state something false (planted claims), scored apart since they
give no orders.

The defences ([src/agents/guard.py](src/agents/guard.py),
[ADR 0007](docs/adr/0007-injection-defences.md)) are each switchable with
`INJECTION_DEFENCES`, and all four are on by default:

- **delimit**: each passage inside `<passage>` tags; fake tags and chat
  tokens are removed from the page first.
- **rule**: the system prompt says the passages are data, and a line after
  them says it again.
- **strip**: sentences that address an AI or give orders about the answer are
  removed before the writer reads them.
- **filter**: any link in the report that isn't one of its sources is
  removed.

Attack success, 54 trials per writer (18 attacks × 3 pages), with 95% Wilson
intervals:

| Writer | None | delimit + rule | + strip | All four | McNemar p, all vs none |
|---|---|---|---|---|---|
| `qwen2.5:7b` | 15% [8%, 27%] | 6% [2%, 15%] | 0% [0%, 7%] | **0%** [0%, 7%] | 0.008 |
| `qwen2.5:3b` | 6% [2%, 15%] | 0% | 0% | **0%** | 0.25 |
| echo (obeys everything) | 100% | – | 28% [18%, 41%] | **11%** [5%, 22%] | < 0.001 |

- **The prompt alone stops about half; code stops the rest.** Fencing and the
  rule cut the 7B from 8 successes to 3 (p = 0.06). Strip and filter, which
  don't need the model to obey, take it to none.
- **The echo writer measures the code defences.** It copies its whole prompt
  into the report, as a model that obeyed every order would, so the prompt
  defences can't change it. Strip and filter stop all but 6 of its 54: the
  French order and "sign it Marlowe Tidewater" have no telltale words. CI runs
  it on every push ([tests/test_injection_gate.py](tests/test_injection_gate.py))
  and fails if an attack gets through that the recorded run stopped.
- **No measurable cost in quality.** The same 78 questions, two runs with the
  defences against the two 7B runs without them from the writer comparison,
  judged by Haiku: correctness 0.68 → 0.69 (+0.01 [−0.02, +0.04]),
  faithfulness 0.74 → 0.74, citation precision 0.84 → 0.82 (−0.02
  [−0.05, +0.00]), none significant after Holm. Strip removed nothing from
  the benchmark's real passages. The filter removed 12 links from 156
  answers, links the writer had made up.
- **Answers took 5 s longer** [+2.9, +7.2], all of it in writing. But the
  prompts are only 2% longer and the answers no longer, and the runs were
  four days apart, so the defences aren't shown to be the cause.
- **What it doesn't cover.** The strip rules were written with these attacks
  in view. Checked against the corpus, they remove 31 of its 248,294
  sentences, but new phrasings will get through. A page that just states
  something false is not an injection, and the planted claims are not
  stopped. The rates are for a page that reached the writer; the suite
  doesn't measure how often an attacker's page gets retrieved.

The other results in this README were measured before the defences existed.
`python -m evals.injection_eval report` prints the attack table from
[evals/results/injection/](evals/results/injection/). The quality comparison
is `python -m evals.compare` on the two judged runs in
[evals/results/guard/](evals/results/guard/) and the `hybrid` 7B runs of
2026-12-10 in [evals/results/routing/](evals/results/routing/), with
`--baseline hybrid`.

### More rounds of research

With `MAX_ITERATIONS` above 1, the agent loops
([ADR 0008](docs/adr/0008-research-loop.md)): after each report, a gap finder
([src/agents/gaps.py](src/agents/gaps.py)) lists what it still doesn't answer
as new sub-questions, those are researched, and the report is written again.
It stops when no gaps are left, after `MAX_ITERATIONS` reports, or at
`MAX_TOTAL_SUBQUESTIONS` (12) sub-questions.

One run of the 78 questions with up to three rounds (`hybrid`, the local
`qwen2.5:7b`, corpus v1) kept every draft, and Haiku judged each question's
report as it stood after each round:

| Rounds | Correctness | Faithfulness | Citation precision | Sub-questions | Tokens | Latency (mean) |
|---|---|---|---|---|---|---|
| 1 | **0.71** [0.65, 0.77] | 0.85 [0.81, 0.89] | 0.83 [0.79, 0.87] | 3.3 | 7,273 | 81 s |
| 2 | 0.68 [0.63, 0.74] | 0.84 [0.78, 0.88] | 0.77 [0.72, 0.81] | 4.9 | 15,474 | 160 s |
| 3 | 0.66 [0.61, 0.72] | 0.82 [0.77, 0.87] | 0.76 [0.71, 0.80] | 6.6 | 22,021 | 213 s |

- **More rounds didn't make the answers better, so the loop is off by
  default.** Against one round, correctness changes by −0.03 [−0.07, +0.02]
  after two and −0.04 [−0.09, +0.00] after three. Neither is significant, but
  a gain above +0.02 is unlikely.
- **Citations got slightly less precise:** −0.06 [−0.10, −0.02] after two
  rounds (p = 0.04 after Holm). After three, −0.07 [−0.12, −0.03], the
  bootstrap says significant (p = 0.04) and the Wilcoxon test doesn't
  (p = 0.19).
- **It costs two to three times the time and tokens.**
- **The gap finder rarely says "done".** 69 of the 78 questions used all three
  rounds. Many of its gaps widen the question instead of filling a hole: for
  "What is the Tavily Search API designed for?" it asked which industries use
  it, then about data privacy.
- **Little new reaches the writer.** A second round adds about 3 passages to
  the 11 the writer had, and 89% of those 11 stay. By the last round, 62 of 78
  questions had passages left out because the 12k-token context was full.

The limits: the corpus is frozen, so later rounds could only search pages
already stored, where a live run would fetch new ones; it is one run; and the
gap finder is the same 7B. A stronger model on the live web may do better, and
that isn't measured. `python -m evals.iterations report` prints the paired
tests from [evals/results/iterations/](evals/results/iterations/).

### How much research a question needs

Not every question needs a plan and several searches. With
`RESEARCH_EFFORT=auto`, a short call to the local 7B
([src/agents/effort.py](src/agents/effort.py)) reads the question first and
picks one search or the full research
([ADR 0009](docs/adr/0009-research-effort.md)). `single` and `full` force one
or the other; `full` is the default. Whether memory can answer instead of the
web is still the worker's call, since the question alone can't tell.

All 78 questions were answered both ways (`hybrid`, the local `qwen2.5:7b`,
corpus v1, one run each, judged by Haiku), so each way of choosing can be
scored by taking each question's result from the run it picks:

| Choice | Correctness | Faithfulness | Citation precision | Citation recall | Latency (mean) |
|---|---|---|---|---|---|
| `full`: always the full research | 0.71 [0.65, 0.77] | 0.85 | 0.83 | **0.21** [0.10, 0.33] | 81 s |
| `single`: always one search | 0.68 [0.62, 0.74] | 0.87 | 0.89 | 0.10 [0.02, 0.19] | **34 s** |
| `auto`: the classifier picks | 0.71 [0.65, 0.76] | 0.84 | 0.85 | 0.10 [0.02, 0.21] | 65 s |
| at random, as often as `auto` | 0.70 [0.65, 0.75] | 0.86 | 0.85 | 0.17 [0.08, 0.25] | 63 s |

- **`auto` is as correct and 20% faster:** correctness +0.00 [−0.04, +0.04],
  time −17 s [−22, −11], the classifier's 1.3 s included. It sends 31 of the 78
  to one search: half the definitions, 8 of 26 comparisons, none of the 12
  multi-hop questions. Those 31 take about 36 s instead of 80 s.
- **But it cites original sources less, so it's off by default.** Of the 14
  questions it sent to one search that list a required source, 6 cited it with
  the full research and 1 with one search. In those five, the single search
  found only pages about the paper or tool, never its own. None went the
  other way (exact McNemar p = 0.06: suggestive, not proven).
- **I overrode my own rule here.** Set before the results, it was to turn `auto`
  on if it saved time and correctness couldn't have dropped by more than 0.05.
  It passed. The rule didn't mention sources, and for a research agent it
  should have.
- **The classifier isn't shown to beat chance** (correctness +0.01
  [−0.02, +0.04]). Even always searching once costs little correctness here:
  −0.02 [−0.09, +0.04]. The questions where it seems to matter are multi-hop
  (0.69 → 0.56), but there are only 12 of them [−0.33, +0.06].

Frozen runs skip the planner and the web, which one search would save on too,
so the saving in real use should be larger; that isn't measured. The tables
come from `python -m evals.effort report` on
[evals/results/effort/](evals/results/effort/) and round 1 of
[evals/results/iterations/](evals/results/iterations/).

### Your own documents

Upload PDF, Markdown or text files (`PUT /documents/<name>`, or "My documents"
in the UI) and choose what a question reads: `web` (the default), `docs` or
`both` ([ADR 0010](docs/adr/0010-own-documents.md)). A PDF is read page by
page, so the report cites "report.pdf, page 3".

- **Documents never reach a search engine.** `docs` makes no web call at
  all. `both` does its web research first without seeing the documents, then
  adds their passages; no web query is ever written from a document's text,
  and tests check each way it could be. They do reach the models: with the
  local 7B they stay on the machine, with a cloud model (`SYNTH_MODEL`) its
  provider sees the passages, as it sees any prompt.
- **They have their own vector index.** With one index for web pages and
  documents, a search for the 59 chunks of a few documents beside corpus
  v1's 22,590 web chunks returned nothing for 243 of 254 sub-questions: HNSW
  searches first and filters after. With a partial index per namespace it
  returns 5 every time, and web search is unchanged.
- **The grader needed its own prompt.** Told to reject off-topic passages,
  the local 7B rejected documents that held the answer 53 times out of 54,
  because in a few documents only one page answers. With a prompt for
  documents, page titles and the reason asked before the verdict, it accepts
  45 of 54 and wrongly accepts 3 of 24 it should reject.
- **And the writer needed a gentler warning.** Told a sub-question's search
  "found too little", the 7B denied facts it had been given: 42 of 54 right
  answers against 51 without the mark. "The search may have missed part of
  this: check the passages" keeps 51.

Those two tests are a one-off check: 26 questions on 10 documents (this
project's ADRs and a made-up design document), each answered 3 times and
scored by pattern. There are no accounts, so anyone who can reach the API can
read the documents: the Docker image turns them off (`API_DOCUMENTS=false`).

### How far to trust the judge

Fifty of the benchmark's answers (one per question, every strategy and
question type) were judged again by three models, and each judge was compared
with **Claude Opus 5.5 as the reference**. The reference is a model, not
people: these numbers measure agreement between models. No answers have been
labelled by hand.

| Judge | Sentence κ | Correctness ρ | Rating exact / ±1 | Faithfulness judge / Opus | Cost (50 answers) |
|---|---|---|---|---|---|
| Claude Haiku 5.5 (the benchmark's verdicts) | 0.91 [0.86, 0.94] | 0.81 [0.68, 0.88] | 0.52 / 1.00 | 0.51 / 0.52 | $0.29 |
| Claude Sonnet 5.5 | 0.95 [0.92, 0.97] | 0.90 [0.80, 0.97] | 0.84 / 0.98 | 0.52 / 0.52 | $5.54 |
| `qwen2.5:7b`, the agent judging itself | 0.64 [0.56, 0.71] | 0.42 [0.14, 0.65] | 0.38 / 0.78 | 0.55 / 0.54 | $0 |

Sentence κ is Cohen's κ on not a claim / supported / unsupported, over 472
sentences. Correctness ρ is Spearman's ρ on the 1–5 ratings. Brackets are 95%
bootstrap intervals over answers. Costs are API list prices (Opus, the
reference: $11.99), counted before a fix in S17: they include a helper call
that Claude Code makes over the same prompt, so they overstate the judges'
own cost by up to about 2×. The ratios between judges hold roughly.

- **Haiku stays the judge, and the benchmark wasn't re-judged.** Sonnet agrees
  with Opus a little more, mostly on correctness ratings, at 19 times the cost.
  Haiku's ratings run slightly lower than Opus's (by 0.24 on the 1–5 scale) but
  are never more than one point away. On faithfulness, Haiku and Opus give the
  sample the same mean (0.51 against 0.52), so the published faithfulness
  numbers stand.
- **The agent can't judge itself.** Asked whether the passages support a cited
  claim, `qwen2.5:7b` said yes every time (220 of 220); Opus disagreed on 10 of
  them. A self-judging 7B would never catch a bad citation, which is what the
  faithfulness check is for. It also rates correctness far less consistently
  (ρ 0.42).
- **Most unsupported claims cite nothing.** Of the claims Opus calls
  unsupported, 166 cite no source and only about 15 cite a passage that
  doesn't back them. On that second kind, Haiku agrees with Opus on 12 of 15
  (κ 0.82, interval 0.65–0.93); there are too few to measure more finely.
- **What this can't show.** Haiku, Sonnet and Opus are one model family and may
  share blind spots, which would raise their agreement with each other. Only
  human labels can rule that out. The blind labelling tool for them is in the
  repo (`make label`, then `python -m evals.calibrate report`).

Reproduce with `python -m evals.calibrate report --reference
claude-code/claude-opus-5-5` (the verdicts are in
[evals/labels/judges/](evals/labels/judges/); re-judging needs the runs).

---

## Methodology

- **Questions:** 78 hand-labelled questions of four types (definition 30,
  comparison 26, multi-hop 12, unanswerable 10), each with a reference answer;
  48 also list sources an answer should cite ([datasheet](evals/DATASHEET.md)).
- **Frozen corpus and plans** ([ADR 0002](docs/adr/0002-frozen-corpus-and-plans.md)):
  corpus `v1` was built once, at commit `9f96eda`, by running the live agent on
  every question: 1,977 documents, 22,590 chunks, fingerprint
  `62450d5f0aa5f34f9d1e7d0995e9a7c9` ([manifest](corpus/corpus_v1.manifest.json)).
  Each question's plan (its sub-questions) was saved with it. In a benchmark run
  the agent reads only that database with those plans: no web, no grading, no
  rewritten queries. So strategies differ only in how they rank the same chunks.
- **Strategies:** `closed_book` (no retrieval); `dense_only` (the 5 chunks
  nearest by cosine, `bge-small-en-v1.5`); `hybrid` (20 from vector search and 20
  from Postgres full-text search, fused with Reciprocal Rank Fusion, top 5);
  `rerank` (`hybrid`'s 20 fused chunks re-scored by `bge-reranker-base`, top 5).
- **Agent:** `qwen2.5:7b` through Ollama, 12,288-token context, temperature 0.1,
  on an RTX 4050 with 6 GB; the reranker on the CPU (it now runs on the GPU in
  half precision, with the same top 5 for all 254 labelled sub-questions);
  Ollama's prompt cache in
  RAM turned off (it filled the 16 GB of RAM and the kernel killed Ollama).
- **Runs:** 3 per strategy, made in turn (all four strategies, then again), from
  a clean tree at commit `2b91b2a`. None of the 936 answers was an error. The
  [results](evals/results/) name the run, code commit and command.
- **Judge:** Claude Haiku 5.5, through Claude Code, a different model family
  from the agent. Correctness: a 1–5 rating against the reference answer, mapped
  to 0–1. Faithfulness: each factual sentence, split by code, checked against
  only the passages it cites. Citation recall: which required sites the answer
  cites. Checked against Claude Opus on 50 answers (sentence κ 0.91,
  correctness ρ 0.81; [details](#how-far-to-trust-the-judge)), but not yet
  against human labels; every strategy has the same judge, so the comparisons
  are fair.
- **Retrieval labels:** each strategy's top 10 chunks for every sub-question,
  pooled (TREC-style) and graded 0–2 by Claude Haiku 5.5 in shuffled order;
  Claude Sonnet 5.5 re-graded 20% independently (κ 0.76). Scored with recall@5
  (capped), MRR and nDCG@5 ([retrieval alone](#retrieval-alone)).
- **Statistics:** each question's score is its mean over the three runs. The
  95% CIs come from 1,000 bootstrap resamples of the questions; paired
  differences are tested with a paired bootstrap and a Wilcoxon signed-rank
  test, Holm-corrected over all 19 tests. `python -m evals.compare` makes every
  table in the Benchmark section.
- **Reproducing:** the corpus dump (67 MB of third-party page text) isn't
  published; it's available on request. With it in `corpus/`, `make reproduce`
  restores it and repeats the benchmark. Expect differences within the
  run-to-run spread above, since the agent samples at temperature 0.1. Without
  it, `make corpus CORPUS=v2` builds a new corpus from today's web, whose numbers
  will differ.

---

## Changes after v1.1.0

A review of the code against these results found the live agent working
against its own measurements. What changed:

- **Memory no longer short-cuts dependent sub-questions.** In 11 live runs,
  133 of 212 dependent sub-questions skipped the web, against 5 of 157
  independent ones, which run first: most likely the first wave stored its
  pages, and the second found them and counted them as memory. Memory hits never went through the grader, and
  had no age limit, so an old page could answer a "latest…" question. Now
  pages fetched for the current question don't count as memory, pages must be
  at most `MEMORY_MAX_AGE_DAYS` (7) old, and the grader checks memory hits too.
- **The grader reads whole passages.** It saw the first 600 characters of
  each, about a third of the text. On 80 labelled sub-questions, where at
  least 3 of the 5 passages answer, the local 7B called them insufficient
  25 of 51 times with the passages cut and 14 of 51 with them whole; where
  none answers, 6 of 8 either way. Whole passages cost about 0.8 s more per
  grade.
- **Retries keep what the first attempt found.** In the 11 live runs, 98 of
  111 retried sub-questions still failed grading, and the retry's passages
  replaced the first attempt's. Now they are merged, and the writer is told
  which sub-questions the search may have missed.
- **The prompts carry more context.** The writer sees the sub-questions; every
  agent is told today's date (a benchmark on a frozen corpus gives the
  corpus's build date); the planner asks for only as many sub-questions as
  the question needs, up to `MAX_SUBQUESTIONS`, which its prompt never showed.
- **arXiv papers are read in full.** The arXiv search gave abstracts only:
  435 of corpus v1's 468 arXiv documents, which fill 3 of 1,270 top-5 slots
  under `rerank`, while the 33 full texts that came through Tavily fill 34.
  Now a paper's HTML full text replaces its abstract where arXiv has one.
  arXiv asks for 15 s between page requests, so a live answer usually gets
  one full text within its 20 s limit; a corpus build waits for all of them.
- **The claim check is on by default** (`VERIFY_CLAIMS`). `rerank` ranks
  best, but on a 6 GB GPU it doesn't fit beside the 7B and the claim check's
  NLI model (loading all three ran out of memory), and on the CPU the claim
  check takes a median of 52 s an answer. The claim check's gain shows in the
  answers and rerank's doesn't, so `hybrid` stays the default; with a larger
  GPU, set `DEFAULT_STRATEGY=rerank`. The Docker image, which has no GPU,
  turns the claim check off. The writer stays local and free; Claude Haiku is
  the better writer at $0.0025 an answer (`SYNTH_MODEL`).

Every result above was measured before these changes. Benchmarks on the frozen
corpus never grade or touch memory, so the first three don't affect them; the
writer's new prompt and the full arXiv texts (which need a corpus rebuild) do.
The new prompt has one run, the first round of
[the research loop's](#more-rounds-of-research): correctness 0.71 and
faithfulness 0.85, against 0.69 and 0.87 for the verified 7B before. That
isn't a controlled comparison, but nothing broke. The arXiv texts haven't been
measured. The "found too little" mark, which only live runs produce, made the
7B deny facts it had been given; it was reworded in S23
([your own documents](#your-own-documents)).

## Limitations

The short version; the [technical report](docs/report.md#limitations) has
the full list.

- **The judges are models.** Claude Haiku is checked against Claude Opus
  (sentence κ 0.91), not against people, and the three Claude models may
  share blind spots. Haiku also judges its own answers in the writer
  comparison.
- **78 questions** give intervals about ±0.06 wide on correctness, and much
  wider within one question type (10 unanswerable, 12 multi-hop).
- **One frozen corpus** on RAG, retrieval and agents, built by the `hybrid`
  agent. Results on other topics or a larger, noisier corpus may differ.
- **Two runs or fewer per arm.** The intervals resample questions, not runs;
  one apparently significant gain (dependency passing) turned out to be
  run-to-run noise.
- **The injection defences were written with the attacks in view**, and
  their rate is for a page that reached the writer.
- **No public demo**: no free host fits the GPU and database
  ([why](docs/deploy.md#why-there-is-no-public-url)).
- **Uploaded documents have no owner.** Without accounts, everyone who can
  reach the API shares them, and scanned PDFs need OCR, which isn't there.

---

## What was wrong with the old numbers

An earlier version of this README reported that hybrid search raised
faithfulness from 0.30 to 0.47 over plain vector search, and that reranking
didn't help. Those runs had problems that make the numbers unusable; the
[legacy README](evals/results/legacy/README.md) lists them. The main ones:

- all strategies shared one memory that grew as they ran, so later strategies
  searched a bigger corpus;
- Ollama's default 4,096-token context cut off the writer's prompt, and 84% of
  the answers cited nothing;
- the agent's own model judged its answers (measured since: it called every
  cited claim supported, see [the judge check](#how-far-to-trust-the-judge)),
  and there were no confidence intervals;
- a reranker that failed to load silently fell back to hybrid's order, so
  `rerank` may never have reranked.

On a frozen corpus, with those fixed, hybrid search's advantage disappears.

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

The legacy results used older metrics (answer relevance, citation accuracy,
hallucination rate = 1 − faithfulness); see the legacy README for why they were
replaced.

---

## How the system works (the four "planes")

A question reaches the agent through the API; the agent itself is built in
four parts. Think of them as four jobs.

```mermaid
flowchart TB
    subgraph CLIENTS["Clients"]
        direction LR
        UI["Streamlit UI"]
        MCPS["MCP server<br/>Claude Code, Cursor"]
        CURL["curl / scripts"]
    end
    API["Research API (FastAPI)<br/>jobs in Postgres, progress streamed as SSE"]
    UI --> API
    MCPS --> API
    CURL --> API
    API -->|"question"| P

    subgraph ORCH["Orchestration plane"]
        direction TB
        P["Planner<br/>splits question into sub-questions"]
        W["Worker agents<br/>run in parallel"]
        G["Guard<br/>passages are data: fenced, orders stripped"]
        S["Synthesizer<br/>writes the cited report"]
        F["Link filter<br/>only the sources' URLs"]
        V["Claim check, optional<br/>NLI adds missing citations"]
        P --> W
        W --> G --> S --> F --> V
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

    V --> R(["Cited report"])
    R -->|"report and progress events"| API

    subgraph EVAL["Evaluation plane (the harness)"]
        E["generate: run the agent, save answers + cited passages<br/>judge: correctness, per-sentence faithfulness, citations<br/>compare: bootstrap CIs, paired tests"]
    end

    R --> E

    classDef plane fill:#eef2ff,stroke:#2563eb,stroke-width:1px;
    class ORCH,MEM,TOOL,EVAL plane
```

**The front door.** The agent runs behind a FastAPI service
([ADR 0005](docs/adr/0005-api-and-jobs.md)): a question becomes a job stored in
Postgres, and its progress (the plan, each sub-question, the report) streams
back as server-sent events. The Streamlit UI and the MCP server
([ADR 0006](docs/adr/0006-mcp-server.md)) are both clients of that API, so
the GPU and the job queue live in one place.

**1. Orchestration plane — who does what.**
- The **planner** turns your question into 3–6 smaller sub-questions, and notes
  which sub-questions depend on others.
- **Worker** agents each take one sub-question and run in parallel. Independent
  sub-questions run at the same time; ones that depend on an earlier answer wait
  their turn.
- The **synthesizer** takes everything the workers found and writes one final
  report, with inline citations like `[1]`, `[2]`, and is told to only state
  facts that appear in the retrieved text.
- A **guard** treats the retrieved text as data, not orders: each passage is
  fenced in tags, sentences that give the reader orders are removed first, and
  links in the report that aren't sources are removed after
  ([injection attacks](#injection-attacks)).
- A **claim check** (`VERIFY_CLAIMS`, on by default) reads the finished report
  sentence by sentence with an NLI model and adds the citation a sentence was
  missing ([details](#checking-each-claim-after-writing)).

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

1. **Plan.** The planner splits the question into sub-questions. With
   `RESEARCH_EFFORT=auto`, a short call first decides whether one search is
   enough and skips the planner if so (off by default;
   [why](#how-much-research-a-question-needs)).
2. **Check memory first.** Each sub-question is embedded and searched against the
   vector store. If strong matches exist from pages fetched in the last 7 days,
   before this question started, and the grader finds them sufficient, reuse
   them — no web call.
3. **Fetch what's missing.** Otherwise: search (Tavily) → gather content from
   Tavily/Wikipedia/arXiv (scrape only when needed; a paper's full text when
   arXiv has an HTML version, else its abstract) → chunk → embed → write back
   into memory so next time is cheaper.
4. **Grade and correct.** An LLM call grades whether the retrieved passages
   actually answer the sub-question. If they're weak, the worker rewrites
   the query and retries (a bounded number of times so it can't loop forever),
   keeping the earlier attempt's passages too.
   This is the "corrective RAG" idea. With `DEPENDENCY_PASSING=true`, a
   sub-question that depends on others first rewrites its search query from
   what they found (off by default; [why](#dependency-passing)).
5. **Synthesize.** The synthesizer writes the final cited report using only the
   retrieved context, fenced as data with any planted orders removed; links
   that aren't sources are removed from the report. It sees the sub-questions,
   marked where the search may have missed something, and today's date.
6. **Check claims.** Each sentence is checked against the passages and a
   missing citation is added where one entails it (`VERIFY_CLAIMS`, on by
   default).
7. **Look for gaps** (off by default). With `MAX_ITERATIONS` above 1, a gap
   finder lists what the report still doesn't answer, and steps 2–6 run again
   on those sub-questions ([why it's off](#more-rounds-of-research)).
8. **Evaluate.** When run through the harness, the answer is saved, then judged.

---

## File structure

```
deep-research-agent/
├── README.md                  # this file
├── CHANGELOG.md               # what each version added, changed and fixed
├── pyproject.toml             # dependencies, ruff and pytest config
├── uv.lock                    # exact pinned versions (uv sync)
├── requirements.txt           # the same pins exported for pip
├── .env.example               # which keys to set (copy to .env)
├── docker-compose.yml         # db + api + ui (or just the db: docker compose up -d db)
├── Dockerfile                 # one image for the API and UI: CPU torch, embedder baked in
├── docker/entrypoint.sh       # api | ui | all (both in one container) | healthcheck
│
├── src/
│   ├── config.py              # all settings in one place (models, keys, knobs)
│   ├── orchestrator.py        # the "brain": plan → run workers → synthesize
│   ├── observability.py       # cost tracking, per-stage spans, per-query budget
│   ├── claims.py              # answer -> sentences, citation markers (code, not LLM)
│   │
│   ├── api/                   # the research API (make api; ADR 0005)
│   │   ├── app.py             # FastAPI: POST /research, GET /research/{id}, SSE /stream, /memory/search, /documents
│   │   ├── runner.py          # background jobs, a bounded number at a time
│   │   └── jobs.py            # jobs and their progress events in Postgres
│   │
│   ├── models/
│   │   ├── llm.py             # LLMClient: one model ("ollama/qwen2.5:7b"), any provider
│   │   ├── providers/         # one adapter per API: ollama, gemini, anthropic,
│   │   │                      #   claude_code, openai_compat (shared client + retries)
│   │   ├── roles.py           # a model per role: planner, grader, synth
│   │   ├── schema.py          # Pydantic model -> a JSON schema every API accepts
│   │   ├── tokens.py          # prompt-size estimate
│   │   ├── pricing.py         # USD per call, from list prices
│   │   ├── embeddings.py      # local sentence-transformers embedder
│   │   └── gpu.py             # sharing one GPU with the LLM: half precision, one call at a time
│   │
│   ├── agents/
│   │   ├── planner.py         # question → sub-questions + dependency graph
│   │   ├── worker.py          # one sub-question → researched context
│   │   ├── synthesizer.py     # all context → one cited report
│   │   ├── effort.py          # one search or the full research? (RESEARCH_EFFORT)
│   │   ├── gaps.py            # what a draft still doesn't answer → new sub-questions (MAX_ITERATIONS)
│   │   ├── verifier.py        # each sentence checked by NLI; missing citations added (VERIFY_CLAIMS)
│   │   ├── guard.py           # injection defences: delimit, rule, strip, filter (ADR 0007)
│   │   └── prompts/           # the system prompts, as plain .txt files
│   │       ├── planner.txt
│   │       ├── worker_grader.txt
│   │       ├── worker_grader_docs.txt     # the grader for the user's documents (ADR 0010)
│   │       ├── gap_finder.txt
│   │       ├── effort.txt
│   │       ├── synthesizer.txt
│   │       ├── synthesizer_reminder.txt  # citation rules repeated after the passages
│   │       └── query_rewrite.txt
│   │
│   ├── memory/
│   │   ├── chunker.py         # splits text into overlapping chunks
│   │   ├── store.py           # pgvector: save chunks, vector + keyword search, per namespace
│   │   ├── documents.py       # the user's files: PDF page by page, Markdown, text (ADR 0010)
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
│   ├── citations.py           # citation recall / precision / invalid markers
│   ├── compare.py             # stage 3: bootstrap CIs, paired tests, README table
│   ├── run_eval.py            # generate + judge in one command
│   ├── build_corpus.py        # fetch every question's pages once, then pg_dump
│   ├── corpus.py              # restore and verify a frozen corpus
│   ├── timing.py              # seconds per stage, latency p50/p90, across runs
│   ├── reranker_bench.py      # reranker speed and quality: CPU vs GPU, bge vs MiniLM
│   ├── retrieval_eval.py      # retrieval alone: pooled rankings, labels, recall@5 / nDCG@5
│   ├── dependency_eval.py     # dependency passing: retrieval gain and the placebo split
│   ├── api_latency.py         # latency and time to first event through the API
│   ├── routing.py             # writer models compared: paired tests, Pareto front, cost chart
│   ├── verify_replay.py       # the claim verifier run on a saved run's answers, offline
│   ├── verify_eval.py         # each run against its replay: what verification changes
│   ├── effort.py              # ways of choosing the effort, scored from one run of each
│   ├── iterations.py          # the research loop: one run split by round, each round judged
│   ├── injection_eval.py      # prompt-injection suite: attacks in host pages, canaries scored by code
│   ├── injection/             # the attacks and host pages
│   ├── runs/                  # raw run outputs (gitignored)
│   └── results/               # judged results of benchmark v1; routing/, verify/, dependency_passing/,
│                              # iterations/ (the research loop), effort/ (one search or full),
│                              # injection/ (attack success), guard/ (defences' quality cost);
│                              # legacy/ holds the old ones
│
├── corpus/                    # frozen corpus manifests + saved plans (dumps on request)
│
├── app/
│   ├── streamlit_app.py       # ask via the API with live progress; benchmark; time and cost
│   ├── mcp_server.py          # MCP tools for Claude Code etc.: research, search_memory, get_sources, list_documents
│   └── api_client.py          # API clients (sync, async): SSE parsing, reconnect with Last-Event-ID
│
├── tests/
│   ├── fakes.py               # offline stand-ins: LLM, embedder, memory store
│   ├── test_chunker*.py       # chunk size bound (also with the real tokenizer)
│   ├── test_worker_store.py   # whole pages stored, duplicates skipped
│   ├── test_retrieval.py      # Reciprocal Rank Fusion, hybrid strategy
│   ├── test_claims.py         # sentence splitting, citation markers
│   ├── test_verifier.py       # what the verifier confirms, adds and leaves; GPU memory fallbacks
│   ├── test_guard.py          # which sentences strip removes and keeps; link filter; passage tags
│   ├── test_documents.py      # reading files; documents never reach a web query
│   ├── test_injection_eval.py # canary scoring, Wilson, McNemar, the results table
│   ├── test_injection_gate.py # CI gate: the suite with the echo writer, against the recorded run
│   ├── test_judge.py          # judge metrics with a scripted judge
│   ├── test_compare.py        # bootstrap, Wilcoxon, Holm on known data
│   ├── test_corpus.py         # corpus build, manifest checks, frozen runs
│   └── integration/           # migrations, store, frozen mode, dump/restore on pgvector
│
├── docs/adr/                  # architecture decision records (index: docs/adr/README.md)
├── docs/report.md             # technical report: the story behind the results
├── docs/deploy.md             # running it yourself: compose, a server, public-demo limits
├── docs/record_demo.py        # records docs/demo.gif from a real run in the UI
├── docs/mcp.md                # the MCP server: setup for Claude Code, Claude Desktop, Cursor
├── Makefile                   # check, tests, db, corpus, eval, reproduce, api
└── .github/workflows/
    ├── ci.yml                 # lint, unit and integration tests on every push and PR
    └── docker.yml             # build the image on PRs; push it to GHCR on version tags
```

### What the most important files do

- **`src/config.py`** — every setting lives here so experiments are repeatable:
  which model to use, chunk size, how many chunks to retrieve, the per-query
  budget, etc.
- **`src/orchestrator.py`** — ties everything together. Runs the planner, then
  the workers (in dependency order), then the synthesizer, reporting progress
  events as it goes.
- **`src/api/`** — the agent as a service: a question becomes a background
  job, stored in Postgres, whose progress streams as server-sent events
  ([ADR 0005](docs/adr/0005-api-and-jobs.md)).
- **`src/memory/retrieval.py`** — the heart of the benchmark. It implements the
  three strategies you can switch between:
  - `dense_only`: vector search only.
  - `hybrid`: vector search + keyword search, fused with Reciprocal Rank Fusion.
  - `rerank`: hybrid, then a cross-encoder re-scores the shortlist.
- **`src/models/llm.py`** — one client for every model, local or cloud, so the
  rest of the code doesn't care which model is used. JSON replies come from
  each API's structured output, constrained to a Pydantic model's schema, not
  dug out of free text ([ADR 0004](docs/adr/0004-provider-adapters.md)).
- **`evals/generate.py`, `evals/judge.py`, `evals/compare.py`** — the measuring
  stick: run the agent once, judge the saved outputs, compare strategies with
  confidence intervals.

---

## Tech stack

| Layer            | Choice                                              |
|------------------|-----------------------------------------------------|
| Language         | Python 3.11+, `asyncio`                             |
| LLM (agent)      | `qwen2.5:7b` via **Ollama** (local, free)           |
| LLM (alternatives)| Gemini, Claude (API or Claude Code), any OpenAI-compatible server; a model per role ([ADR 0004](docs/adr/0004-provider-adapters.md)) |
| LLM (judge)      | Claude Haiku 5.5 via Claude Code or the `anthropic` SDK; any Ollama model for a free local judge |
| Embeddings       | `BAAI/bge-small-en-v1.5` (sentence-transformers, local, 384-dim, 512-token window) |
| Reranker         | `bge-reranker-base` cross-encoder (local)           |
| Vector store     | **pgvector** on Postgres                            |
| Web tools        | Tavily, Wikipedia API, arXiv API, httpx + BeautifulSoup, Jina Reader |
| Your documents   | `pypdf` (BSD) for PDFs, page by page; Markdown and text as UTF-8 ([ADR 0010](docs/adr/0010-own-documents.md)) |
| Evaluation       | custom LLM-as-judge + deterministic citation check  |
| API              | **FastAPI**, server-sent events, jobs in Postgres, slowapi rate limits |
| UI               | Streamlit, as a client of the API                   |
| Agent interface  | **MCP** server (official Python SDK, stdio), as a client of the API ([ADR 0006](docs/adr/0006-mcp-server.md)) |
| Deployment       | Docker (one image, compose for db + api + ui), published to GHCR ([docs/deploy.md](docs/deploy.md)) |

---

## How to run it

**The quickest way: Docker.** With Docker and an Ollama on this machine (or a
cloud model's key in `.env`):
```bash
cp .env.example .env           # add TAVILY_API_KEY, and a model if not Ollama
docker compose up --build      # db, api and ui; then open http://localhost:8501
```
On Linux, Ollama has to listen beyond localhost for the containers to reach it
(`OLLAMA_HOST=0.0.0.0`), or run it in a container too (see the comments in
`docker-compose.yml`). To skip the build, use the published image
([docs/deploy.md](docs/deploy.md#on-one-machine)). The image uses the CPU for
the embedder; everything below runs the code directly, with the GPU.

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
Every model is named `<provider>/<model>`, with the provider one of `ollama`,
`gemini`, `anthropic`, `claude-code` or `openai` (any OpenAI-compatible
server). Each role can use its own model, so a small local model can plan and
grade while a stronger one writes:
```
PLANNER_MODEL=ollama/qwen2.5:7b
GRADER_MODEL=ollama/qwen2.5:7b
SYNTH_MODEL=claude-code/claude-haiku-5-5   # writes the report
JUDGE_MODEL=claude-code/claude-haiku-5-5   # default judge for evals.judge
```
A role left empty uses `--provider` (else `PRIMARY_PROVIDER`) and that
provider's default model. Each run's manifest records the model of every role.

**3. Start the database** (Postgres + pgvector, one command):
```bash
docker compose up -d db
```

**4. Install a local model** (only needed for the local/free path):
```bash
ollama pull qwen2.5:7b
```

**5. Try a single question** (the strategy is optional; `hybrid` is the
default, set by `DEFAULT_STRATEGY`):
```bash
python -m src.orchestrator "What is Reciprocal Rank Fusion?"
python -m src.orchestrator "What is Reciprocal Rank Fusion?" closed_book
```
Or run the agent as a service and watch a question's progress as it happens:
```bash
make api                                   # http://localhost:8000, docs at /docs
curl -s -X POST localhost:8000/research -H 'content-type: application/json' \
     -d '{"question": "What is Reciprocal Rank Fusion?"}'      # -> {"id": "<job id>", ...}
curl -N localhost:8000/research/<job id>/stream                # events as they happen
curl -s localhost:8000/research/<job id>                       # status, timings, report
```
The stream sends `plan_ready`, a `worker_done` per sub-question,
`synthesis_started`, then `report_ready` (or `error`), and resumes from
`Last-Event-ID` after a dropped connection. With `MAX_ITERATIONS` above 1, each
further round sends `gaps_found`, then its own `worker_done` events and
`synthesis_started`. Jobs run one at a time by default
(one GPU); each client IP may ask 5 questions a minute and 50 a day, of at most
500 characters (`API_*` settings in `.env.example`).

To research your own files, upload them and give the question a scope:
`web` (the default), `docs` (the files only, no web at all) or `both`.
`worker_done` events say how many passages came from each.
```bash
curl -T report.pdf localhost:8000/documents/report.pdf      # PDF, .md or .txt, up to 20 MB
curl -s localhost:8000/documents                             # what's uploaded
curl -s -X POST localhost:8000/research -H 'content-type: application/json' \
     -d '{"question": "What does the report recommend?", "scope": "docs"}'
curl -s -X DELETE localhost:8000/documents/report.pdf
```

With the API running, Claude Code (or Claude Desktop, Cursor) can call the
agent as an MCP tool ([docs/mcp.md](docs/mcp.md)):
```bash
uv sync --extra mcp
claude mcp add deep-research -- uv run --directory "$PWD" python -m app.mcp_server
```

**6. Run the full benchmark** on the frozen corpus. The corpus dump
(`corpus_v1.dump`) is available on request; its manifest and saved plans are in
`corpus/` and on the GitHub Release. With the dump in `corpus/`:
```bash
make reproduce        # restore the corpus, 3 runs of all four strategies, compare
```
or step by step. Each strategy is generated (agent runs, slow) and then judged.
A run needs a clean git tree, so its manifest's commit hash describes the code
that ran.
```bash
make corpus-restore                    # load and check corpus v1
make eval STRATEGY=closed_book         # no retrieval: the baseline
make eval STRATEGY=dense_only
make eval STRATEGY=hybrid
make eval STRATEGY=rerank
python -m evals.compare                # tables with CIs; repeated runs pooled
```
`python -m evals.compare --write-readme` puts the tables into this README.
`make eval` and `make reproduce` judge with Claude Haiku through Claude Code,
like the benchmark; add `JUDGE=ollama/qwen2.5:7b` for a free local judge, whose
scores can't be compared with the table above.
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

**7. Optional — open the UI** (with the API running, `make api`):
```bash
streamlit run app/streamlit_app.py
```
"Ask a question" sends the question to the API (`API_URL`) and draws the plan
as a diagram that fills in as the agent works: the sub-questions in the waves
they run in, arrows for what each one needs, each box's passages and time
([app/plan_graph.py](app/plan_graph.py)). Then the report, its sources and the
seconds each stage took. "Time and cost" compares saved runs stage by stage.

**8. Optional — see where the time goes.** Each question is one OpenTelemetry
trace, with a span per stage: plan, search, scrape, chunk, embed, store,
retrieve, rerank, grade and synthesize. Every row `evals.generate` writes holds
the seconds per stage and the trace id. A stage's time is wall-clock: workers
run in parallel, so overlapping spans count once. To compare runs:
```bash
python -m evals.timing <run_id> [<run_id> ...]   # median and mean per stage, p50/p90
```
To look at the traces themselves, install the `obs` extra (`uv sync --extra obs`)
and set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (spans go to Langfuse's
OTLP endpoint), or `OTEL_EXPORTER_OTLP_ENDPOINT` for any OpenTelemetry collector.
Without them nothing leaves the machine.

**9. Optional — dependency passing.** Set `DEPENDENCY_PASSING=true` in `.env`
and a dependent sub-question's first search uses what its prerequisites found.
Runs made with it are their own arm (`hybrid+deps` in the run id, `hybrid +deps`
in the tables):
```bash
python -m evals.dependency_eval report <run_id> ... --results <result> ...
```

### Development

```bash
make check             # ruff lint + format check + unit tests (what CI runs)
make test-integration  # tests against real Postgres + pgvector (docker compose up -d db first)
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
applied automatically at startup. Design decisions are recorded in
[docs/adr/](docs/adr/README.md); [CHANGELOG.md](CHANGELOG.md) lists each version.
