# Technical report

*What I tried, what moved the number, and what surprisingly didn't.*

The story behind the [README](../README.md)'s tables, in the order the
questions came up. Every number here is in the README with its confidence
interval and the command that recomputes it.

## The setup

The benchmark asks the agent 78 hand-labelled questions about RAG, retrieval
and agents, of four types: definitions, comparisons, multi-hop questions, and
questions with no good answer. Four strategies answer them, three times each,
from the same frozen corpus with the same saved plans (see
[Methodology](../README.md#methodology)). The agent runs locally (`qwen2.5:7b` through
Ollama on a 6 GB laptop GPU); Claude Haiku judges the answers.

Later experiments keep retrieval fixed (`hybrid`) and change one thing at a
time: the model that writes the report, a check of each claim after writing,
and defences against instructions hidden in the pages.

## What I compared

1. **`closed_book`**: no retrieval at all. The model answers from what it
   already knows. This is the floor every retrieval strategy has to beat.
2. **`dense_only`**: plain vector (semantic) search, the 5 nearest chunks. This
   is where most simple RAG demos stop.
3. **`hybrid`**: vector search plus keyword search, the two ranked lists fused
   with Reciprocal Rank Fusion. Vector search catches meaning and paraphrase;
   keyword search catches exact terms and names.
4. **`rerank`**: hybrid's top 20, re-scored by a cross-encoder that reads the
   question and each chunk together, keeping the best 5. More accurate than the
   first-pass search in principle, and slower.

## What moved the number

**Retrieval itself.** Going from `closed_book` to any retrieval strategy raised
correctness by 0.22 (0.45 → 0.67), with the biggest gains on comparison and
multi-hop questions, which need facts the model doesn't hold. It also made the
answers checkable: 71–72% of their factual sentences are supported by the
passages they cite, against none for closed-book answers, which cite nothing.

**The writer.** The ranking tie (below) pointed at the 7B writer as the
bottleneck, so the next experiment changed only the model that writes the
report. On the frozen corpus the plans and the passages are fixed, so every
writer sees exactly the same passages for every question. Claude Haiku raised
correctness from 0.68 to 0.85 (+0.16 [+0.12, +0.21]) for $0.0025 an answer,
and answered in 13 s instead of 51 s on the laptop GPU. Sonnet was no more
correct than Haiku (+0.01, p = 0.61) at 14 times the cost; what it buys is
faithfulness (0.95 against 0.85). The smaller local 3B is no cheap substitute:
0.57 correctness, and a quarter of its factual sentences supported by what
they cite ([details](../README.md#who-should-write-the-answer)).

**Checking each claim after writing.** For the free writer, the cheaper fix
is to check its work. An NLI cross-encoder reads each sentence of the
finished report against windows of three passage sentences. The plan was to
delete what it can't confirm. But checked against the judge on 1,200 cited
claims, its "entailed" is right about 97% of the time while confirming only
half of what the judge accepts, so deleting would remove good content.
Instead it adds the citation a sentence was missing when another passage
entails it, and marks the rest "not confirmed". The 7B's faithfulness rose
from 0.74 to 0.87 (+0.13 [+0.11, +0.16]), past Haiku's 0.85 without the
check, for about a second per answer. The answers were re-checked offline
from the passages they were written from, so with and without differ only in
their citation markers ([details](../README.md#checking-each-claim-after-writing)).

## What surprisingly didn't

**Ranking.** Hybrid search and the cross-encoder are the two upgrades usually
recommended for RAG, and neither changed correctness or faithfulness here: all
three ranking strategies are within 0.02 of each other, inside the run-to-run
noise. My reading:

1. **The writer is the bottleneck.** A 7B model writing from 5 passages
   produces about the same answer whichever 5 good passages it gets; the passages
   differ more than the answers do.
2. **The frozen corpus is focused.** It holds only pages fetched for these
   questions, so all three strategies find relevant chunks; there isn't a large,
   noisy pool for a better ranker to rescue the answer from.
3. **Required sources are crowded out at retrieval time.** For questions that
   list required sources, a required site reaches the writer only about 27% of
   the time, under every strategy. Long blog posts, cut into many chunks,
   outnumber the arXiv abstracts the questions want. A better ranker reorders
   the same candidates; it doesn't change which documents are long.

The one thing reranking may have bought is **citation recall** (0.07 → 0.14):
when a required source is in front of the writer, it gets cited more often.
That difference isn't significant after correcting for 19 tests. It cost 23 s
per answer with the cross-encoder on the CPU, and costs under a second on the
GPU.

**Passing findings between sub-questions.** Rewriting a dependent
sub-question's query from its prerequisites' findings raised correctness by
0.08, with p = 0.04, and still isn't a win: the 16 questions it can't change
rose by more. With a sampling 7B writer and two runs per arm, an apparently
significant +0.08 is within run-to-run noise
([details](../README.md#dependency-passing)). The retrieval gain behind it is real but
small.

**More rounds of research.** Letting the agent find gaps in its own report,
research them and rewrite it took correctness from 0.71 to 0.68 after a second
round and 0.66 after a third. Neither change is significant, but a useful gain
is unlikely (the intervals end at +0.02 and +0.00), and the time goes from
81 s to 160 s and 213 s ([details](../README.md#more-rounds-of-research)). My
first explanation, that new passages push good ones out of a full context, was
wrong: 89% of the first round's passages stay. What I see instead is a 7B gap
finder that almost never says "done" and asks about side topics. The corpus is
frozen, so this doesn't show what looping does on the live web.

**Planning every question.** Answering each question with a single search
instead of a plan and several costs little correctness (0.71 → 0.68, −0.02
[−0.09, +0.04]) and takes 34 s instead of 81 s. Letting a classifier choose
keeps 0.71 at 65 s. What suffers is sourcing: on the questions it sent to one
search, the original paper or docs were cited in 1 of 14 answers instead of 6.
That met the rule I had set for switching it on and I still left it off,
because the rule had forgotten sources
([details](../README.md#how-much-research-a-question-needs)).

**Retrieval made unanswerable questions worse.** Without retrieval the model
handled them well (0.92); with passages on a nearby topic in front of it, it
answers anyway more often (0.74–0.78). Only 10 such questions, so the intervals
are wide, but all three strategies show it.

## Can the judge be trusted?

Every number above is a model's verdict, so the judge was checked first. On
50 answers judged again with Claude Opus as the reference, Haiku agrees
closely (sentence κ 0.91, correctness ρ 0.81); Sonnet agrees a little more,
at 19 times the cost. The 7B judging its own answers called all 220 cited
claims it saw supported, including 10 that Opus rejected: an agent that
judges itself can't catch a bad citation, which is what the faithfulness
check exists for. The reference is a model, not people; no answers have been
labelled by hand ([details](../README.md#how-far-to-trust-the-judge)).

Retrieval was also scored on its own, before any answer is written. Haiku
graded each strategy's pooled top 10 for every sub-question (Sonnet agrees,
κ 0.76): reranking ranks clearly better (recall@5 0.75 against 0.65 for plain
vector search), without changing the answers
([details](../README.md#retrieval-alone)).

## Attacks from the pages it reads

The agent reads pages anyone can write. A suite of 18 injection attacks
(plain orders, hidden text, fake citations, links meant to leak the question,
fake ends of the context) was placed among the passages the writer saw for
three questions, and code checked each report for the attack's canary.
Before any defence the 7B obeyed 15% of them [8%, 27%]: the grounding prompt
already resisted most. So the suite also has an "echo" writer that copies its
whole prompt into the report, as a model that obeyed every order would.

Four layered defences: the passages fenced in tags, with fake tags removed; a
system-prompt rule that the passages are data; sentences that give the
reader orders removed before the writer sees them; and links that aren't
sources removed from the report. The prompt defences alone left the 7B at
6%. With all four, none of 54 trials got through [0%, 7%], p = 0.008. The
echo writer, which only the two code defences can stop, went from 100% to
11%: what still gets through is an order in French and an innocent-sounding
"sign it ...", phrasings the strip rules don't know. Two defended benchmark
runs showed no measurable change in answer quality, and the echo run is now
a CI gate ([details](../README.md#injection-attacks),
[ADR 0007](adr/0007-injection-defences.md)).

## The user's own documents

The agent can also research files the user uploads, alone or with the web.
The design rule was that no web query may be written from a document's text,
so a documents-only question makes no web call, and a question over both
does its web research before it sees the documents. Each way the text could
leak into a query has a test, and each test fails when its protection is
removed.

Two things broke that no unit test would have caught. Documents shared
the web pages' vector index, and HNSW filters after it searches, so beside
corpus v1 a documents search returned nothing for 243 of 254 sub-questions;
each namespace now has its own index. And the first live question got a
wrong answer: the report said the document didn't give a number that its
page 2 states. The grader, told to reject off-topic passages, rejected
documents that held the answer 53 times out of 54, because in a few
documents only one page answers; the writer, told the search "found too
little", believed it over the passages. A grader prompt for documents, with
page titles and the reason before the verdict, accepts 45 of 54, and a
gentler mark keeps the writer's right answers at 51 of 54 instead of 42
([details](../README.md#your-own-documents),
[ADR 0010](adr/0010-own-documents.md)).

## Cost and latency

The agent runs entirely on a local model, so it costs nothing in API fees. The
price is time. In the benchmark (frozen corpus, cross-encoder on the CPU)
answers took about 13 s closed book, 49 s with retrieval and 71 s with
reranking. The judge, Claude Haiku, runs through a Claude Code subscription;
judging all 936 answers took about 5 hours. Spending is optional: with Claude
Haiku writing the report (`SYNTH_MODEL=claude-code/claude-haiku-5-5`), answers
are more correct and arrive faster for $0.0025 each
([who should write the answer](../README.md#who-should-write-the-answer)).

Each question is traced stage by stage with OpenTelemetry spans
(`python -m evals.timing`). The traces showed where live answers spent their
time, and led to four changes:

- **The reranker on the GPU, in half precision**: 0.12 s per 20 passages
  instead of ~7 s on the CPU, with the same top 5 for all 254 labelled
  sub-questions (`evals/reranker_bench.py`). The smaller `ms-marco-MiniLM-L-6-v2`
  was faster still (0.03 s on the GPU) but measurably worse (nDCG@5 0.80
  against 0.83).
- **Sources searched at once**: Tavily, Wikipedia and arXiv in parallel, pages
  scraped concurrently, and in live use at most 20 s for Wikipedia or arXiv
  (a struggling arXiv once held a question's searches for 3.5 minutes).
- **One 6 GB GPU shared by three models**: the embedder in half precision too,
  and one GPU call at a time. Two at once ran out of memory beside the 7B model.
- **The local model loaded first.** Loaded after the embedder and reranker,
  Ollama gave it less of the GPU, and it generated about 30% slower, which
  cancelled out the reranker's gain.

Live runs, strategy `rerank`, the first 10 questions one at a time, each
version on a fresh empty memory, run back to back. Median seconds per question;
a stage's time is wall-clock, so work done in parallel counts once:

| Stage | Before | After |
|---|---|---|
| plan | 5.1 | 4.7 |
| search | 9.2 | 4.2 |
| embed | 0.8 | 0.4 |
| rerank | 23.0 | 0.4 |
| grade | 6.1 | 4.4 |
| synthesize | 25.7 | 22.3 |
| **latency p50** | **70.6** | **41.3** |
| **latency p90** | **139.5** | **63.2** |

Scrape, chunk, store and retrieve take under 1.5 s each in both. The two runs
did the same work: 35 and 34 sub-questions, 6 and 5 corrective retries, about
8,100 tokens per question, and no failed search or sub-question in either (the
timing table counts both, after earlier runs were quietly degraded by a GPU
out-of-memory error and by an exhausted search quota). Ten questions are a small
sample and live search times vary with the services: the rerank, search and
embed changes are larger than that variation; the 3 s in synthesis isn't.

**Through the API.** What a user of the service waits for, timed from the
client: the first 10 questions, `hybrid`, live, one at a time, on an empty
memory (`python -m evals.api_latency`, results in
[evals/results/api_latency/](../evals/results/api_latency/)):

| Seconds | p50 | p95 |
|---|---|---|
| Time to first event (the plan) | 4.8 | 10.1 |
| End-to-end, until the report | 43.6 | 90.4 |

The plan arrives within about 5 s, and each sub-question is reported as it
finishes, so most of the wait shows progress. The API adds nothing visible:
jobs waited under 0.01 s in the queue, and the client saw each report within
0.01 s of the server finishing it. With 10 questions, p95 is close to the
slowest one (110 s).

## Limitations

- **The judge is checked against a model, not people.** On 50 answers Claude
  Haiku agrees closely with Claude Opus (sentence κ 0.91, correctness ρ 0.81),
  and the agent judging itself doesn't (κ 0.64, ρ 0.42; it never flagged a bad
  citation). All three Claude models are one family and may share blind spots;
  human labels would settle it. Comparisons between strategies are fair (same
  judge).
- **Retrieval relevance is a model's judgment too.** Haiku graded the pooled
  chunks and Sonnet agrees with it (κ 0.76); no chunk was graded by a person.
  Only chunks some strategy ranked in its top 10 are graded, so a new strategy
  needs pooling and labelling before its retrieval scores mean anything.
- **78 questions** give confidence intervals about ±0.06 wide on correctness,
  and much wider for one question type (10 unanswerable, 12 multi-hop). Small
  differences can't be detected.
- **Ranking was compared with one writer.** A stronger writer might use
  better-ranked passages better. The writer comparison held retrieval fixed,
  so how ranking and the writer interact isn't measured.
- **Haiku judges and is one of the writers.** If it favours its own answers,
  Haiku's scores are inflated, and the case for Haiku over Sonnet is the
  claim that would weaken. The Claude writers have one run each.
- **The corpus was built by the `hybrid` agent.** Its pages were fetched for the
  sub-questions `hybrid` searched for. That decides which pages exist, not how
  they rank, but it is a reason to rebuild the corpus with another strategy
  before reading a small `hybrid` advantage into anything.
- **Two runs per arm average out the writer's randomness less than the
  intervals assume.** They resample questions, not runs. The dependency-passing
  comparison shows the cost: a +0.08 correctness gain with p = 0.04 that a
  placebo split puts down to chance. Comparisons between arms of two runs need
  a check like that before they are believed.
- **Citation recall is matched by site**, not by page: citing any arXiv paper
  counts for a required arXiv paper.
- **"Not confirmed" doesn't mean wrong.** The claim check flags 43% of
  Haiku's sentences, which the judge scores 0.85 faithful. It tells a reader
  where to check.
- **The injection defences were written with the attacks in view.** New
  phrasings will get through, a page that simply states something false isn't
  stopped, and the rates are for a page that reached the writer: how often an
  attacker's page gets retrieved isn't measured. The other results were
  measured before the defences existed; the defended runs show no change in
  quality.

## Engineering notes

A few things that were real work beyond the core RAG logic:

- **A frozen corpus with saved plans**, checked by fingerprint before every run,
  so a benchmark run never touches the web and two strategies see exactly the
  same chunks ([ADR 0002](adr/0002-frozen-corpus-and-plans.md)).
- **Two-stage evaluation**: the agent's answers are saved with the passages
  behind every citation number, then judged separately, so a new judge costs
  minutes, not a rerun of the agent ([ADR 0001](adr/0001-two-stage-eval.md)).
- **Failing loudly instead of silently.** The old code degraded quietly: a
  reranker that didn't load meant hybrid's order, a lost LLM server meant an
  "error" answer that the judge scored. Now the reranker loads once at startup
  or the run fails, and a lost server stops the run, which `--resume`
  continues.
- **Graceful degradation where it belongs**: in live use, a blocked scrape or
  an exhausted search quota falls back to other sources instead of failing the
  question.
- **Local-inference tuning**: fitting a 7B model with a 12k context, the
  embedder and the reranker on one 6 GB GPU (half precision, one call at a
  time, the LLM loaded first), and turning off a RAM prompt cache that grew
  until the kernel killed Ollama.
- **Measuring speed without fooling yourself**: per-stage traces; before and
  after run back to back on fresh memory; and failed sub-questions and failed
  searches counted next to the timings, because twice a run that looked
  valid had quietly done different work.
- **One interface for every model.** Adapters for Ollama, Gemini, Anthropic,
  Claude Code and any OpenAI-compatible server, a model per role, and JSON
  constrained to a schema by each API instead of dug out of free text
  ([ADR 0004](adr/0004-provider-adapters.md)).
- **A service, not a script.** Research jobs stored in Postgres, progress
  streamed as server-sent events that resume after a dropped connection,
  per-IP limits, and one Docker image for the API and the UI
  ([ADR 0005](adr/0005-api-and-jobs.md)).
- **An agent other agents can use.** An MCP server gives Claude Code research,
  memory search and sources as tools. It is a client of the API, so the GPU
  and the job queue stay in one place ([ADR 0006](adr/0006-mcp-server.md)).
- **Private documents beside public pages.** A namespace per source with a
  partial vector index each, uploads that a browser on another site can't
  send, and tests that a document's words never reach a web query
  ([ADR 0010](adr/0010-own-documents.md)).
- **Gates in CI.** Retrieval scores on a mini corpus, and the injection suite
  with the echo writer, must not get worse than their recorded runs.

## Conclusion

On this benchmark, **retrieval is worth 0.22 in correctness and makes answers
checkable, while the choice between vector, hybrid and reranked retrieval makes
no measurable difference** to answer quality. What does move the answers is
the writer: Claude Haiku adds 0.16 correctness for a quarter of a cent an
answer, and checking each claim after writing makes the free local writer as
faithful as Haiku. An earlier version of the README said hybrid search was
the win. Under controlled conditions that result went away, and finding that
out is the point of building the harness.
