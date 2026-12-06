# ADR 0001: A two-stage eval, judged sentence by sentence

- **Status:** accepted
- **Date:** 2026-12-07
- **Step:** S5, eval harness

## Context

The old harness (`evals/run_eval.py` before S5) ran the agent and judged each
answer in one pass, and saved only the scores and the answer text. Four problems
followed from that:

- **Re-judging meant re-running the agent.** A question takes 1–4 minutes to
  generate and seconds to judge. Trying another judge model, fixing a rubric, or
  calibrating the judge against hand labels (S10) would each cost days of agent
  runs, and the agent's output would differ every time.
- **The judge saw the wrong evidence.** Faithfulness compared the whole answer
  with the first 6,000 characters of everything the workers retrieved. The
  synthesizer had seen a different set of passages, numbered, and a citation
  `[3]` was never checked against source 3.
- **Scores were biased.** A question with no required sources got a free 1.0
  for citations (28 of 50), crashed questions were scored 0, "hallucination
  rate" was just 1 − faithfulness, and nothing said which commit or settings
  produced a number.
- **No uncertainty.** With 50 questions, a 0.03 difference in a mean is noise,
  but the table had no way to say so.

## Decision

Split the eval into three stages with files between them.

1. **Generate** (`evals/generate.py`) runs the agent and writes
   `evals/runs/<run_id>/outputs.jsonl`: the answer, and for each source number
   the exact passages the synthesizer saw behind it, plus plan, worker notes,
   cost, latency and any error. `manifest.json` records the git commit and dirty
   flag, every setting (secrets redacted), models, dataset hash and corpus size.
   It refuses a dirty tree unless `--allow-dirty`, which is recorded.
2. **Judge** (`evals/judge.py`) scores a saved run with any judge model at
   temperature 0 and writes `evals/results/<run_id>__<judge>.json`, with the
   judge's identity and token cost. It never calls the agent.
3. **Compare** (`evals/compare.py`) gives each mean a 95% bootstrap CI and tests
   strategy differences with paired bootstrap and Wilcoxon tests, Holm-corrected.

Faithfulness is judged **per sentence**. The answer is split into sentences by
code (`evals/claims.py`), not by an LLM, so the units are deterministic and hand
labels can cover exactly the same sentences. Each sentence is judged against
only the passages it cites, uncut; a prompt that wouldn't fit the judge's window
is left unjudged and counted. A factual sentence with no citation counts as
unsupported. The judge also says which cited sources support the sentence, which
gives citation precision without extra calls.

Correctness against the reference answer (rubric 1–5, mapped to 0–1) is the
headline metric. Crashed questions are counted in `error_rate`, and means are
taken over the questions that succeeded. Citation recall is averaged only over
questions that list required sources.

## Consequences

- Re-judging a 50-question run takes minutes, so S10 can calibrate the judge
  and Phase 2 can swap judges without touching the agent.
- Run outputs are large and live in `evals/runs/` (gitignored; published with
  releases). Judged results are small and committed.
- Per-sentence judging makes more judge calls (one per sentence instead of one
  per answer), traded for evidence that matches what the answer cites.
- The sentence splitter is a heuristic: abbreviations it doesn't know can split
  a sentence. Because it is deterministic, such errors are the same for every
  strategy and every judge.
- The Wilcoxon test uses a normal approximation, which is rough below about 10
  non-zero pairs; the paired bootstrap p-value is reported beside it.
- Old result files (`evals/results/legacy/`) are not in the new format and are
  not shown by the UI or `compare`.
