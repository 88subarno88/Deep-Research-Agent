# Legacy results (before the eval fixes)

These are the first benchmark runs: `qwen2.5:7b` (via Ollama) as both the agent
and the judge, on the original 50-question set. They are kept as a record, but
**their numbers should not be quoted**: an audit of the pipeline and the eval
harness found problems that bias or invalidate them.

| File | Strategy | Faithfulness | Relevance | Citation acc. | Avg latency |
|---|---|:---:|:---:|:---:|:---:|
| `v2_rag.json` | `dense_only` | 0.379 | 0.246 | 0.66 | 119 s |
| `v3_hybrid.json` | `hybrid` | 0.467 | 0.360 | 0.64 | 97 s |
| `v4_rerank.json` | `rerank` | 0.458 | 0.348 | 0.66 | 230 s |

## What's wrong with them

- **Run order confounds the comparison.** All three runs shared one database,
  and the agent writes every fetched page back into it. `dense_only` ran first
  on a small corpus; `hybrid` and `rerank` ran later on a larger one, and the
  memory-first check skips web search when memory already has good matches.
- **The synthesizer probably saw a cut-off context.** Ollama's context window
  was never set (default 4,096 tokens), while the synthesizer prompt can reach
  about 15k tokens.
- **Most answers cite nothing.** 124 of the 148 non-empty answers (84%)
  contain no citation marker at all, although the synthesizer is told to cite
  every claim (`dense_only` 45/50, `hybrid` 35/48, `rerank` 44/50). This fits
  the cut-off context above: the model may never have seen the numbered
  source list or the citation rules.
- **Half of each chunk was never embedded.** Chunks were ~500 tokens, but
  `all-MiniLM-L6-v2` reads at most 256.
- **Only the first 5,000 characters of each page were used.**
- **The judge saw only part of the context** (cut to 6,000 characters) and was
  the same model as the agent, grading its own answers.
- **Citation accuracy scored retrieved sources, not cited ones**, and gave a
  free 1.0 to the 28 of 50 questions with no required sources.
- **Crashed questions were scored 0** instead of being counted as errors
  (2 in `v3_hybrid.json`).
- **Cost was computed at Gemini prices** for a local model that costs nothing.
- **No confidence intervals.** With 50 questions, 0.467 vs 0.458 is noise.
- **`rerank` may never have reranked.** If the cross-encoder failed to load,
  the code silently kept hybrid's order. On the 6 GB GPU, next to Ollama, it
  ran out of memory when this was checked for benchmark v1, and a failed load wasn't
  cached, so every query would have retried it: that could also explain the
  2.4× latency. The files don't say which happened.

The README's old table also listed `dense_only` at 0.301 faithfulness and 0.192
relevance, which doesn't match `v2_rag.json` (0.379 and 0.246). It came from a
run whose file wasn't kept.

## File notes

- `v4_rerank.json` here was committed as `v4_test.json`. The file previously
  named `v4_rerank.json` was a crashed run (all 50 answers empty) and was deleted,
  along with `v3_test.json`, a 5-question trial run.

Benchmark v1 replaces these: the problems above fixed, 3 runs of each strategy
on a frozen corpus, a judge from another model family, and confidence
intervals. See the [main README](../../../README.md#benchmark).
