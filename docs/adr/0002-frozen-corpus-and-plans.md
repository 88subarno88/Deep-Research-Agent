# ADR 0002: Benchmark on a frozen corpus with frozen plans

- **Status:** accepted
- **Date:** 2026-12-07
- **Step:** S7, frozen corpus

## Context

In live mode every worker searches the web and writes what it finds back into
one shared memory database. Benchmarks ran that way, and it confounded them:

- **Run order changed the corpus.** `dense_only` ran first on a small memory;
  `hybrid` and `rerank` ran later on everything the earlier runs had fetched.
  The memory-first check also skipped the web when memory already matched well,
  so later runs fetched less, and differently. Part of the legacy 0.30 → 0.47
  gain may come from run order, not retrieval.
- **The web changes.** Search results and pages differ from day to day, so a
  rerun of the same commit retrieves different text.
- **Plans changed.** The planner splits each question into sub-questions, and
  it doesn't write the same plan twice. Two strategies then researched
  different sub-questions, which is a second difference besides retrieval.

## Decision

Fetch once, then benchmark many times on a snapshot.

1. **Build** (`evals/build_corpus.py`): for each dataset question, run the
   planner and save the plan, then run each sub-question's worker in *build*
   mode into an empty database `dra_corpus_<v>`. Build mode is the live loop
   (search, fetch, grade, corrective retry) without the memory-first shortcut,
   so every sub-question fetches its own pages, including those for rewritten
   queries. Nothing is synthesized.
2. **Snapshot**: `pg_dump -Fc` to `corpus/corpus_<v>.dump`, and a manifest with
   the row counts, a fingerprint of every chunk (md5 over each chunk's id and
   text, in id order), the dump's sha256, the plans file's sha256, and the
   commit, dataset hash and settings that built it.
3. **Run** (`generate --corpus v1`): check the dataset hash against the
   manifest, check the database's counts and fingerprint, then run every
   question in *frozen* mode with its saved plan. Frozen workers retrieve from
   memory only: no web, no grader, no rewritten queries. A web call would raise
   `FetchForbidden` and end the run.
4. **Compare** refuses to put runs from different corpora in one table.

The manifest and plans are small text files and are committed. The dump holds
the fetched pages and isn't in git (see Consequences for where it goes).

## Alternatives

- **Empty the database before each strategy (TRUNCATE).** Fairer than one
  growing memory, but each run still sees different web results and plans, and
  a rerun can't reproduce a number.
- **Cache search and fetch responses** instead of the database. It would freeze
  the inputs, but chunking and embedding would run again on every benchmark, and
  a cache miss would quietly reach the live web.
- **Keep the grader and query rewriting in frozen mode.** That keeps the agent's
  corrective loop in the benchmark, but the grader's verdicts depend on the
  strategy's ranking, so strategies would retrieve with different queries.
  Freezing them makes the comparison about ranking alone. The loop still shaped
  the corpus, because the build ran it.

## Consequences

- Two runs of one strategy on one corpus retrieve the same chunk ids for every
  sub-question; only the synthesizer's sampling differs.
- Frozen runs are faster: no planner, grader or web calls, only the synthesizer.
- Frozen benchmarks measure retrieval and synthesis on a fixed corpus, not the
  live agent's searching. The live loop is exercised by the build and by
  `make eval-smoke CORPUS=`.
- Changing the embedder, chunker or page handling needs a new corpus version
  and new runs of every strategy. Old results keep naming their version.
- The corpus is built at one point in time; facts that change after it (a tool's
  new default, say) are judged against what the pages said then.
- The dump contains text from third-party web pages. Publishing it means
  redistributing that text, so check the sources' terms before attaching it to
  a public Release; the manifest and plans can be published either way. For
  `v1` the dump isn't published; it's available on request. Without it, the
  benchmark can be rerun only on a new corpus, whose numbers will differ.
