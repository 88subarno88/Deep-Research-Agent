# ADR 0003: Embedding model

- **Status:** accepted
- **Date:** 2026-12-05
- **Step:** S3, retrieval correctness

## Context

Chunks are 500 tokens, but the embedder, `all-MiniLM-L6-v2`, reads at most 256
tokens and silently drops the rest. About half of every chunk's text had no
effect on its vector, so a passage that answered a question in its second half
could not be found by dense search. The keyword arm and the reranker saw the
whole chunk, which hid the problem in the hybrid and rerank results.

The vector column is `vector(384)`, and the model runs on the same 6 GB laptop
GPU as the 7B chat model, so the replacement should stay small.

## Decision

Use **`BAAI/bge-small-en-v1.5`**:

- Its window is 512 tokens. Two go to `[CLS]` and `[SEP]`, so it reads 510
  tokens of text, enough for a whole 500-token chunk.
- It produces 384-dim vectors, so the schema doesn't change.
- It's about 33M parameters, the same size class as MiniLM.
- It scores clearly higher than MiniLM on the MTEB retrieval tasks.

Queries get BGE's retrieval instruction in front
(`Represent this sentence for searching relevant passages: `); passages don't.
That's how the model was trained for short-query-to-passage retrieval.

Two startup checks make this kind of mistake loud instead of silent:

1. `EmbeddingClient` refuses to start if `CHUNK_SIZE_TOKENS` is larger than the
   number of text tokens the model reads, or if its vector size doesn't match
   `EMBEDDING_DIM`.
2. The database records which model produced its vectors (`memory_meta`,
   migration 003). The orchestrator refuses to start if the configured model
   differs and memory isn't empty, because vectors from two models can't be
   compared.

## Alternatives considered

- **Keep MiniLM and cut chunks to ~220 tokens.** It fixes the truncation, but
  smaller chunks carry less context into the synthesizer, and there are twice
  as many rows to store and search.
- **`intfloat/e5-small-v2`.** Also 512 tokens and 384 dimensions, with similar
  quality. It needs `query: ` and `passage: ` prefixes on both sides, so a
  forgotten passage prefix degrades results silently. BGE only needs the query
  prefix, and works acceptably without it.
- **A larger model (`bge-base`, 768 dims).** Somewhat better retrieval, but it
  needs a schema change and roughly 3× the compute per chunk. That's worth
  measuring later with the retrieval-only eval (S11), not guessing now.

## Consequences

- Vectors made with MiniLM can't be reused. Memory has to be rebuilt; S7 builds
  the frozen benchmark corpus with this model.
- Chunk sizes have to be counted with this model's tokenizer, not a word-count
  estimate, or a chunk can still be cut off (S3, next commit).
- Changing the model again means a new corpus version and re-running every
  baseline. The `memory_meta` check makes sure that can't happen by accident.
