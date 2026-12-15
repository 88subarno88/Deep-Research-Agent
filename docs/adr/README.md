# Architecture decision records

Each record states a decision, the options weighed, and what followed from
it, including what it costs. Status is "accepted" for all of them; none has
been superseded.

| ADR | Decision | Step | Date |
|---|---|---|---|
| [0001](0001-two-stage-eval.md) | Evaluate in stages with files between them: generate (answers plus the passages behind each citation, with a manifest), judge (sentence by sentence, any judge, never re-running the agent), compare | S5 | 2026-12-07 |
| [0002](0002-frozen-corpus-and-plans.md) | Benchmark on a frozen corpus with saved plans, checked by fingerprint, so strategies differ only in how they rank the same chunks | S7 | 2026-12-07 |
| [0003](0003-embedding-model.md) | Embed with `bge-small-en-v1.5`: it reads a whole 500-token chunk, keeps 384 dimensions, and retrieves better than MiniLM | S3 | 2026-12-05 |
| [0004](0004-provider-adapters.md) | One adapter per model API behind one interface, a model per role, and JSON constrained to a schema by each API | S9 | 2026-12-08 |
| [0005](0005-api-and-jobs.md) | A FastAPI service: jobs run in-process and stored in Postgres, progress streamed as server-sent events | S14 | 2026-12-10 |
| [0006](0006-mcp-server.md) | The MCP server is a client of the research API, not a second copy of the agent | S16 | 2026-12-10 |
| [0007](0007-injection-defences.md) | Retrieved text is data: fenced passages, a prompt rule, orders stripped, and only source links kept | S19 | 2026-12-14 |
| [0008](0008-research-loop.md) | A research loop that looks for gaps in its own report, off by default: more rounds took longer and didn't improve the answers | S21 | 2026-12-15 |
| [0009](0009-research-effort.md) | A classifier that sends simple questions to one search, as an option: as correct and 20% faster, but it cites original sources less often | S22 | 2026-12-15 |
| [0010](0010-own-documents.md) | The user's own documents in a namespace with its own vector index, never used to write a web query; a grader prompt of their own | S23 | 2026-12-15 |

New records take the next number and the same headings: Context, Decision,
Consequences.
