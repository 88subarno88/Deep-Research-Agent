# ADR 0005: The research API and its jobs

- **Status:** accepted
- **Date:** 2026-12-10
- **Step:** S14, FastAPI service with streamed progress

## Context

The agent could only be used from the command line or from the Streamlit UI,
which imported the orchestrator and ran it inside the UI process. A question
takes 40–70 s on the local model. In that time the UI showed a spinner and
nothing else, and closing the tab lost the run. There was no way for another
program (a script, a hosted demo, an MCP server in S16) to ask a question.

What the service needs:

- **Long jobs.** A question runs for about a minute, far longer than a request
  should stay open, so it has to run in the background with a handle to poll.
- **Progress as it happens.** The run has natural steps (plan, each
  sub-question, writing), and a minute is long enough that users should see
  them.
- **One GPU.** The local model, embedder and reranker share a 6 GB card. Two
  questions at once don't finish sooner; they share the card and both take
  longer (and in S12, ran out of memory).
- **Results that outlive the process.** A client that reconnects, or comes back
  after a restart, should still get its report.

## Decision

**FastAPI, with jobs run in-process and stored in Postgres** (`src/api/`).

- `POST /research` validates the question and strategy, stores a `queued` job
  and answers `202` with its id. `GET /research/{id}` returns the job: its
  status, its seconds queued and running, and, once done, the report, the plan
  and what each sub-question found (counts, not passage text).
- **Progress events from the orchestrator.** `Orchestrator.run(query,
  on_event=...)` emits `plan_ready`, `worker_done` per sub-question,
  `synthesis_started`, then exactly one of `report_ready` or `error`. The
  orchestrator knows nothing about HTTP; the callback is the whole interface,
  and a handler that fails is logged without breaking the run.
- **Server-sent events.** `GET /research/{id}/stream` sends the job's events as
  SSE and ends after the terminal one. Each event is a row in `job_events`
  numbered from 1, and that number is the SSE `id`, so a client reconnecting
  with `Last-Event-ID` resumes where it stopped, and a finished job's stream can
  be replayed. A comment line every 15 s keeps proxies from closing a quiet
  stream. The terminal event is stored only after the job's result, so a client
  that sees `report_ready` can fetch the report at once.
- **A bounded runner.** Each job is an asyncio task behind a semaphore,
  `API_MAX_CONCURRENT_JOBS` at a time (default 1, for one GPU). More than
  `API_MAX_QUEUED_JOBS` waiting gets `503` with `Retry-After`. The
  orchestrator for each strategy is set up once and shared, since setup loads
  models; the default strategy's is warmed at start-up.
- **Jobs in Postgres** (migration 005: `jobs`, `job_events`), the database the
  agent already needs. On start-up, jobs a dead process left `queued` or
  `running` are marked failed, with an `error` event so their streams end. On
  shutdown, jobs in flight are cancelled and marked failed the same way.

## Alternatives considered

- **Celery or Arq with Redis.** A broker and separate workers make sense when
  work must spread over machines or survive a worker crash by being retried.
  Neither applies: the models live in the one process that has the GPU, so a
  second worker process would load a second copy of them; and a research run
  isn't safely retryable without care (it spends tokens and writes to memory).
  The broker would add a service to run and monitor while the jobs table
  already gives durability of results. Revisit when one process isn't enough:
  several GPUs, or a cloud model where more jobs at once are cheap.
- **WebSockets instead of SSE.** Progress only flows one way. SSE is plain
  HTTP: `curl -N` can read it, proxies pass it, browsers reconnect on their own
  with `Last-Event-ID`.
- **Polling only.** Simpler, but either slow to show progress or wasteful.
  The job endpoint still exists for clients that prefer it.
- **Jobs in memory.** Simpler and enough for a demo, but a restart loses every
  result and leaves clients polling ids that no longer exist.

## Consequences

- The UI is a client of the API and no longer imports the orchestrator; it can
  run on another machine.
- One process runs the jobs. A wake-up for waiting streams is in-process; a
  second API process would still serve finished jobs and replays, and would see
  another process's live events only at the 15 s keep-alive check.
- A job can't be cancelled by the client yet, and job rows are never deleted;
  both are simple to add when needed.
- A crash mid-run loses that run's work (its fetched pages stay in memory, so
  a retry is faster); the job is marked failed at the next start.
