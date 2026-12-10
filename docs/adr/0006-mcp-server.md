# ADR 0006: The MCP server is a client of the research API

- **Status:** accepted
- **Date:** 2026-12-10
- **Step:** S16, MCP server

## Context

MCP hosts (Claude Code, Claude Desktop, Cursor) start a server as a child
process and talk to it over stdin and stdout. We want three tools: `research`
(a cited report, about a minute), `search_memory` (passages already stored)
and `get_sources` (a finished job's sources).

There were two ways to build it:

1. **The agent in the server process.** Build an orchestrator and a job runner
   in the MCP process, as the API does.
2. **A client of the API.** The server submits jobs to the running API and
   relays their events.

What decides it:

- **One GPU.** The local model, embedder and reranker share a 6 GB card, with
  no room for second copies: in S12 even two questions at once in one process
  ran out of memory (ADR 0005). Every host session would start another copy.
- **One owner for the jobs table.** At start-up the API marks unfinished jobs
  as failed (they were interrupted by its restart). With a second process
  running jobs in the same table, each one's restart would fail the other's
  live jobs; telling them apart would need an owner column and heartbeats.
- **Start-up time.** Claude Code gives a server 30 s to start (`MCP_TIMEOUT`).
  Loading torch and the models takes seconds of that, on every launch.
- **Limits in one place.** The API already enforces question length, the
  per-address rate limit and the queue.

## Decision

**A client of the API** (`app/mcp_server.py`, next to the Streamlit UI, the
other client). It uses the official MCP Python SDK (2.x, `MCPServer`) over
stdio and an async version of the UI's API client.

- `research` submits a job, follows its event stream and turns each event into
  an MCP progress notification, then returns the report with numbered sources
  and the job id.
- `search_memory` needed a new endpoint, `GET /memory/search`, which uses the
  retriever the API has already loaded.
- The server contacts nothing at start-up (it starts in under a second); a
  tool call that can't reach the API fails with what to run.
- API errors (refused question, rate limit, failed run) become tool errors
  whose message the model sees.

## Consequences

- The API has to be running: one more thing to start (`make api` or
  `docker compose up`), and the docs say so first.
- The server is tiny and has no model dependencies; the SDK is an optional
  extra (`mcp`).
- Calls from the MCP server share the API's limits with the UI. Locally every
  caller is the same address, so heavy MCP use can hit the per-address limit
  (`API_RATE_LIMIT` raises it).
- A cancelled tool call doesn't cancel its job (the API has no cancel endpoint
  yet); the report is still stored and `get_sources` finds it.
- Exposing the agent over Streamable HTTP later is the same server with
  `run("streamable-http")`, still in front of the same API.
