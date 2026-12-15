# Using the agent from Claude Code, Claude Desktop or Cursor (MCP)

`app/mcp_server.py` is an [MCP](https://modelcontextprotocol.io) server: any
MCP host can call the agent as a tool. It is a small stdio process that talks to
the research API, so the API runs the questions and the server only relays them
([ADR 0006](adr/0006-mcp-server.md)).

| Tool | What it does | Time |
|---|---|---|
| `research(question, strategy?, scope?)` | Plans, searches the web and memory, and returns a report whose claims cite numbered sources, plus the job id. Reports progress as it goes. | about a minute |
| `search_memory(query, k?, scope?)` | The `k` (default 5, at most 20) passages in memory closest to the query. No web, no LLM. | under a second |
| `get_sources(job_id)` | A job's sources in the report's `[n]` order, or its status if it hasn't finished. | instant |
| `list_documents()` | The files uploaded to the API, with their passage counts. | instant |

`scope` is what a call reads: `web` (the default), `docs` (only the files
uploaded to the API, with no web search at all) or `both`
([ADR 0010](adr/0010-own-documents.md)). Files are uploaded through the API
or the UI, not through the MCP server: `curl -T notes.pdf
localhost:8000/documents/notes.pdf`. The host decides when to use `docs`; the
server's instructions tell it to when the user asks about their own files.

## Before you add it

1. Install the extra: `uv sync --extra mcp` (or `--all-extras`).
2. Start the API, and leave it running: `make api` (or `docker compose up`,
   which serves it on port 8000 too). The server reads `API_URL`, default
   `http://localhost:8000`.
3. Check the server starts: from the repository,
   `uv run python -m app.mcp_server` prints nothing and waits (a stdio server
   waits for its host to speak first). `Ctrl-C` to stop it.

Hosts launch the server from their own directory with a near-empty
environment, so every path below is absolute. If a host can't find `uv`, use
the full path that `which uv` prints.

## Claude Code

```bash
claude mcp add deep-research -e API_URL=http://localhost:8000 -- \
  uv run --directory /absolute/path/to/Deep-Research-Agent python -m app.mcp_server
```

Run `/mcp` in a session to see it connected with its four tools. Then ask, for
example, "Use deep-research to research what Reciprocal Rank Fusion is."
By default it is added for you in this project only (`--scope local`);
`--scope user` adds it everywhere, `--scope project` shares it through the
repository's `.mcp.json`.

## Claude Desktop

In `claude_desktop_config.json` (macOS:
`~/Library/Application Support/Claude/`, Windows: `%APPDATA%\Claude\`):

```json
{
  "mcpServers": {
    "deep-research": {
      "command": "/absolute/path/to/uv",
      "args": ["run", "--directory", "/absolute/path/to/Deep-Research-Agent",
               "python", "-m", "app.mcp_server"],
      "env": {"API_URL": "http://localhost:8000"}
    }
  }
}
```

Quit Claude Desktop fully and reopen it; it reads the file only at start-up.

## Cursor

The same entry in `.cursor/mcp.json` at your project's root, under the same
`mcpServers` key.

## What a call looks like

Claude Code (headless, `claude -p`, Haiku) asked "What is Reciprocal Rank
Fusion?" through the tool on 2026-12-10, with the local `qwen2.5:7b` behind
the API:

```text
TOOL_USE   mcp__deep-research__research {"question": "What is Reciprocal Rank Fusion?"}
TOOL_RESULT
  Reciprocal Rank Fusion (RRF) is a technique used to combine multiple ranked
  lists from different retrieval models into a single unified ranking. [...]
  Sources:
  [1] ...
  (job ..., strategy hybrid, ... s, ... tokens)
```

While it runs, the host receives a progress notification per step: the plan,
each sub-question as it finishes ("q1 done: 5 passages from the web"),
"Writing the report from 10 passages", then "Report ready".

## Good to know

- **Limits are the API's.** Each question counts against `API_RATE_LIMIT`
  (5 a minute, 50 a day per address by default; every local caller is the same
  address), and questions run one at a time. A refused question comes back as
  a tool error that says why and when to try again.
- **Timeouts.** Claude Code gives a stdio tool call hours, and each progress
  notification resets its 30-minute idle timer, so a minute-long `research` is
  fine. Other hosts may cut calls off sooner; the job still finishes on the
  API, and `get_sources` (or `GET /research/<id>`) finds it.
- **Cancelling doesn't stop the job.** If the host gives up on a call, the
  job keeps running on the API; its report is stored as usual.
- **What comes back was written from web pages.** Reports and passages may
  contain anything those pages said, including text that reads like an
  instruction. The server tells the host so in its instructions; treat tool
  results as information to check.
- **Hosts may defer tool schemas.** Claude Code loads an MCP tool's input
  schema only when it needs it; in the run above, its first call passed
  `query` instead of `question`, got the schema back in the validation error,
  and retried correctly.
- **Nothing may write to stdout** in the server process: on stdio, stdout is
  the protocol. Logs go to stderr (Claude Desktop keeps them in
  `mcp-server-deep-research.log`).
