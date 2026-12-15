# Running it yourself

There is no hosted demo; [the GIF in the README](../README.md) is a real run on
a laptop. Everything needed to run it is published: the image
(`ghcr.io/88subarno88/deep-research-agent`, built by
`.github/workflows/docker.yml` on every version tag) and `docker-compose.yml`.

## Why there is no public URL

The demo has to cost nothing, and no free host fits it:

- **Hugging Face Spaces.** Creating a Docker (or Gradio) Space needs a paid
  plan; free accounts get static Spaces, and Gradio only on ZeroGPU. And a
  Space can only open outgoing connections on ports 80, 443 and 8080, so it
  couldn't reach a hosted Postgres on 5432 anyway.
- **Free container tiers** (512 MB, such as Render's) are too small: the API
  holds about 1.1 GB, most of it torch for the embedder.
- **Free VMs** (Oracle Cloud Always Free) fit, but need a card to sign up and a
  server to keep patched.

Plans change; check the providers' current pages.

## On one machine

With Docker, and either an Ollama on the machine or a cloud model's key in
`.env`:

```bash
cp .env.example .env                  # TAVILY_API_KEY, and a model if not Ollama
docker compose up --build             # db, api and ui; UI on http://localhost:8501
```

To skip the build (about 6 minutes), use the published image under the name
compose expects:

```bash
docker pull ghcr.io/88subarno88/deep-research-agent:latest
docker tag ghcr.io/88subarno88/deep-research-agent:latest deep-research-agent:local
docker compose up --no-build
```

On Linux, Ollama listens only on 127.0.0.1, which containers can't reach: set
`OLLAMA_HOST=0.0.0.0` in its service environment, or run it in a container
(`DRA_OLLAMA_URL=http://ollama:11434 docker compose --profile ollama up`).
The image runs the embedder on the CPU.

## On a server, for other people

The same image runs anywhere that runs containers.

- **Two containers** (API and UI): `docker-compose.yml` is the template,
  `entrypoint api` and `entrypoint ui`, with `API_URL` pointing the UI at the
  API.
- **One container**: `entrypoint all` runs the API on 127.0.0.1:8000 and the UI
  on `UI_PORT`, and exits if either dies, so the platform restarts it.

**Limits for a public demo.** All are environment variables:

| Setting | Suggested | Why |
|---|---|---|
| `MAX_SUBQUESTIONS` | 3 | fewer searches and model calls per question |
| `MAX_TOKENS_PER_QUERY` | 60000 | a run stops past this |
| `API_STRATEGIES` | `closed_book,dense_only,hybrid` | no reranker: a 1 GB model, slow on a CPU |
| `API_RATE_LIMIT` | `3/minute;15/day` | per visitor |
| `API_GLOBAL_RATE_LIMIT` | `150/day` | for everyone together: caps search credits and model spend |
| `API_MAX_QUESTION_CHARS` | 300 | |
| `API_MAX_CONCURRENT_JOBS` / `API_MAX_QUEUED_JOBS` | 2 / 5 | a cloud model can take two at once |
| `API_DOCUMENTS` | `false` (the image's default) | there are no accounts: every visitor could read and delete every uploaded document |

Set a spend cap in the model provider's console as well.

**Per visitor, not per proxy.** The UI reads the visitor's address from
`X-Forwarded-For` (the rightmost public address, which the visitor can't
forge) and passes it to the API, which trusts that header only from
`FORWARDED_ALLOW_IPS` (uvicorn's default: 127.0.0.1). With `entrypoint all`
that default is right. With the API in its own container, set it to the UI's
address; never `*`.

**A hosted database.** Point `DATABASE_URL` at any Postgres with pgvector; the
API creates the extension and its tables at start-up. Use a direct connection
string, not a transaction-mode pooler: asyncpg caches prepared statements per
connection, which such a pooler can break. Databases that suspend when idle
(Neon's free plan, for example) drop connections; the API's pool closes idle
connections after a minute, so it never hands out a dropped one.

**Preload the memory (optional).** With the frozen corpus restored, questions
like the benchmark's are answered without a web search (faster, and no search
credits). corpus v1 is about 210 MB:

```bash
pg_restore --no-owner --no-privileges --dbname "$DATABASE_URL" corpus/corpus_v1.dump
```

Use a `pg_restore` whose major version is at least the dump's (16).

## Checks

- Ask a question: the plan appears within a few seconds, then each
  sub-question, then the report.
- Ask more questions than `API_RATE_LIMIT` allows: the UI says "Too many
  questions from your address; try again in N s."
- `GET /health` on the API returns 503 while the database is down.

## Recording the demo GIF

`docs/record_demo.py` drives the UI in Chrome through one real run and
captures frames; its docstring has the commands, including the `ffmpeg` line
that assembles `docs/demo.gif`.
