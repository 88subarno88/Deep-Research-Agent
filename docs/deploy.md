# Deploying the demo

The public demo is one container on a Hugging Face Space (free CPU Basic:
2 vCPU, 16 GB RAM) with a Neon Postgres (free plan, pgvector). The container
runs the API on localhost and the UI on the Space's port (`entrypoint all`);
the model is Gemini 2.5 Flash, and web search is Tavily.

```
visitor ──> HF proxy ──> UI :7860 ──> API 127.0.0.1:8000 ──> Neon Postgres
                                            ├──> Gemini (plan, grade, write)
                                            └──> Tavily, Wikipedia, arXiv
```

Plans, prices and limits change; check the providers' current pages.

## What limits the demo

Set in `deploy/hf-space/Dockerfile`:

| Setting | Demo | Why |
|---|---|---|
| `MAX_SUBQUESTIONS` | 3 | fewer searches and model calls per question |
| `MAX_TOKENS_PER_QUERY` | 60,000 | a run stops past this |
| `API_STRATEGIES` | `closed_book,dense_only,hybrid` | no reranker: a 1 GB model, slow on a CPU |
| `API_RATE_LIMIT` | 3/minute, 15/day per visitor | |
| `API_GLOBAL_RATE_LIMIT` | 150/day in all | caps Tavily credits and Gemini quota |
| `API_MAX_QUESTION_CHARS` | 300 | |
| `API_MAX_CONCURRENT_JOBS` / `API_MAX_QUEUED_JOBS` | 2 / 5 | a cloud model can take two at once |

**Per visitor, not per proxy.** The UI reads the visitor's address from
`X-Forwarded-For` (the rightmost public address, which the visitor can't
forge) and sends it to the API, which trusts that header only from
127.0.0.1 (uvicorn's `FORWARDED_ALLOW_IPS` default). Don't set
`FORWARDED_ALLOW_IPS=*` in this setup.

## One-time setup

**1. Database (Neon).** Create a project, Postgres 16, in a US region. Copy the
**direct** connection string, not the pooled one: asyncpg caches prepared
statements per connection, which a transaction-mode pooler can break, and the
API keeps at most 5 connections anyway. It looks like
`postgresql://<user>:<password>@<endpoint>.<region>.aws.neon.tech/<db>?sslmode=require`.
The API creates the pgvector extension and its tables at start-up.

Neon suspends an idle database after 5 minutes; the API's connection pool
closes idle connections after a minute, so it never hands out one Neon has
dropped. The first question after a pause waits about a second for it to wake.

**2. Preload the memory (optional, recommended).** With the frozen corpus in
memory, questions like the benchmark's are answered without a web search:
faster, and no Tavily credits. corpus v1 is about 210 MB, inside the free
plan's 1 GB.
```bash
pg_restore --no-owner --no-privileges --dbname "$NEON_DIRECT_URL" corpus/corpus_v1.dump
```
Use a `pg_restore` whose major version is at least the dump's (16).

**3. Keys.** A Gemini API key (Google AI Studio; the free tier has rate limits,
and Google may use free-tier data to improve its products) and a Tavily key.

**4. The image.** Pushing a version tag builds the image and pushes it to
`ghcr.io/88subarno88/deep-research-agent` (`.github/workflows/docker.yml`).
The first time, make the package public (GitHub → Packages →
deep-research-agent → Package settings → Change visibility), so the Space can
pull it.

**5. The Space.** On Hugging Face: New Space → Docker → Blank, hardware CPU
Basic. Then in Settings → Variables and secrets, add three **secrets**:
`DATABASE_URL` (step 1), `GEMINI_API_KEY`, `TAVILY_API_KEY`. Push the two
files in `deploy/hf-space/` to the Space's repository:
```bash
git clone https://huggingface.co/spaces/<you>/<space> hf-space
cp deploy/hf-space/Dockerfile deploy/hf-space/README.md hf-space/
cd hf-space && git add . && git commit -m "Deploy" && git push
```
The Space builds (pulls the image) and starts; the logs show the migrations
and `Uvicorn running on http://127.0.0.1:8000`.

## Checks

- Open the Space's URL on a phone and ask a question: the plan appears within
  a few seconds, then each sub-question, then the report.
- Ask a fourth question within a minute: the UI says "Too many questions from
  your address; try again in N s."
- The API isn't public in this setup. To check it, use the Space's logs.

## Updating

Push a new version tag; once the image is on GHCR, rebuild the Space (Settings
→ Factory reboot) so it starts from the new `:latest`.

## Running it elsewhere

The same image runs anywhere that runs containers. For two services (API and
UI separately), use `docker-compose.yml` as the template: `entrypoint api` and
`entrypoint ui`, with `API_URL` pointing the UI at the API, and set
`FORWARDED_ALLOW_IPS` on the API to the address of the proxy in front of it.
