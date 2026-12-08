# ADR 0004: Provider adapters and structured outputs

- **Status:** accepted
- **Date:** 2026-12-08
- **Step:** S9, provider layer and structured outputs

## Context

`src/models/llm.py` held every provider in one class: an `if` per provider in
`generate`, a new `httpx.AsyncClient` for every call (so a new connection every
time), Gemini's own 429 loop, and nothing for 5xx errors. Adding a provider
meant editing that class, and the agents could only use one model for every
role. JSON replies were asked for in the prompt (plus Ollama's and Gemini's
plain JSON mode) and then dug out of the text: strip a code fence, try the
outermost braces, then check the fields by hand.

The next steps need more providers (a cost-versus-quality comparison across
local and cloud models) and a model per role (a small model to plan and grade,
a stronger one to write).

## Decision

**One adapter per API, behind one interface** (`src/models/providers/`):
`ollama`, `gemini`, `anthropic`, `claude-code` and `openai` (any
OpenAI-compatible server: OpenAI, vLLM, llama.cpp, Ollama's `/v1`). An adapter
turns a `Request` into one API call and the reply into an `LLMResponse` with
token counts. `LLMClient` names a model as `<provider>/<model>` and is all the
rest of the code sees.

- **Shared clients.** Each HTTP adapter makes one `httpx.AsyncClient` on first
  use and keeps it, so connections are reused. `aclose()` releases them; the
  orchestrator and the judge call it when a run ends.
- **One retry policy.** 429 and 5xx are retried after 1, 2, 4 and 8 seconds, or
  after the server's `Retry-After` (at most a minute). Other errors aren't
  retried: a 400 or a bad key fails the same way every time. A refused
  connection isn't retried either; the server is down, and an eval run stops
  on it (`evals/generate.py`). Gemini switches API key on every attempt.
- **Exceptions.** The Anthropic adapter uses the official SDK, which keeps its
  own client and retries 429 and 5xx with backoff. The `claude-code` adapter
  runs one `claude -p` process per call, so there is nothing to share.

**Structured output from the API, not from the text.** A call that needs data
names a Pydantic model (`LLMClient.generate_structured`). Its JSON schema goes
to each API's own structured output, which constrains decoding: Ollama's
`format`, OpenAI's `response_format` (`json_schema`, strict), Gemini's
`responseJsonSchema`, Anthropic's `output_config.format`, and Claude Code's
`--json-schema`. The reply is validated into the model; one that doesn't
validate raises `StructuredOutputError` and is counted in the run's
`json_failures`. The planner (`Plan`), the grader (`GraderVerdict`) and the
judge (`CorrectnessVerdict`, `SentenceVerdict`) use it. `parse_json`, with its
fence stripping and brace hunting, and the judge's coercion of `"5"` and
`"true"`, are gone.

The schemas differ in what they accept, so `src/models/schema.py` sends the
subset all of them take: references inlined, every object closed
(`additionalProperties: false`), every property required, and no numeric or
length bounds (Anthropic rejects them; bounds are checked in code).

## Alternatives considered

- **LiteLLM.** One dependency covers a hundred providers. But it is large,
  changes often, and puts its own retry, cost and logging layers between this
  code and the APIs. Each adapter here is about 60 lines that can be read and
  explained in full, and the project needs five.
- **The official SDK for every provider.** Three more dependencies with their
  own HTTP stacks, for request bodies that are a few lines of JSON each. The
  Anthropic SDK stays because it was already used for the judge and handles
  Claude's thinking blocks and refusals.

## Consequences

- A new provider is one module and one line in `PROVIDERS`; nothing else
  changes.
- Retries are the same for every HTTP provider and tested once.
- A reply of the wrong shape can no longer happen on a provider that honours
  the schema. Measured with qwen2.5:7b on Ollama, on the same inputs both
  times (the 78 benchmark questions for the planner; the 254 sub-questions of
  `corpus/plans_v1.jsonl` with their hybrid top-5 passages for the grader):

  | | Plans (78) | Grades (254) |
  |---|---|---|
  | Before: not JSON | 0 | 0 |
  | Before: JSON of the wrong shape | 1 | 1 |
  | After: not JSON | 0 | 0 |
  | After: JSON of the wrong shape | 0 | 0 |

  Before, the bad plan had a key written as `"id:"`, so that question was
  researched as one step; the bad grade had `rewritten_query: null`, which the
  worker happened to tolerate. Plain JSON mode already gave valid JSON every
  time; the schema is what fixed the shape.
- A fenced or prose-wrapped reply now counts as a failure instead of being
  repaired: it means the provider ignored the schema, which should be seen.
- Changing a reply model changes what the model is allowed to write, so the
  judge's verdict models are part of the judging procedure, like its prompts.
- Ollama's `/v1` endpoint works through the `openai` adapter, but doesn't send
  `num_ctx`: Ollama falls back to its default context and reloads the model when
  the window changes. Use the `ollama` adapter for Ollama.
