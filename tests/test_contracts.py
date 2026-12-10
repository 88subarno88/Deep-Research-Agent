"""
Contract tests: each adapter against a real (or documented) API exchange.

tests/fixtures/providers/ holds one structured grader call per provider. The
Ollama, OpenAI-compatible (Ollama's /v1) and Claude Code ones were recorded
from live calls; Gemini and Anthropic ones are written from their API
references, as each file's "source" says. respx (for the Anthropic SDK,
httpx2's MockTransport) serves the replies, so no test touches the network.

A recorded request is what the provider was seen to accept. If an adapter
starts sending something else (a changed schema, a moved field), the test
fails, and the fixture should be recorded again against the live API.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import anthropic
import httpx
import httpx2
import pytest
import respx

from src.agents.worker import GraderVerdict
from src.config import settings
from src.models.llm import LLMClient
from src.models.providers.gemini import GEMINI_URL
from src.models.schema import strict_schema
from src.observability import CostTracker

FIXTURES = Path(__file__).parent / "fixtures" / "providers"


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def chat_inputs(request: dict) -> tuple[str, str]:
    """(prompt, system) from a recorded chat request."""
    by_role = {m["role"]: m["content"] for m in request["messages"]}
    return by_role["user"], by_role["system"]


async def grade(spec: str, prompt: str, system: str) -> tuple[GraderVerdict, CostTracker]:
    cost = CostTracker(max_tokens=None)
    llm = LLMClient.from_spec(spec)
    try:
        verdict = await llm.generate_structured(prompt, GraderVerdict, system=system, cost=cost)
    finally:
        await llm.aclose()
    return verdict, cost


@respx.mock
async def test_ollama_native_api():
    rec = fixture("ollama")
    url = rec["url"].format(base=settings.ollama_base_url)
    route = respx.post(url).mock(return_value=httpx.Response(200, json=rec["response"]))

    prompt, system = chat_inputs(rec["request"])
    verdict, cost = await grade(f"ollama/{rec['request']['model']}", prompt, system)

    assert json.loads(route.calls.last.request.content) == rec["request"]
    assert rec["request"]["format"] == strict_schema(GraderVerdict)
    assert verdict == GraderVerdict.model_validate_json(rec["response"]["message"]["content"])
    assert cost.input_tokens == rec["response"]["prompt_eval_count"]
    assert cost.output_tokens == rec["response"]["eval_count"]
    assert cost.json_failures == 0


@respx.mock
async def test_openai_compatible_api(monkeypatch):
    rec = fixture("openai")
    base = "http://localhost:11434/v1"
    monkeypatch.setattr(settings, "openai_base_url", base)
    monkeypatch.setattr(settings, "openai_api_key", "")
    route = respx.post(rec["url"].format(base=base)).mock(
        return_value=httpx.Response(200, json=rec["response"])
    )

    prompt, system = chat_inputs(rec["request"])
    verdict, cost = await grade(f"openai/{rec['request']['model']}", prompt, system)

    sent = route.calls.last.request
    assert json.loads(sent.content) == rec["request"]
    assert rec["request"]["response_format"]["json_schema"]["strict"] is True
    assert "authorization" not in sent.headers  # no key, no header
    content = rec["response"]["choices"][0]["message"]["content"]
    assert verdict == GraderVerdict.model_validate_json(content)
    assert cost.input_tokens == rec["response"]["usage"]["prompt_tokens"]
    assert cost.output_tokens == rec["response"]["usage"]["completion_tokens"]


@respx.mock
async def test_gemini_api(monkeypatch):
    rec = fixture("gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "gemini_api_keys", "")
    route = respx.post(GEMINI_URL.format(model="gemini-2.5-flash")).mock(
        return_value=httpx.Response(200, json=rec["response"])
    )

    verdict, cost = await grade("gemini/gemini-2.5-flash", "Sub-question: ...", "You grade.")

    sent = route.calls.last.request
    body = json.loads(sent.content)
    assert sent.headers["x-goog-api-key"] == "test-key"
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["responseJsonSchema"] == strict_schema(GraderVerdict)
    assert body["systemInstruction"] == {"parts": [{"text": "You grade."}]}
    assert not verdict.sufficient and verdict.rewritten_query
    usage = rec["response"]["usageMetadata"]
    assert cost.input_tokens == usage["promptTokenCount"]
    # Thinking is billed as output, so it is counted as output.
    assert cost.output_tokens == usage["candidatesTokenCount"] + usage["thoughtsTokenCount"]


async def test_anthropic_api_through_the_sdk(monkeypatch):
    # The SDK speaks httpx2, which respx doesn't patch; its own MockTransport
    # serves the reply, and the real SDK still builds the request and parses
    # the message.
    rec = fixture("anthropic")
    monkeypatch.setattr(settings, "anthropic_effort", "medium")
    sent: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(200, json=rec["response"])

    llm = LLMClient.from_spec("anthropic/claude-haiku-5-5")
    llm.backend._sdk = anthropic.AsyncAnthropic(
        api_key="test-key",
        base_url="https://api.anthropic.com",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    cost = CostTracker(max_tokens=None)
    verdict = await llm.generate_structured(
        "Sub-question: ...", GraderVerdict, system="You grade.", cost=cost
    )
    await llm.aclose()

    (request,) = sent
    assert request.url == "https://api.anthropic.com/v1/messages"
    body = json.loads(request.content)
    assert body["output_config"] == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": strict_schema(GraderVerdict)},
    }
    assert body["system"] == "You grade." and "temperature" not in body
    assert body["messages"] == [{"role": "user", "content": "Sub-question: ..."}]
    assert verdict == GraderVerdict.model_validate_json(rec["response"]["content"][1]["text"])
    assert (cost.input_tokens, cost.output_tokens) == (190, 160)


class RecordedProcess:
    def __init__(self, stdout: dict):
        self.stdout = json.dumps(stdout).encode()
        self.returncode = 0
        self.stdin = b""

    async def communicate(self, data: bytes):
        self.stdin = data
        return self.stdout, b""


async def test_claude_code_cli(monkeypatch):
    rec = fixture("claude_code")
    monkeypatch.setattr(settings, "anthropic_effort", "medium")
    calls = []

    async def fake_exec(*args, **kwargs):
        calls.append(RecordedProcess(rec["stdout"]))
        calls[-1].args = list(args)
        return calls[-1]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    args = rec["args"]
    system = args[args.index("--system-prompt") + 1]

    verdict, cost = await grade("claude-code/claude-haiku-5-5", rec["stdin"], system)

    (proc,) = calls
    assert proc.args == args and proc.stdin.decode() == rec["stdin"]
    assert json.loads(args[args.index("--json-schema") + 1]) == strict_schema(GraderVerdict)
    # The validated object comes back as structured_output.
    assert verdict == GraderVerdict.model_validate(rec["stdout"]["structured_output"])
    # Tokens are the requested call's (`usage`). modelUsage also holds Claude
    # Code's own helper call over the same prompt (here 1,224 more input
    # tokens, under the same model), which the API wouldn't make.
    usage = rec["stdout"]["usage"]
    assert cost.input_tokens == (
        usage["input_tokens"]
        + usage["cache_read_input_tokens"]
        + usage["cache_creation_input_tokens"]
    )
    assert cost.output_tokens == usage["output_tokens"]
    everything = rec["stdout"]["modelUsage"]["claude-haiku-5-5"]
    assert everything["inputTokens"] > usage["input_tokens"]


@pytest.mark.parametrize("name", ["ollama", "openai", "gemini", "anthropic", "claude_code"])
def test_every_fixture_says_where_it_came_from(name):
    source = fixture(name)["source"]
    assert source.startswith(("recorded ", "NOT RECORDED"))
