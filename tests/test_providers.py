"""Provider adapters: the shared HTTP client, retries, and each request's shape."""

from __future__ import annotations

import json

import httpx
import pytest

from src.config import settings
from src.models import providers
from src.models.llm import LLMClient
from src.models.providers import base


@pytest.fixture
def server(monkeypatch):
    """Answers every HTTP request from a script, and records requests and waits.

    Set .replies to a list of httpx.Response (or exceptions to raise), served in
    order; the last one repeats.
    """

    class Server:
        replies: list = [httpx.Response(200, json={})]
        requests: list[httpx.Request] = []
        waits: list[float] = []
        clients = 0

    def handler(request: httpx.Request) -> httpx.Response:
        Server.requests.append(request)
        reply = Server.replies[min(len(Server.requests), len(Server.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    real_client = httpx.AsyncClient

    def make_client(**kw):
        Server.clients += 1
        return real_client(transport=httpx.MockTransport(handler), **kw)

    async def no_wait(seconds):
        Server.waits.append(seconds)

    monkeypatch.setattr(httpx, "AsyncClient", make_client)
    monkeypatch.setattr(base, "_sleep", no_wait)
    return Server


def _ollama_reply(text="hi"):
    return httpx.Response(
        200, json={"message": {"content": text}, "prompt_eval_count": 5, "eval_count": 2}
    )


# ---- retries ----


async def test_rate_limits_and_server_errors_are_retried_with_backoff(server):
    server.replies = [httpx.Response(429), httpx.Response(503), _ollama_reply("done")]
    resp = await LLMClient("ollama").generate("q")
    assert resp.text == "done" and len(server.requests) == 3
    assert server.waits == list(base.RETRY_DELAYS_SEC[:2])


async def test_retry_after_is_honoured_up_to_a_minute(server):
    server.replies = [
        httpx.Response(429, headers={"retry-after": "7"}),
        httpx.Response(429, headers={"retry-after": "3600"}),
        _ollama_reply(),
    ]
    await LLMClient("ollama").generate("q")
    assert server.waits == [7.0, base.MAX_RETRY_AFTER_SEC]


async def test_retries_run_out(server):
    server.replies = [httpx.Response(500)]
    with pytest.raises(httpx.HTTPStatusError):
        await LLMClient("ollama").generate("q")
    assert len(server.requests) == len(base.RETRY_DELAYS_SEC) + 1


@pytest.mark.parametrize("status", [400, 401, 404])
async def test_client_errors_are_not_retried(server, status):
    server.replies = [httpx.Response(status)]
    with pytest.raises(httpx.HTTPStatusError):
        await LLMClient("ollama").generate("q")
    assert len(server.requests) == 1 and server.waits == []


async def test_a_refused_connection_is_not_retried(server):
    # The server is down: an eval run must stop (see evals/generate.py), not wait.
    server.replies = [httpx.ConnectError("All connection attempts failed")]
    with pytest.raises(httpx.ConnectError):
        await LLMClient("ollama").generate("q")
    assert len(server.requests) == 1


async def test_one_http_client_serves_every_call(server):
    server.replies = [_ollama_reply()]
    llm = LLMClient("ollama")
    for _ in range(3):
        await llm.generate("q")
    assert server.clients == 1
    await llm.aclose()
    await llm.generate("q")  # a closed client is replaced, not reused
    assert server.clients == 2


# ---- request shapes ----


async def test_gemini_switches_key_on_every_attempt(server, monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_keys", "key-a,key-b")
    server.replies = [
        httpx.Response(429),
        httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 1},
            },
        ),
    ]
    resp = await LLMClient("gemini", "gemini-2.5-flash").generate("q", system="sys")
    keys = [r.headers["x-goog-api-key"] for r in server.requests]
    assert keys[0] != keys[1] and set(keys) == {"key-a", "key-b"}
    assert server.requests[0].url.path.endswith("/gemini-2.5-flash:generateContent")
    assert (resp.text, resp.input_tokens, resp.output_tokens) == ("ok", 4, 1)


async def test_gemini_without_keys_says_so(server, monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_keys", "")
    with pytest.raises(RuntimeError, match="No Gemini API keys"):
        await LLMClient("gemini").generate("q")


async def test_openai_compatible_request(server, monkeypatch):
    monkeypatch.setattr(settings, "openai_base_url", "http://localhost:8000/v1/")
    monkeypatch.setattr(settings, "openai_api_key", "sk-test")
    server.replies = [
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2},
            },
        )
    ]
    resp = await LLMClient("openai", "qwen2.5-7b-instruct").generate(
        "q", system="sys", temperature=0.1, max_tokens=50
    )
    (req,) = server.requests
    assert str(req.url) == "http://localhost:8000/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-test"
    body = json.loads(req.content)
    assert body["model"] == "qwen2.5-7b-instruct" and body["max_tokens"] == 50
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
    ]
    assert (resp.text, resp.input_tokens, resp.output_tokens) == ("hello", 9, 2)
    assert resp.provider == "openai"


async def test_a_local_openai_compatible_server_needs_no_key(server, monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", "")
    server.replies = [httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})]
    await LLMClient("openai", "m").generate("q")
    assert "authorization" not in server.requests[0].headers


# ---- naming models ----


def test_model_specs():
    llm = LLMClient.from_spec("openai/meta-llama/Llama-3.1-8B-Instruct")
    assert (llm.provider, llm.model) == ("openai", "meta-llama/Llama-3.1-8B-Instruct")
    assert LLMClient.from_spec("claude-code/claude-haiku-5-5").spec == (
        "claude-code/claude-haiku-5-5"
    )
    for bad in ("qwen2.5:7b", "mistral/large", "ollama/", "/m"):
        with pytest.raises(ValueError, match="must look like"):
            providers.parse_spec(bad)


def test_openai_has_no_default_model(monkeypatch):
    monkeypatch.setattr(settings, "openai_model", "")
    with pytest.raises(ValueError, match="no default model for openai"):
        LLMClient("openai")


def test_every_provider_has_a_context_window(monkeypatch):
    monkeypatch.setattr(settings, "openai_model", "m")
    for name in providers.PROVIDERS:
        assert LLMClient(name).context_window > 0
