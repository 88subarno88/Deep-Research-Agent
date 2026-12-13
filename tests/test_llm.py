"""Structured replies, and token and cost accounting for every LLM call."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from src.agents.worker import Worker
from src.config import settings
from src.memory.retrieval import Retriever
from src.memory.store import Retrieved
from src.models import llm as llm_module
from src.models.llm import LLMClient, LLMResponse, StructuredOutputError, estimate_tokens
from src.models.pricing import call_cost_usd
from src.models.schema import strict_schema
from src.observability import BudgetExceeded, CostTracker
from tests.fakes import GRADE_SUFFICIENT, FakeLLM

# ---- generate_structured ----


class Verdict(BaseModel):
    ok: bool
    why: str = ""


async def test_structured_replies_are_validated_and_cost_tokens():
    cost = CostTracker()
    llm = FakeLLM({"ok": True, "why": "fine"})
    verdict = await llm.generate_structured("one two three", Verdict, cost=cost)
    assert verdict == Verdict(ok=True, why="fine")
    assert llm.calls[0]["schema"] == strict_schema(Verdict)  # sent to the provider
    assert cost.llm_calls == 1
    assert cost.input_tokens > 0 and cost.output_tokens > 0


@pytest.mark.parametrize(
    ("reply", "invalid_json"),
    [("I cannot do that.", True), ("", True), ({"ok": "maybe"}, False), ({"why": "x"}, False)],
)
async def test_unusable_replies_still_cost_tokens_and_are_counted(reply, invalid_json):
    cost = CostTracker()
    with pytest.raises(StructuredOutputError) as info:
        await FakeLLM(reply).generate_structured("prompt", Verdict, cost=cost)
    assert info.value.invalid_json is invalid_json
    assert info.value.response.text == info.value.text
    assert cost.llm_calls == 1 and cost.json_failures == 1


async def test_fenced_json_is_no_longer_dug_out():
    # Constrained decoding makes a fenced reply impossible; if one arrives the
    # provider ignored the schema, and that should show up as a failure.
    with pytest.raises(StructuredOutputError):
        await FakeLLM('```json\n{"ok": true}\n```').generate_structured("p", Verdict)


# ---- pricing ----


def _resp(provider, model, tokens_in=1_000_000, tokens_out=1_000_000):
    return LLMResponse("x", tokens_in, tokens_out, model=model, provider=provider)


def test_local_models_are_free():
    cost = CostTracker(max_tokens=None)
    cost.record_llm(_resp("ollama", "qwen2.5:7b"))
    assert cost.cost_usd == 0.0
    assert cost.unpriced_calls == 0
    assert cost.summary()["cost_usd"] == 0.0


def test_cloud_models_are_priced_per_call():
    cost = CostTracker(max_tokens=None)
    cost.record_llm(_resp("gemini", "gemini-2.5-flash"))
    cost.record_llm(_resp("ollama", "qwen2.5:7b"))
    assert cost.cost_usd == pytest.approx(0.30 + 2.50)


def test_unknown_cloud_models_are_unpriced_not_guessed():
    assert call_cost_usd("gemini", "gemini-9-ultra", 10, 10) is None
    cost = CostTracker()
    cost.record_llm(_resp("gemini", "gemini-9-ultra", 10, 10))
    assert cost.cost_usd == 0.0
    assert cost.unpriced_calls == 1


def test_budget_stops_the_run():
    cost = CostTracker(max_tokens=100)
    with pytest.raises(BudgetExceeded):
        cost.record_llm(_resp("ollama", "m", 80, 30))


def test_no_budget_for_the_judge():
    cost = CostTracker(max_tokens=None)
    cost.record_llm(_resp("ollama", "m", 10**9, 10**9))
    assert cost.total_tokens == 2 * 10**9


# ---- the worker's grader ----


def _worker(llm, store, embedder, cost):
    return Worker(store, Retriever(store, embedder), embedder, llm, cost)


CHUNKS = [Retrieved(1, "RRF fuses rankings.", "https://a.example", "A", 1.0)]


async def test_grader_tokens_are_counted(fake_store, fake_embedder):
    # Regression: the grader added 1 to llm_calls but never recorded tokens.
    cost = CostTracker()
    worker = _worker(FakeLLM(GRADE_SUFFICIENT), fake_store, fake_embedder, cost)
    assert (await worker._grade("q", CHUNKS)).sufficient is True
    assert cost.llm_calls == 1 and cost.total_tokens > 0


async def test_grader_fails_open_on_a_bad_reply(fake_store, fake_embedder):
    cost = CostTracker()
    worker = _worker(FakeLLM("garbage"), fake_store, fake_embedder, cost)
    verdict = await worker._grade("q", CHUNKS)
    assert verdict.sufficient is True and verdict.reasoning == "grader failed"
    assert cost.json_failures == 1


async def test_grader_does_not_swallow_the_budget(fake_store, fake_embedder):
    cost = CostTracker(max_tokens=1)
    worker = _worker(FakeLLM(GRADE_SUFFICIENT), fake_store, fake_embedder, cost)
    with pytest.raises(BudgetExceeded):
        await worker._grade("q", CHUNKS)


# ---- what is sent to Ollama ----


@pytest.fixture
def ollama_requests(monkeypatch):
    """Capture Ollama request bodies instead of sending them."""
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"message": {"content": '{"ok": true}'}, "prompt_eval_count": 3, "eval_count": 1},
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    return sent


async def test_every_ollama_call_sets_num_ctx(ollama_requests, monkeypatch):
    # Regression: num_ctx was never sent, so Ollama used its default of 4096
    # tokens and silently dropped the start of longer prompts.
    monkeypatch.setattr(settings, "ollama_num_ctx", 12288)
    client = LLMClient(provider="ollama")
    await client.generate("hello")
    await client.generate_structured("give json", Verdict)
    await client.generate("long report", max_tokens=2048)

    assert [b["options"]["num_ctx"] for b in ollama_requests] == [12288] * 3
    assert "num_predict" not in ollama_requests[0]["options"]
    assert ollama_requests[2]["options"]["num_predict"] == 2048
    assert client.context_window == 12288


async def test_preload_loads_the_ollama_model_with_the_same_context(ollama_requests, monkeypatch):
    # A different num_ctx would make Ollama reload the model on the first call.
    monkeypatch.setattr(settings, "ollama_num_ctx", 12288)
    await LLMClient(provider="ollama", model="qwen2.5:7b").preload()
    assert ollama_requests == [{"model": "qwen2.5:7b", "options": {"num_ctx": 12288}}]


async def test_oversized_prompts_are_flagged(ollama_requests, monkeypatch, caplog):
    monkeypatch.setattr(settings, "ollama_num_ctx", 1000)
    await LLMClient(provider="ollama").generate("word " * 2000)
    assert "may exceed num_ctx=1000" in caplog.text


def test_token_estimate_is_on_the_high_side():
    # Measured with qwen2.5 on Wikipedia text: 3.6 to 5.1 characters per token.
    # The estimate must never be lower than the real count.
    text = "x" * 3600  # 1,000 tokens at the densest measured rate
    assert estimate_tokens(text) >= 1000


async def test_an_explicit_model_is_sent_and_priced(ollama_requests):
    client = LLMClient(provider="ollama", model="llama3.1:8b")
    resp = await client.generate("hi")
    assert ollama_requests[0]["model"] == "llama3.1:8b"
    assert resp.model == "llama3.1:8b"


def test_the_configured_model_is_the_default():
    assert LLMClient(provider="ollama").model == settings.ollama_model
    assert LLMClient(provider="gemini").model == settings.gemini_model


# ---- Anthropic (Claude as an eval judge) ----


class FakeClaude:
    """Stands in for anthropic.AsyncAnthropic: records requests, returns a scripted message."""

    def __init__(self, text='{"ok": true}', stop_reason="end_turn", output_tokens=40):
        from types import SimpleNamespace as NS

        self.requests: list[dict] = []
        reply = NS(
            content=[NS(type="thinking", thinking=""), NS(type="text", text=text)],
            stop_reason=stop_reason,
            stop_details=NS(category="cyber") if stop_reason == "refusal" else None,
            usage=NS(
                input_tokens=1000,
                output_tokens=output_tokens,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=None,
            ),
        )

        async def create(**kwargs):
            self.requests.append(kwargs)
            return reply

        self.messages = NS(create=create)


def _claude(fake, model="claude-haiku-5-5") -> LLMClient:
    client = LLMClient(provider="anthropic", model=model)
    client.backend._sdk = fake
    return client


async def test_claude_request_sends_effort_and_no_temperature(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_effort", "low")
    fake = FakeClaude()
    cost = CostTracker(max_tokens=None)
    verdict = await _claude(fake).generate_structured(
        "Judge this.", Verdict, system="You judge.", temperature=0.0, cost=cost
    )

    assert verdict.ok is True
    (req,) = fake.requests
    assert req["model"] == "claude-haiku-5-5"
    assert req["system"] == "You judge."
    assert req["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": strict_schema(Verdict)},
    }
    assert "temperature" not in req  # the API rejects it
    assert req["max_tokens"] == llm_module.ANTHROPIC_DEFAULT_MAX_TOKENS
    assert req["messages"] == [{"role": "user", "content": "Judge this."}]
    # Thinking blocks are skipped; tokens (thinking included) are priced.
    assert (cost.input_tokens, cost.output_tokens) == (1000, 40)
    assert cost.cost_usd == pytest.approx((1000 * 0.10 + 40 * 0.50) / 1e6)
    assert cost.unpriced_calls == 0


async def test_a_claude_refusal_is_an_unusable_reply(caplog):
    fake = FakeClaude(text="", stop_reason="refusal")
    cost = CostTracker(max_tokens=None)
    with pytest.raises(StructuredOutputError) as info:
        await _claude(fake).generate_structured("Judge this.", Verdict, cost=cost)
    assert info.value.invalid_json
    assert cost.json_failures == 1 and cost.llm_calls == 1
    assert "declined the request (cyber)" in caplog.text


def test_claude_defaults():
    client = LLMClient(provider="anthropic")
    assert client.model == settings.anthropic_model
    assert client.context_window == llm_module.ANTHROPIC_CONTEXT_TOKENS


def test_sonnet_is_priced():
    assert call_cost_usd("anthropic", "claude-sonnet-5-5", 1_000_000, 1_000_000) == 12.0


# ---- Claude Code CLI (headless `claude -p` as an eval judge) ----


class FakeProcess:
    def __init__(self, stdout: bytes, returncode: int = 0):
        self.stdout, self.returncode = stdout, returncode
        self.stdin_data = b""

    async def communicate(self, data):
        self.stdin_data = data
        return self.stdout, b""


@pytest.fixture
def claude_cli(monkeypatch):
    """Replaces the `claude` subprocess; set .reply to the JSON it prints."""

    class CLI:
        reply: dict | bytes = {}
        returncode = 0
        calls: list[dict] = []

    async def fake_exec(*args, **kwargs):
        out = CLI.reply if isinstance(CLI.reply, bytes) else json.dumps(CLI.reply).encode()
        proc = FakeProcess(out, CLI.returncode)
        CLI.calls.append({"args": list(args), "proc": proc, **kwargs})
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("CLAUDECODE", "1")
    return CLI


def _cli_result(text, **extra):
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "stop_reason": "end_turn",
        "result": text,
        "modelUsage": {
            "claude-haiku-5-5": {
                "inputTokens": 1200,
                "cacheReadInputTokens": 0,
                "cacheCreationInputTokens": 600,
                "outputTokens": 30,
                "canonicalModel": "claude-haiku-5-5",
            }
        },
        **extra,
    }


async def test_claude_code_call_is_isolated_and_priced(claude_cli, monkeypatch):
    monkeypatch.setattr(settings, "anthropic_effort", "medium")
    claude_cli.reply = _cli_result('{"ok": true}', structured_output={"ok": True})
    cost = CostTracker(max_tokens=None)
    client = LLMClient(provider="claude-code", model="claude-haiku-5-5")
    verdict = await client.generate_structured(
        "A sentence.", Verdict, system="You grade.", temperature=0.0, cost=cost
    )

    assert verdict.ok is True
    (call,) = claude_cli.calls
    args = call["args"]
    assert args[:2] == ["claude", "-p"]
    flag = lambda name: args[args.index(name) + 1]  # noqa: E731
    assert flag("--model") == "claude-haiku-5-5"
    assert flag("--system-prompt") == "You grade."
    assert flag("--tools") == "" and flag("--setting-sources") == ""
    assert flag("--effort") == "medium" and flag("--output-format") == "json"
    assert "--strict-mcp-config" in args and "--no-session-persistence" in args
    assert "--temperature" not in args
    assert json.loads(flag("--json-schema")) == strict_schema(Verdict)
    # The prompt goes in on stdin, from an empty directory, outside the parent session.
    assert call["proc"].stdin_data.decode().startswith("A sentence.")
    assert "CLAUDECODE" not in call["env"]
    assert not any(Path(call["cwd"]).iterdir())
    assert (cost.input_tokens, cost.output_tokens) == (1800, 30)
    assert cost.cost_usd == pytest.approx((1800 * 0.10 + 30 * 0.50) / 1e6)


async def test_claude_codes_helper_calls_are_not_counted(claude_cli):
    # What `claude -p` reported for one synthesis call: Sonnet's answer, plus a
    # Haiku call over the same prompt that Claude Code makes on its own.
    claude_cli.reply = _cli_result(
        "A report.",
        usage={
            "input_tokens": 2,
            "cache_read_input_tokens": 12834,
            "cache_creation_input_tokens": 341,
            "output_tokens": 1714,
        },
        modelUsage={
            "claude-haiku-5-5": {"inputTokens": 13479, "outputTokens": 26},
            "claude-sonnet-5-5": {
                "inputTokens": 2,
                "cacheReadInputTokens": 12834,
                "cacheCreationInputTokens": 341,
                "outputTokens": 1714,
                "canonicalModel": "claude-sonnet-5-5",
            },
        },
    )
    cost = CostTracker(max_tokens=None)
    resp = await LLMClient(provider="claude-code", model="claude-sonnet-5-5").generate("x")
    cost.record_llm(resp)
    assert (cost.input_tokens, cost.output_tokens) == (13177, 1714)
    assert cost.cost_usd == pytest.approx((13177 * 2.00 + 1714 * 10.00) / 1e6)


async def test_a_failed_claude_code_call_raises(claude_cli):
    claude_cli.reply = _cli_result(
        "Rate limited", is_error=True, subtype="error", api_error_status=429
    )
    with pytest.raises(llm_module.ClaudeCodeError, match="429"):
        await LLMClient(provider="claude-code").generate("x")


async def test_non_json_claude_code_output_raises(claude_cli):
    claude_cli.reply, claude_cli.returncode = b"Not logged in", 1
    with pytest.raises(llm_module.ClaudeCodeError, match="Not logged in"):
        await LLMClient(provider="claude-code").generate("x")


async def test_a_usage_limit_is_its_own_error(claude_cli):
    claude_cli.reply = _cli_result(
        "You've hit your 5-hour limit · resets 6:10pm", is_error=True, api_error_status=429
    )
    with pytest.raises(llm_module.ClaudeCodeLimitReached, match="5-hour limit"):
        await LLMClient(provider="claude-code").generate("x")


async def test_a_cancelled_claude_code_call_kills_claude(claude_cli, monkeypatch):
    class Hanging(FakeProcess):
        killed = False

        async def communicate(self, data):
            await asyncio.sleep(60)

        def kill(self):
            self.killed = True

    procs = []

    async def fake_exec(*args, **kwargs):
        procs.append(Hanging(b"", None))
        return procs[-1]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    task = asyncio.create_task(LLMClient(provider="claude-code").generate("x"))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert procs[0].killed
