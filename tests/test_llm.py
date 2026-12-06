"""JSON parsing, token and cost accounting for every LLM call."""

from __future__ import annotations

import json

import httpx
import pytest

from src.agents.worker import Worker
from src.config import settings
from src.memory.retrieval import Retriever
from src.memory.store import Retrieved
from src.models import llm as llm_module
from src.models.llm import JSONParseError, LLMClient, LLMResponse, estimate_tokens, parse_json
from src.models.pricing import call_cost_usd
from src.observability import BudgetExceeded, CostTracker
from tests.fakes import FakeLLM

# ---- parse_json ----


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '  {"a": 1}\n',
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        '```JSON {"a": 1}```',
        'Sure! Here is the JSON:\n{"a": 1}\nHope that helps.',
    ],
)
def test_parse_json_accepts_common_wrappings(text):
    assert parse_json(text) == {"a": 1}


def test_parse_json_keeps_json_inside_strings():
    # Regression: the planner's .lstrip("json") stripped any of the characters
    # j, s, o, n from the start, not the word "json".
    assert parse_json('```json\n{"son": "json"}\n```') == {"son": "json"}


@pytest.mark.parametrize("text", ["", "not json", "{broken", "[1, 2]", '"just a string"'])
def test_parse_json_rejects_non_objects(text):
    with pytest.raises(JSONParseError):
        parse_json(text)


# ---- generate_json records cost ----


async def test_generate_json_records_tokens():
    cost = CostTracker()
    data = await FakeLLM({"ok": True}).generate_json("one two three", cost=cost)
    assert data == {"ok": True}
    assert cost.llm_calls == 1
    assert cost.input_tokens > 0 and cost.output_tokens > 0


async def test_unparseable_replies_still_cost_tokens_and_are_counted():
    cost = CostTracker()
    with pytest.raises(JSONParseError) as info:
        await FakeLLM("I cannot do that.").generate_json("prompt", cost=cost)
    assert info.value.response.text == "I cannot do that."
    assert cost.llm_calls == 1 and cost.total_tokens > 0
    assert cost.json_failures == 1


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
    worker = _worker(FakeLLM({"sufficient": True}), fake_store, fake_embedder, cost)
    assert (await worker._grade("q", CHUNKS))["sufficient"] is True
    assert cost.llm_calls == 1 and cost.total_tokens > 0


async def test_grader_fails_open_on_a_bad_reply(fake_store, fake_embedder):
    cost = CostTracker()
    worker = _worker(FakeLLM("garbage"), fake_store, fake_embedder, cost)
    assert (await worker._grade("q", CHUNKS)) == {"sufficient": True}
    assert cost.json_failures == 1


async def test_grader_does_not_swallow_the_budget(fake_store, fake_embedder):
    cost = CostTracker(max_tokens=1)
    worker = _worker(FakeLLM({"sufficient": True}), fake_store, fake_embedder, cost)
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
            json={"message": {"content": "{}"}, "prompt_eval_count": 3, "eval_count": 1},
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        llm_module.httpx,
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
    await client.generate_json("give json")
    await client.generate("long report", max_tokens=2048)

    assert [b["options"]["num_ctx"] for b in ollama_requests] == [12288] * 3
    assert "num_predict" not in ollama_requests[0]["options"]
    assert ollama_requests[2]["options"]["num_predict"] == 2048
    assert client.context_window == 12288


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
