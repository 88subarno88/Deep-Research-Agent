"""How the synthesizer assembles worker results into its prompt."""

from __future__ import annotations

from src.agents.synthesizer import _build_context, synthesize
from src.agents.worker import WorkerResult
from src.memory.store import Retrieved
from src.observability import CostTracker
from tests.fakes import FakeLLM


def _chunk(chunk_id: int, url: str, content: str) -> Retrieved:
    return Retrieved(chunk_id, content, url, f"Title of {url}", score=1.0)


def test_a_chunk_retrieved_twice_appears_once():
    shared = _chunk(7, "https://a.example", "RRF sums reciprocal ranks.")
    results = [
        WorkerResult("q1", [shared, _chunk(8, "https://b.example", "BM25 scores terms.")]),
        WorkerResult("q2", [_chunk(7, "https://a.example", "RRF sums reciprocal ranks.")]),
    ]
    context, sources = _build_context(results)
    assert context.count("RRF sums reciprocal ranks.") == 1
    assert sources == ["https://a.example", "https://b.example"]


def test_chunks_of_one_source_share_its_number():
    results = [
        WorkerResult(
            "q",
            [
                _chunk(1, "https://a.example", "first"),
                _chunk(2, "https://b.example", "second"),
                _chunk(3, "https://a.example", "third"),
            ],
        )
    ]
    context, sources = _build_context(results)
    assert sources == ["https://a.example", "https://b.example"]
    assert "[1] (from Title of https://a.example)\nthird" in context
    assert "[2] (from Title of https://b.example)\nsecond" in context


async def test_no_context_means_no_llm_call():
    llm = FakeLLM("should not be used")
    report = await synthesize("q", [WorkerResult("q", [])], llm, CostTracker())
    assert llm.calls == []
    assert report.sources == []


async def test_prompt_lists_numbered_sources():
    llm = FakeLLM("Answer [1].")
    results = [WorkerResult("q", [_chunk(1, "https://a.example", "fact")])]
    report = await synthesize("What?", results, llm, CostTracker())
    assert "[1] https://a.example" in llm.calls[0]["prompt"]
    assert report.text == "Answer [1]."
    assert report.sources == ["https://a.example"]
