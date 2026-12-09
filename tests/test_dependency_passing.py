"""A dependent sub-question's first query, written from its prerequisites' findings."""

from __future__ import annotations

import pytest

from src.agents.worker import Worker, WorkerResult
from src.config import settings
from src.memory.retrieval import RetrievalResult, Retriever
from src.memory.store import Retrieved
from src.observability import CostTracker
from tests.fakes import FakeLLM

SUB = "How does the second method rank passages?"


def _prior(question: str = "Which methods does the paper compare?", text: str | None = None):
    text = text or "The paper compares BM25 with ColBERT, a late-interaction model."
    return WorkerResult(question, [Retrieved(1, text, "https://paper.example", "Paper", 1.0)])


@pytest.fixture
def searched(monkeypatch):
    """The queries the worker retrieves with."""
    queries: list[str] = []

    async def retrieve(self, query, strategy="hybrid"):
        queries.append(query)
        return RetrievalResult([], strategy)

    monkeypatch.setattr(Retriever, "retrieve", retrieve)
    return queries


def _worker(fake_store, fake_embedder, llm):
    retriever = Retriever(fake_store, fake_embedder)
    return Worker(fake_store, retriever, fake_embedder, llm, CostTracker(), mode="frozen")


async def test_the_query_names_what_the_prerequisite_found(
    fake_store, fake_embedder, searched, monkeypatch
):
    monkeypatch.setattr(settings, "dependency_passing", True)
    llm = FakeLLM({"query": "ColBERT late interaction passage ranking"})
    result = await _worker(fake_store, fake_embedder, llm).run(SUB, [_prior()])

    assert searched == ["ColBERT late interaction passage ranking"]
    assert result.prior_query == "ColBERT late interaction passage ranking"
    assert result.sub_question == SUB  # the answer is still to the question as asked
    prompt = llm.calls[0]["prompt"]
    assert "Which methods does the paper compare?" in prompt and "ColBERT" in prompt
    assert prompt.endswith(f"Sub-question: {SUB}")


async def test_off_by_default_the_sub_question_is_searched_as_asked(
    fake_store, fake_embedder, searched
):
    assert settings.dependency_passing is False
    llm = FakeLLM({"query": "unused"})
    result = await _worker(fake_store, fake_embedder, llm).run(SUB, [_prior()])
    assert searched == [SUB] and llm.calls == [] and result.prior_query is None


async def test_no_rewrite_without_findings(fake_store, fake_embedder, searched, monkeypatch):
    # No prerequisites, or only ones that found nothing (a failed worker).
    monkeypatch.setattr(settings, "dependency_passing", True)
    llm = FakeLLM({"query": "unused"})
    worker = _worker(fake_store, fake_embedder, llm)
    await worker.run(SUB)
    await worker.run(SUB, [WorkerResult("Which methods?", [], failed=True)])
    assert searched == [SUB, SUB] and llm.calls == []


@pytest.mark.parametrize("reply", [RuntimeError("model down"), {"query": "  "}, {"query": SUB}])
async def test_a_useless_rewrite_falls_back_to_the_sub_question(
    fake_store, fake_embedder, searched, monkeypatch, reply
):
    monkeypatch.setattr(settings, "dependency_passing", True)
    result = await _worker(fake_store, fake_embedder, FakeLLM(reply)).run(SUB, [_prior()])
    assert searched == [SUB] and result.prior_query is None


async def test_findings_are_cut_to_a_few_short_chunks(
    fake_store, fake_embedder, searched, monkeypatch
):
    monkeypatch.setattr(settings, "dependency_passing", True)
    chunks = [Retrieved(i, f"chunk{i} " + "x" * 2000, "u", "t", 1.0) for i in range(6)]
    llm = FakeLLM({"query": "q"})
    await _worker(fake_store, fake_embedder, llm).run(SUB, [WorkerResult("Earlier?", chunks)])
    prompt = llm.calls[0]["prompt"]
    assert "chunk2" in prompt and "chunk3" not in prompt
    assert len(prompt) < 3 * 600
