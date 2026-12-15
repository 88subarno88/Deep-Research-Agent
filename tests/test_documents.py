"""The user's own documents: reading files, keeping them apart from web pages,
and never letting their text reach a search engine."""

from __future__ import annotations

import pytest

from src.agents import worker as worker_module
from src.agents.worker import Worker
from src.config import settings
from src.memory.documents import (
    DocumentError,
    add_document,
    check_name,
    document_url,
    read_pages,
    source_label,
)
from src.memory.retrieval import Retriever
from src.observability import CostTracker
from src.orchestrator import Orchestrator
from src.tools.search import SearchResult
from tests.fakes import GRADE_SUFFICIENT, FakeLLM
from tests.pdfs import make_pdf

SECRET = "zebrafish"  # only ever in the user's document


# ---- reading files ----


def test_a_pdf_is_read_page_by_page():
    pages = read_pages("a.pdf", make_pdf("Budget: 40 (fixed).", "", "Deadline: May."))
    assert [(p.number, p.text) for p in pages] == [
        (1, "Budget: 40 (fixed)."),
        (2, ""),
        (3, "Deadline: May."),
    ]


@pytest.mark.parametrize(
    ("name", "data", "reason"),
    [
        ("scan.pdf", make_pdf("", ""), "no OCR"),
        ("bad.pdf", b"%PDF-1.4 nonsense", "damaged"),
        ("not.pdf", b"plain text", "damaged"),
        ("latin.txt", "café".encode("latin-1"), "UTF-8"),
        ("empty.md", b" \n", "empty"),
    ],
)
def test_files_that_cant_be_read_are_refused_with_the_reason(name, data, reason):
    with pytest.raises(DocumentError, match=reason):
        read_pages(name, data)


def test_an_oversized_document_is_refused_not_cut(monkeypatch):
    monkeypatch.setattr(settings, "max_document_chars", 10)
    with pytest.raises(DocumentError, match="over 10 characters"):
        read_pages("a.txt", b"more than ten characters")


@pytest.mark.parametrize(
    "name", ["", "a/b.txt", "a\\b.txt", "a\nb.txt", "a.exe", "x" * 250 + ".md"]
)
def test_bad_names_are_refused(name):
    with pytest.raises(DocumentError):
        check_name(name)


def test_sources_are_shown_by_file_and_page():
    assert source_label(document_url("Q3 report #2.pdf", 4)) == "Q3 report #2.pdf, page 4"
    assert source_label(document_url("notes.md")) == "notes.md"
    assert source_label("https://a.example/x#page=2") == "https://a.example/x#page=2"


# ---- storing ----


async def test_a_pdfs_passages_carry_their_page(fake_store, fake_embedder):
    stored = await add_document(fake_store, fake_embedder, "a.pdf", make_pdf("One.", "", "Three."))
    assert (stored.status, stored.chunks, stored.pages) == ("inserted", 2, 3)
    assert stored.pages_without_text == 1
    assert [(c["url"], c["title"]) for c in fake_store.chunks] == [
        ("upload://a.pdf#page=1", "a.pdf, page 1"),
        ("upload://a.pdf#page=3", "a.pdf, page 3"),
    ]


async def test_the_same_name_replaces_and_delete_removes(fake_store, fake_embedder):
    await add_document(fake_store, fake_embedder, "n.md", b"old")
    assert (await add_document(fake_store, fake_embedder, "n.md", b"new")).status == "replaced"
    assert [c["content"] for c in fake_store.chunks] == ["new"]
    assert await fake_store.delete_document(document_url("n.md"))
    assert fake_store.chunks == [] and await fake_store.list_documents() == []
    assert not await fake_store.delete_document(document_url("n.md"))


# ---- what a question may read ----


@pytest.fixture
def web(monkeypatch):
    """A fake web. `web` collects every query sent to any search engine."""
    queries: list[str] = []

    async def tavily(query, **kwargs):
        queries.append(query)
        text = f"A web page about launches, found for: {query}"
        return [SearchResult("https://web.example", "Web", "", text)]

    async def nothing(query, **kwargs):
        queries.append(query)
        return []

    monkeypatch.setattr(settings, "tavily_api_key", "test")
    monkeypatch.setattr(worker_module, "tavily_search", tavily)
    monkeypatch.setattr(worker_module, "wikipedia_search", nothing)
    monkeypatch.setattr(worker_module, "arxiv_search", nothing)
    return queries


def echo_grader(prompt: str) -> dict:
    """Never satisfied, and rewrites its query from every word it was shown: the
    worst case for leaking what the passages say."""
    return {"sufficient": False, "reasoning": "more", "rewritten_query": prompt}


async def _worker(store, embedder, scope, grader=echo_grader) -> Worker:
    await add_document(store, embedder, "plan.md", f"The launch codename is {SECRET}.".encode())
    retriever = Retriever(store, embedder)
    return Worker(store, retriever, embedder, FakeLLM(grader), CostTracker(), "hybrid", scope=scope)


async def test_a_web_question_never_sees_the_documents(fake_store, fake_embedder, web):
    worker = await _worker(fake_store, fake_embedder, "web")
    result = await worker.run("What is the launch codename?")
    assert result.chunks and result.n_docs == 0
    assert SECRET not in " ".join(c.content for c in result.chunks)


async def test_a_documents_question_never_touches_the_web(fake_store, fake_embedder, web):
    worker = await _worker(fake_store, fake_embedder, "docs")
    result = await worker.run("What is the launch codename?")
    assert web == [] and result.queries == []
    assert result.n_docs == len(result.chunks) == 1 and result.retries == 1
    assert set(fake_store.sources) == {"upload://plan.md"}  # nothing was written


async def test_both_reads_both_and_never_searches_for_the_documents_text(
    fake_store, fake_embedder, web, monkeypatch
):
    # Dependency passing writes a query from earlier findings: another way out.
    monkeypatch.setattr(settings, "dependency_passing", True)

    def reply(prompt):
        if "Findings:" in prompt:
            return {"query": prompt}
        return echo_grader(prompt)

    worker = await _worker(fake_store, fake_embedder, "both", reply)
    first = await worker.run("What is the launch codename?")
    second = await worker.run("Who chose the launch codename?", [first])

    for result in (first, second):
        assert 0 < result.n_docs < len(result.chunks)
        assert SECRET in " ".join(c.content for c in result.chunks)
    assert second.prior_query and len(web) >= 8  # both ways out were taken
    assert not any(SECRET in q for q in web)


async def test_the_documents_can_settle_what_the_web_couldnt(fake_store, fake_embedder, web):
    def grader(prompt):
        return GRADE_SUFFICIENT if SECRET in prompt else echo_grader(prompt)

    worker = await _worker(fake_store, fake_embedder, "both", grader)
    assert (await worker.run("What is the launch codename?")).sufficient is True


@pytest.mark.parametrize("scope", ["web", "docs"])
async def test_documents_are_graded_with_their_titles_and_the_reason_first(
    scope, fake_store, fake_embedder, web
):
    # Asked for the verdict first, the 7B rejected 53 of 54 sets of passages
    # from documents that held the answer (docs/adr/0010-own-documents.md).
    worker = await _worker(fake_store, fake_embedder, scope, lambda p: GRADE_SUFFICIENT)
    await worker.run("What is the launch codename?")
    grades = [c for c in worker.llm.calls if "Retrieved context:" in c["prompt"]]
    assert grades
    for call in grades:
        first_field = next(iter(call["schema"]["properties"]))
        if scope == "docs":
            assert call["system"] == worker_module._DOCS_GRADER_PROMPT
            assert "(from plan.md)" in call["prompt"] and first_field == "reasoning"
        else:
            assert call["system"] == worker_module._GRADER_PROMPT
            assert "(from " not in call["prompt"] and first_field == "sufficient"


@pytest.mark.parametrize(("strategy", "mode"), [("closed_book", "live"), ("hybrid", "frozen")])
async def test_documents_need_a_live_run_with_retrieval(strategy, mode, fake_store, fake_embedder):
    orch = Orchestrator(
        fake_store,
        retrieval_strategy=strategy,
        embedder=fake_embedder,
        llm=FakeLLM("x"),
        mode=mode,
    )
    with pytest.raises(ValueError, match="needs a live run"):
        await orch.run("q", scope="docs")


@pytest.mark.parametrize(("scope", "rounds"), [("docs", 2), ("both", 1)])
async def test_no_research_loop_when_its_questions_would_go_to_the_web(
    scope, rounds, fake_store, fake_embedder, web, monkeypatch
):
    monkeypatch.setattr(settings, "max_iterations", 2)
    monkeypatch.setattr(settings, "research_effort", "single")
    await _worker(fake_store, fake_embedder, scope)  # stores the document

    def reply(prompt):
        if "<draft>" in prompt:
            return {"gaps": [{"question": f"Who is {SECRET}?"}]}
        if "Retrieved context:" in prompt:
            return GRADE_SUFFICIENT
        return f"The codename is {SECRET} [1]."

    orch = Orchestrator(
        fake_store, retrieval_strategy="hybrid", embedder=fake_embedder, llm=FakeLLM(reply)
    )
    result = await orch.run("What is the launch codename?", scope=scope)
    assert result.iterations == rounds and result.scope == scope
    assert not any(SECRET in q for q in web)
