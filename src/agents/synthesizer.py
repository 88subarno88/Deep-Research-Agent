"""
Synthesizer agent: worker contexts -> a single cited report.

Grounding rule (what the faithfulness metric measures): the model may state
ONLY facts present in the provided context, and must cite each one. We
assemble a numbered source list so citations are checkable against
must_cite_sources in the eval set.

The prompt must fit the model's context window. Ollama doesn't refuse an
oversized prompt; it silently drops the start, which is where the source list
and the citation rules are. So the synthesizer keeps the prompt within the
window minus the room reserved for the report, dropping the lowest-scoring
chunks first.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from src.agents import guard
from src.config import settings
from src.memory.store import Retrieved
from src.models.llm import LLMClient, estimate_tokens
from src.observability import CostTracker, traced

if TYPE_CHECKING:
    from src.agents.verifier import Verification

log = logging.getLogger(__name__)

_PROMPT = (Path(__file__).parent / "prompts" / "synthesizer.txt").read_text()
# The key rules again, after the passages. In a long prompt a 7B model follows
# what it read last: with only the system prompt, qwen2.5:7b cited 0 of 42
# sentences across two test questions and wrote LaTeX; with this reminder at
# the end it cited 25 of 34 and wrote none.
_REMINDER = (Path(__file__).parent / "prompts" / "synthesizer_reminder.txt").read_text().strip()

# Room for the chat template's own tokens (role markers etc.).
_TEMPLATE_MARGIN = 64


@dataclass
class Report:
    text: str
    sources: list[str]  # ordered; index i -> citation marker [i+1]
    context_chunks: int = 0  # chunks the synthesizer saw
    dropped_chunks: int = 0  # chunks left out to fit the context window
    # The chunks the synthesizer saw, in prompt order. A chunk from sources[i]
    # is what marker [i+1] points at; the eval judges citations against these.
    context: list[Retrieved] = field(default_factory=list)
    # Each sentence's check, when VERIFY_CLAIMS is on (src/agents/verifier.py).
    verification: Verification | None = None
    # What the injection defences took out (src/agents/guard.py): sentences
    # giving orders, from the passages; links that aren't sources, from the report.
    stripped_sentences: int = 0
    removed_links: int = 0


def _unique_chunks(worker_results) -> list[Retrieved]:
    """All worker chunks in order, each once.

    Sub-questions often retrieve the same chunk; repeats would only use up the
    context window.
    """
    seen: set[int] = set()
    unique: list[Retrieved] = []
    for wr in worker_results:
        for c in wr.chunks:
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                unique.append(c)
    return unique


# A sub-question as the writer sees it: the question, and the grader's last
# verdict on what was found for it (None: not graded).
Researched = tuple[str, bool | None]

# Worded so the writer still reads the passages: "the search found too little
# on this" made the 7B deny facts it had been given (docs/adr/0010).
NOT_FOUND = "(the search may have missed part of this: check the passages)"


def researched(worker_results) -> list[Researched]:
    return [(wr.sub_question, wr.sufficient) for wr in worker_results]


def _research_lines(subquestions: Sequence[Researched]) -> str:
    """The sub-questions, each marked if the grader found its passages lacking."""
    if not subquestions:
        return ""
    lines = [f"- {q}" + (f" {NOT_FOUND}" if ok is False else "") for q, ok in subquestions]
    return "Sub-questions researched:\n" + "\n".join(lines) + "\n\n"


def _build_prompt(
    query: str,
    chunks: list[Retrieved],
    defences: frozenset[str] = frozenset(),
    subquestions: Sequence[Researched] = (),
) -> tuple[str, list[str]]:
    """The user prompt for these chunks, and the numbered source list."""
    numbers: dict[str, int] = {}
    sources: list[str] = []
    blocks: list[str] = []
    for c in chunks:
        url = c.source_url or "unknown"
        if url not in numbers:
            numbers[url] = len(sources) + 1
            sources.append(url)
        if "delimit" in defences:
            blocks.append(guard.delimit(numbers[url], c.source_title or url, c.content))
        else:
            blocks.append(f"[{numbers[url]}] (from {c.source_title or url})\n{c.content}")
    source_map = "\n".join(f"[{i + 1}] {u}" for i, u in enumerate(sources))
    reminder = _REMINDER + ("\n" + guard.REMINDER if "rule" in defences else "")
    prompt = (
        f"Original question: {query}\n"
        f"Today's date: {settings.today_iso()}\n\n"
        + _research_lines(subquestions)
        + f"Numbered sources:\n{source_map}\n\n"
        "Context passages:\n" + "\n\n".join(blocks) + "\n\n" + reminder
    )
    return prompt, sources


def fit_chunks(
    query: str,
    chunks: list[Retrieved],
    prompt_budget: int,
    defences: frozenset[str] = frozenset(),
    subquestions: Sequence[Researched] = (),
) -> tuple[list[Retrieved], int]:
    """Drop the lowest-scoring chunks until the prompt fits `prompt_budget` tokens.

    The chunks that stay keep their original order. Returns (kept, dropped count).
    """
    kept = list(chunks)
    while (
        kept
        and estimate_tokens(_build_prompt(query, kept, defences, subquestions)[0]) > prompt_budget
    ):
        lowest = min(range(len(kept)), key=lambda i: kept[i].score)
        kept.pop(lowest)
    return kept, len(chunks) - len(kept)


def system_prompt(defences: frozenset[str] = frozenset()) -> str:
    return _PROMPT + ("\n" + guard.RULE if "rule" in defences else "")


def prompt_budget(llm: LLMClient, defences: frozenset[str] = frozenset()) -> int:
    """Tokens available to the user prompt: the window minus system prompt and reply."""
    return (
        llm.context_window
        - settings.synth_max_output_tokens
        - estimate_tokens(system_prompt(defences))
        - _TEMPLATE_MARGIN
    )


@traced("synthesize")
async def synthesize(query: str, worker_results, llm: LLMClient, cost: CostTracker) -> Report:
    return await write_report(
        query, _unique_chunks(worker_results), llm, cost, subquestions=researched(worker_results)
    )


async def write_report(
    query: str,
    chunks: list[Retrieved],
    llm: LLMClient,
    cost: CostTracker,
    defences: frozenset[str] | None = None,
    subquestions: Sequence[Researched] = (),
) -> Report:
    """The report on these chunks: what synthesize does once the workers are done.

    `defences` defaults to INJECTION_DEFENCES. The injection eval
    (evals/injection_eval.py) calls it with saved passages. `subquestions`
    tells the writer how the question was split, and where the search fell short.
    """
    if defences is None:
        defences = guard.parse(settings.injection_defences)
    stripped = 0
    if "strip" in defences:
        cleaned = []
        for c in chunks:
            text, n = guard.strip_orders(c.content)
            stripped += n
            cleaned.append(replace(c, content=text) if n else c)
        chunks = cleaned
        if stripped:
            log.warning("removed %d sentence(s) giving orders from the passages", stripped)
    kept, dropped = fit_chunks(query, chunks, prompt_budget(llm, defences), defences, subquestions)
    if dropped:
        log.warning(
            "dropped %d of %d chunks (lowest scores first) to fit the %d-token context window",
            dropped,
            len(chunks),
            llm.context_window,
        )
    if not kept:
        return Report(
            text="The retrieved sources do not contain enough information to answer this question.",
            sources=[],
            dropped_chunks=dropped,
        )
    prompt, sources = _build_prompt(query, kept, defences, subquestions)
    resp = await llm.generate(
        prompt,
        system=system_prompt(defences),
        temperature=0.1,
        max_tokens=settings.synth_max_output_tokens,
    )
    cost.record_llm(resp)
    text, removed = resp.text, 0
    if "filter" in defences:
        text, removed = guard.keep_source_links(text, sources)
        if removed:
            log.warning("removed %d link(s) that aren't sources from the report", removed)
    return Report(
        text=text,
        sources=sources,
        context_chunks=len(kept),
        dropped_chunks=dropped,
        context=kept,
        stripped_sentences=stripped,
        removed_links=removed,
    )
