from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

from src.models.llm import LLMClient
from src.observability import CostTracker

logger = logging.getLogger(__name__)

_FAITHFULNESS_SYS = (
    "You are a strict factual-consistency evaluator for a RAG system. You are "
    "given CONTEXT passages and an ANSWER. Estimate what fraction of the answer's "
    "factual claims are directly supported by the context.\n\n"
    "Rules:\n"
    "- Break the answer into atomic factual claims. Ignore opinions, hedges, and "
    "meta statements such as 'the sources do not cover X'.\n"
    "- A claim counts as supported ONLY if it can be verified from the context "
    "alone. Do not use outside knowledge. Citation markers like [1] are NOT "
    "evidence — check the actual passage text.\n"
    "- score = supported_claims / total_claims, a float in [0, 1]. If the answer "
    "makes no factual claims, score = 1.0.\n"
    "- List each unsupported claim briefly (a short paraphrase is fine).\n\n"
    "Return ONLY valid JSON, no prose, no markdown:\n"
    '{"score": <float 0..1>, "unsupported_claims": ["...", "..."]}'
)

_RELEVANCE_SYS = (
    "You judge whether an ANSWER addresses the QUESTION that was asked. You are "
    "judging relevance and completeness, NOT factual accuracy.\n\n"
    "Rules:\n"
    "- 1.0 = directly and fully addresses the question; 0.0 = off-topic or "
    "evasive; use the range in between for partial answers.\n"
    "- An honest 'the retrieved sources do not cover this' for a genuinely "
    "unanswerable question still addresses the question — score it high.\n\n"
    "Return ONLY valid JSON, no prose, no markdown:\n"
    '{"score": <float 0..1>, "reasoning": "<one sentence>"}'
)


def _norm_domain(url: str) -> str:
    domain = urlparse(url).netloc.lower()
    return domain.removeprefix("www.")


def citation_accuracy(report_sources: list[str], must_cite: list[str]) -> float:
    if not must_cite:
        return 1.0
    got = set(_norm_domain(url) for url in report_sources)
    want = set(_norm_domain(url) for url in must_cite)
    intersection = got & want
    return len(intersection) / len(want)


async def faithfulness(
    answer: str, context: str, judge: LLMClient, cost: CostTracker | None = None
) -> tuple[float, list[str]]:
    if not answer or not context:
        return (0.0, [])
    # Cap context so the prompt fits the judge's context window.
    context = context[:6000]
    answer = answer[:3000]
    prompt = f"Context: {context}\n\nAnswer: {answer}"
    try:
        result = await judge.generate_json(
            prompt=prompt,
            system=_FAITHFULNESS_SYS,
            temperature=0.0,
            cost=cost,
        )
        score = float(result.get("score", 0.0))
        unsupported_claims = result.get("unsupported_claims", [])
        return (score, unsupported_claims)
    except Exception as e:
        logger.warning("Faithfulness judge failed: %s", e)
        return (0.0, [])


async def answer_relevance(
    question: str, answer: str, judge: LLMClient, cost: CostTracker | None = None
) -> float:
    if not answer:
        return 0.0
    prompt = f"Question: {question}\n\nAnswer: {answer}"
    try:
        result = await judge.generate_json(
            prompt=prompt,
            system=_RELEVANCE_SYS,
            temperature=0.0,
            cost=cost,
        )
        score = float(result.get("score", 0.0))
        return score
    except Exception as e:
        logger.warning("Relevance judge failed: %s", e)
        return 0.0


_MARKER = re.compile(r"\[(\d+(?:\s*[,;\-–]\s*\d+)*)\]")
_MAX_RANGE = 50  # a range like [1-9999] is a typo, not 9,999 citations


def extract_cited_markers(report_text: str) -> list[int]:
    """Source numbers cited in the text, sorted and deduplicated.

    Handles single markers [1], grouped markers [1, 2] / [1; 2], and
    ranges [2-4] / [2–4].
    """
    cited: set[int] = set()
    for group in _MARKER.findall(report_text or ""):
        for part in re.split(r"\s*[,;]\s*", group):
            bounds = [int(n) for n in re.split(r"\s*[-–]\s*", part)]
            if len(bounds) == 2 and 0 <= bounds[1] - bounds[0] <= _MAX_RANGE:
                cited.update(range(bounds[0], bounds[1] + 1))
            else:
                cited.update(bounds)
    return sorted(cited)
