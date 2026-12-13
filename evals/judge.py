"""
Stage 2 of the eval: score a saved run with a judge model.

    python -m evals.judge --run <run_id> [--judge ollama/qwen2.5:7b]

reads evals/runs/<run_id>/ (written by evals/generate.py) and writes
evals/results/<run_id>__<judge>.json with per-question metrics, their means,
the judge's identity and its token cost. It never calls the agent, so the same
run can be re-judged with another model in minutes.

Questions whose generation failed are not scored 0: they're counted in
error_rate, and every mean is taken over the questions that succeeded. Each
judgment is constrained to a schema (CorrectnessVerdict, SentenceVerdict); a
reply that still doesn't validate (a refusal, say) leaves that one metric empty
(null) for that question and is counted in judge_failures.

Metrics:
  correctness     the answer against the reference, rubric 1-5 mapped to 0-1
  faithfulness    the answer is split into sentences by code (evals/claims.py);
                  each is judged against only the passages it cites, uncut. A
                  factual sentence that cites nothing counts as unsupported.
  unsupported_any 1.0 if any claim in the answer is unsupported
  citation_*      recall of must_cite_sources (only questions that list them),
                  precision of (sentence, source) pairs, invalid markers; see
                  evals/citations.py

Judge calls use temperature 0, except on Claude models ("anthropic" through the
API, "claude-code" through the Claude Code CLI), whose API takes no
temperature; the result file records which.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Literal, TypeVar

from pydantic import BaseModel

from evals.citations import citation_precision, citation_recall, invalid_marker_rate
from evals.claims import cited_numbers, split_sentences
from evals.generate import RUNS_DIR, git_state, read_outputs
from src.config import settings
from src.logging_setup import configure_logging
from src.models.llm import LLMClient, StructuredOutputError, estimate_tokens
from src.models.providers import PROVIDERS, ClaudeCodeLimitReached, parse_spec
from src.models.roles import judge_spec
from src.observability import CostTracker

log = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"


# ---- the judge ----


JUDGE_PROVIDERS = tuple(PROVIDERS)
T = TypeVar("T", bound=BaseModel)


@dataclass
class Judge:
    """A judge model and the running cost of its calls (no token budget)."""

    provider: str
    model: str
    llm: LLMClient
    cost: CostTracker = field(default_factory=lambda: CostTracker(max_tokens=None))
    failures: int = 0

    @classmethod
    def from_spec(cls, spec: str) -> Judge:
        """'ollama/qwen2.5:7b', 'gemini/gemini-2.5-flash', 'anthropic/claude-haiku-5-5'
        (API key) or 'claude-code/claude-haiku-5-5' (your Claude Code sign-in)."""
        provider, model = parse_spec(spec, what="judge")
        return cls(provider, model, LLMClient(provider=provider, model=model))

    @property
    def spec(self) -> str:
        return f"{self.provider}/{self.model}"

    @property
    def temperature(self) -> float | None:
        """0, or None where the API takes no temperature (Claude)."""
        return None if self.provider in ("anthropic", "claude-code") else 0.0

    @property
    def slug(self) -> str:
        """The spec as a file-name-safe string."""
        return re.sub(r"[^A-Za-z0-9.]+", "-", self.spec).strip("-")

    async def ask(self, prompt: str, system: str, output: type[T]) -> T | None:
        """One judgment as an `output` instance, or None if the reply was unusable."""
        try:
            return await self.llm.generate_structured(
                prompt, output, system=system, temperature=0.0, cost=self.cost
            )
        except StructuredOutputError as exc:
            self.failures += 1
            log.warning("judge reply unusable: %s", exc)
            return None


# ---- answer correctness ----

CORRECTNESS_SYSTEM = """You grade a CANDIDATE answer against a REFERENCE answer to a QUESTION.

Rate how correct and complete the candidate is compared with the reference:
5 = all key points of the reference, nothing that contradicts it
4 = the main points, with minor omissions
3 = partly correct: misses important points, or has a minor error
2 = mostly wrong or very incomplete, with something relevant
1 = wrong, contradicts the reference, off-topic, or no answer

Rules:
- Judge meaning, not wording. Extra correct detail is fine.
- A claim that contradicts the reference counts against the candidate.
- "The sources don't cover this" is 1, unless the reference says the question
  can't be answered, in which case it is 5.

Return JSON: {"rating": <1-5>, "reason": "<one sentence>"}"""


class CorrectnessVerdict(BaseModel):
    rating: Literal[1, 2, 3, 4, 5]
    reason: str


async def answer_correctness(judge: Judge, row: dict) -> dict:
    """Rating 1-5 against the ground truth, mapped to a 0-1 score."""
    if not row["answer"].strip():
        return {"correctness": 0.0, "correctness_rating": 1, "correctness_reason": "no answer"}
    prompt = (
        f"QUESTION: {row['question']}\n\n"
        f"REFERENCE: {row['ground_truth']}\n\n"
        f"CANDIDATE: {row['answer']}"
    )
    reply = await judge.ask(prompt, CORRECTNESS_SYSTEM, CorrectnessVerdict)
    if reply is None:
        return {"correctness": None, "correctness_rating": None, "correctness_reason": None}
    return {
        "correctness": (reply.rating - 1) / 4,
        "correctness_rating": reply.rating,
        "correctness_reason": reply.reason,
    }


# ---- faithfulness, sentence by sentence ----

FAITHFULNESS_SYSTEM = """You check one SENTENCE from a research answer against the numbered
source PASSAGES that sentence cites.

1. Is the sentence a factual claim, something that could be true or false?
   Not claims: transitions ("Several methods exist."), statements that the
   sources lack something, questions, and pure opinions or recommendations.
2. If it is a claim, which of the cited sources support it? A source supports
   it when its passages state it or it follows directly from them. Sharing the
   topic is not support. Use only the passages, not your own knowledge.

The PREVIOUS sentence is there only to resolve words like "it"; don't judge it.

Return JSON: {"claim": true or false, "supported_by": [source numbers]}"""


class SentenceVerdict(BaseModel):
    claim: bool
    supported_by: list[int]


# Tokens kept free for the judge's reply when checking that a prompt fits.
JUDGE_REPLY_TOKENS = 256


def faithfulness_prompt(row: dict, sentence: str, previous: str | None) -> str:
    sources = {s["n"]: s for s in row["sources"]}
    cited = [n for n in cited_numbers(sentence) if n in sources]
    if cited:
        passages = "\n\n".join(
            f"[{n}] {sources[n]['url']}\n"
            + "\n---\n".join(p["text"] for p in sources[n]["passages"])
            for n in cited
        )
    else:
        passages = "(none: the sentence cites no source)"
    return (
        f"QUESTION: {row['question']}\n\n"
        f"PREVIOUS: {previous or '(start of answer)'}\n\n"
        f"SENTENCE: {sentence}\n\n"
        f"PASSAGES:\n{passages}"
    )


async def judge_sentence(judge: Judge, row: dict, sentence: str, previous: str | None) -> dict:
    """One sentence's verdict.

    status is "judged", "too_long" (the prompt wouldn't fit the judge's
    window; nothing is cut off, so it is left unjudged) or "failed".
    """
    valid = {s["n"] for s in row["sources"]}
    cites = cited_numbers(sentence)
    out = {
        "sentence": sentence,
        "cites": cites,
        "claim": None,
        "supported": None,
        "supported_by": [],
        "status": "judged",
    }
    prompt = faithfulness_prompt(row, sentence, previous)
    needed = estimate_tokens(FAITHFULNESS_SYSTEM + prompt) + JUDGE_REPLY_TOKENS
    if needed > judge.llm.context_window:
        log.warning("sentence prompt (~%d tokens) exceeds the judge window", needed)
        return out | {"status": "too_long"}

    reply = await judge.ask(prompt, FAITHFULNESS_SYSTEM, SentenceVerdict)
    if reply is None:
        return out | {"status": "failed"}
    if not reply.claim:
        return out | {"claim": False}
    # Only sources the sentence actually cites (and that exist) can support it,
    # so an uncited claim is unsupported whatever the judge says.
    supported_by = sorted({n for n in reply.supported_by if n in cites and n in valid})
    return out | {"claim": True, "supported": bool(supported_by), "supported_by": supported_by}


async def faithfulness(judge: Judge, row: dict) -> dict:
    """Share of the answer's claims supported by the passages they cite.

    unsupported_any is 1.0 when at least one claim is unsupported: the share of
    answers a reader can't fully trust, which a mean faithfulness hides.
    """
    sentences = split_sentences(row["answer"])
    verdicts = []
    for i, sentence in enumerate(sentences):
        previous = sentences[i - 1] if i else None
        verdicts.append(await judge_sentence(judge, row, sentence, previous))

    claims = [v for v in verdicts if v["claim"]]
    unsupported = [v for v in claims if not v["supported"]]
    unjudged = [v for v in verdicts if v["status"] != "judged"]
    if unsupported:
        unsupported_any = 1.0
    elif unjudged:
        unsupported_any = None  # one of the unjudged sentences might be unsupported
    else:
        unsupported_any = 0.0
    return {
        "faithfulness": (len(claims) - len(unsupported)) / len(claims) if claims else None,
        "unsupported_any": unsupported_any,
        "claim_count": len(claims),
        "unjudged_sentences": len(unjudged),
        "sentences": verdicts,
    }


# ---- citations ----


def citations(row: dict, verdicts: list[dict]) -> dict:
    """Recall and invalid markers by code; precision from the faithfulness
    verdicts (no extra judge calls)."""
    return {
        "citation_recall": citation_recall(row),
        "citation_precision": citation_precision(verdicts),
        "invalid_marker_rate": invalid_marker_rate(row),
    }


# ---- one question, one run ----

# The metric functions applied to every successful question, in order. Each
# returns a dict of named values; None means "not applicable" or "judge failed".
METRICS = [answer_correctness, faithfulness]


async def judge_question(judge: Judge, row: dict) -> dict:
    result = {"id": row["id"], "question": row["question"], "error": row.get("error")}
    if row.get("error"):
        return result | {"metrics": {}}
    # Latency and the agent's cost are copied from the run, so comparisons can
    # show them beside quality. Cost is None when a call had no known price.
    cost = row.get("cost") or {}
    metrics: dict = {
        "latency_sec": row.get("latency_sec"),
        "tokens": cost.get("total_tokens"),
        "cost_usd": None if cost.get("unpriced_calls") else cost.get("cost_usd"),
    }
    for metric in METRICS:
        metrics |= await metric(judge, row)
    metrics |= citations(row, metrics.get("sentences") or [])
    return result | {"metrics": metrics}


def aggregate(questions: list[dict]) -> dict:
    """Means over the questions that succeeded; failures are only counted."""
    ok = [q for q in questions if not q["error"]]
    out: dict = {
        "questions": len(questions),
        "errors": len(questions) - len(ok),
        "error_rate": round((len(questions) - len(ok)) / len(questions), 4) if questions else None,
    }
    names = sorted({k for q in ok for k, v in q["metrics"].items() if _is_number(v)})
    for name in names:
        values = [q["metrics"].get(name) for q in ok]
        present = [v for v in values if _is_number(v)]
        out[name] = {"mean": round(mean(present), 4), "n": len(present)}
    return out


def _is_number(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


async def run_bounded(items: list, fn, limit: int) -> list:
    """fn(item) for every item, at most `limit` at a time; results in item order.

    On the first error no new item starts, the ones already running finish,
    and then the error is raised. Nothing is cancelled: on Python 3.12,
    cancelling a task while it starts a subprocess (a claude-code judge call)
    can leave asyncio waiting forever.
    """
    results: list = [None] * len(items)
    errors: list[Exception] = []
    sem = asyncio.Semaphore(limit)

    async def one(i: int, item) -> None:
        async with sem:
            if errors:
                return
            try:
                results[i] = await fn(item)
            except Exception as exc:  # noqa: BLE001 - raised below, after the rest finish
                errors.append(exc)

    await asyncio.gather(*(one(i, item) for i, item in enumerate(items)))
    if errors:
        raise errors[0]
    return results


async def judge_run(
    run_id: str,
    judge: Judge,
    *,
    runs_dir: Path = RUNS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    run_dir = runs_dir / run_id
    manifest = json.loads((run_dir / "manifest.json").read_text())
    rows = sorted(read_outputs(run_dir), key=lambda r: r["id"])
    if not rows:
        raise ValueError(f"run {run_id} has no outputs")

    async def one(row: dict) -> dict:
        log.info("judging %s", row["id"])
        return await judge_question(judge, row)

    try:
        questions = await run_bounded(rows, one, settings.eval_concurrency)
    finally:
        await judge.llm.aclose()
    result = {
        "run_id": run_id,
        "run": manifest,
        "judge": {
            "spec": judge.spec,
            "provider": judge.provider,
            "model": judge.model,
            "temperature": judge.temperature,
            "cost": judge.cost.summary(),
            "failures": judge.failures,
        },
        "judged_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "judge_code_commit": git_state()["commit"],
        "aggregate": aggregate(questions),
        "questions": questions,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{run_id}__{judge.slug}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, metavar="RUN_ID", help="a directory in evals/runs/")
    ap.add_argument(
        "--judge",
        default=judge_spec(),
        help="provider/model, e.g. ollama/qwen2.5:7b, anthropic/claude-haiku-5-5 "
        "or claude-code/claude-haiku-5-5 (default: JUDGE_MODEL, else the local Ollama model)",
    )
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)
    configure_logging()
    try:
        judge = Judge.from_spec(args.judge)
    except ValueError as exc:
        sys.exit(f"error: {exc}")
    try:
        out = asyncio.run(
            judge_run(args.run, judge, runs_dir=args.runs_dir, results_dir=args.results_dir)
        )
    except ClaudeCodeLimitReached as exc:
        sys.exit(f"stopped: {exc}\nNothing was saved; judge the run again after the limit resets.")
    print(out)


if __name__ == "__main__":
    main()
