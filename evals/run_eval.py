from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from statistics import mean

from evals.metrics import answer_relevance, citation_accuracy, faithfulness
from src.config import settings
from src.logging_setup import configure_logging
from src.models.llm import LLMClient
from src.observability import CostTracker
from src.orchestrator import DEFAULT_STRATEGY, STRATEGIES, Orchestrator

logger = logging.getLogger(__name__)

_DATASET = Path(__file__).parent / "dataset.jsonl"
_RESULTS_DIR = Path(__file__).parent / "results"


def _load_dataset() -> list[dict]:
    dataset = []
    with open(_DATASET) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            dataset.append(json.loads(line))
    return dataset


def _mean(values, digits: int = 3) -> float | None:
    """Mean of the values that apply (not None), or None if none do."""
    present = [v for v in values if v is not None]
    return round(mean(present), digits) if present else None


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _flatten_context(worker_results) -> str:
    if not worker_results:
        return ""
    contexts = []
    for res in worker_results:
        chunks = res.get("chunks", []) if isinstance(res, dict) else getattr(res, "chunks", [])
        for chunk in chunks:
            content = (
                chunk.get("content", "")
                if isinstance(chunk, dict)
                else getattr(chunk, "content", str(chunk))
            )
            contexts.append(content)
    return "\n\n".join(contexts)


async def run_eval(strategy: str, provider: str, out_name: str):
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = _load_dataset()
    # dataset = dataset[:5]   # TEMP: test slice — uncomment to run only 5 questions
    logger.info("Loaded %d questions", len(dataset))

    orch = Orchestrator(provider=provider, retrieval_strategy=strategy)
    if hasattr(orch, "setup"):
        await orch.setup()

    # The judge is fixed to the local model so scores stay comparable across runs.
    judge = LLMClient(provider="ollama")
    closed_book = strategy == "closed_book"

    sem = asyncio.Semaphore(settings.eval_concurrency)

    async def _eval_one(idx: int, row: dict) -> dict:
        async with sem:
            logger.info("[%d/%d] %s", idx + 1, len(dataset), row["question"])
            start_time = time.time()
            try:
                res = await orch.run(row["question"])
                answer = res.report.text
                sources = res.report.sources
                context = _flatten_context(res.worker_results)
                cost_usd = res.cost.get("cost_usd", 0.0)
                total_tokens = res.cost.get("total_tokens", 0)
            except Exception as e:
                logger.exception("Agent crashed on question %d: %s", idx + 1, e)
                answer, sources, context, cost_usd, total_tokens = "", [], "", 0.0, 0

            latency = time.time() - start_time

            # The judge's tokens are tracked apart from the agent's, with no budget.
            judge_cost = CostTracker(max_tokens=None)
            rel_score = await answer_relevance(row["question"], answer, judge, judge_cost)
            if closed_book:
                # No retrieved context and no sources: faithfulness and citations
                # don't apply. (Correctness against the reference answer comes in S5.)
                cit_acc = faith_score = hallucination_rate = None
                unsupported = []
            else:
                cit_acc = citation_accuracy(sources, row.get("must_cite_sources", []))
                faith_score, unsupported = await faithfulness(answer, context, judge, judge_cost)
                hallucination_rate = 1.0 - faith_score if answer else 1.0

            logger.info(
                "[%d/%d] relevance %.2f | faithfulness %s | citations %s",
                idx + 1,
                len(dataset),
                rel_score,
                _fmt(faith_score),
                _fmt(cit_acc),
            )

            return {
                "question": row["question"],
                "metrics": {
                    "citation_accuracy": cit_acc,
                    "faithfulness": faith_score,
                    "answer_relevance": rel_score,
                    "hallucination_rate": hallucination_rate,
                },
                "performance": {
                    "latency_sec": round(latency, 2),
                    "cost_usd": cost_usd,
                    "total_tokens": total_tokens,
                    "judge_cost_usd": round(judge_cost.cost_usd, 6),
                    "judge_tokens": judge_cost.total_tokens,
                },
                "outputs": {
                    "answer": answer,
                    "unsupported_claims": unsupported,
                    "sources_cited": sources,
                },
            }

    results = await asyncio.gather(*(_eval_one(i, row) for i, row in enumerate(dataset)))

    if results:
        agg = {
            "mean_citation_accuracy": _mean(r["metrics"]["citation_accuracy"] for r in results),
            "mean_faithfulness": _mean(r["metrics"]["faithfulness"] for r in results),
            "mean_answer_relevance": _mean(r["metrics"]["answer_relevance"] for r in results),
            "mean_hallucination_rate": _mean(r["metrics"]["hallucination_rate"] for r in results),
            "mean_latency_sec": _mean((r["performance"]["latency_sec"] for r in results), 2),
            "total_cost_usd": round(sum(r["performance"]["cost_usd"] for r in results), 4),
            "total_judge_cost_usd": round(
                sum(r["performance"]["judge_cost_usd"] for r in results), 4
            ),
        }
    else:
        agg = {}

    final_output = {
        "config": {"strategy": strategy, "provider": provider},
        "aggregate": agg,
        "results": results,
    }

    out_path = _RESULTS_DIR / out_name
    with open(out_path, "w") as f:
        json.dump(final_output, f, indent=2)

    print("\n" + "=" * 40)
    print(f"Evaluation Complete! Saved to {out_path.name}")
    print(json.dumps(agg, indent=2))
    print("=" * 40 + "\n")

    if hasattr(orch, "store") and hasattr(orch.store, "close"):
        await orch.store.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default=DEFAULT_STRATEGY, choices=STRATEGIES)
    ap.add_argument("--provider", default=settings.primary_provider, choices=["gemini", "ollama"])
    ap.add_argument("--out", help="results file name (default: <strategy>_<provider>.json)")
    args = ap.parse_args()
    configure_logging()
    out = args.out or f"{args.strategy}_{args.provider}.json"
    asyncio.run(run_eval(args.strategy, args.provider, out))


if __name__ == "__main__":
    main()
