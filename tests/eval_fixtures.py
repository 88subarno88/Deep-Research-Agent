"""Saved-run fixtures shared by the judge and compare tests."""

from __future__ import annotations

import json
from pathlib import Path


def passage(text: str, chunk_id: int = 1) -> dict:
    return {"chunk_id": chunk_id, "text": text, "score": 1.0}


def output(qid: str, answer: str, sources=(), error=None, **extra) -> dict:
    """One outputs.jsonl row. `sources` is a list of (url, [passage texts])."""
    return {
        "id": qid,
        "question": f"Question {qid}?",
        "ground_truth": f"Reference answer for {qid}.",
        "must_cite_sources": extra.pop("must_cite_sources", []),
        "answer": answer,
        "sources": [
            {
                "n": n,
                "url": url,
                "title": url,
                "passages": [passage(t, n * 100 + i) for i, t in enumerate(texts)],
            }
            for n, (url, texts) in enumerate(sources, start=1)
        ],
        "error": error,
        "latency_sec": 1.0,
        "cost": {},
        "plan": [],
        "workers": [],
        **extra,
    }


def write_run(runs_dir: Path, run_id: str, rows: list[dict], strategy: str = "hybrid") -> Path:
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    manifest = {"run_id": run_id, "strategy": strategy, "provider": "ollama"}
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    (run_dir / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run_dir
