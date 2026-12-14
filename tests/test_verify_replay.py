"""Replaying the verifier on a saved run: same answers, verified, judged as a run."""

from __future__ import annotations

import json

import pytest

from evals import verify_replay as vr
from tests.test_verifier import KeywordNli

A, B = "https://a.example", "https://b.example"


def row(qid: str, answer: str, error: str | None = None) -> dict:
    return {
        "id": qid,
        "answer": answer,
        "error": error,
        "latency_sec": 10.0,
        "timings": {"synthesize": {"wall_s": 9.0, "busy_s": 9.0, "count": 1}},
        "sources": [
            {
                "n": 2,
                "url": B,
                "title": "B",
                "passages": [{"chunk_id": 2, "text": "Rerankers read query document pairs."}],
            },
            {
                "n": 1,
                "url": A,
                "title": "A",
                "passages": [{"chunk_id": 1, "text": "Fusion sums ranks."}],
            },
        ],
    }


def write_run(runs_dir, run_id: str, rows: list[dict]) -> None:
    d = runs_dir / run_id
    d.mkdir(parents=True)
    manifest = {"run_id": run_id, "git": {"commit": "abc"}, "settings": {"verify_claims": False}}
    (d / "manifest.json").write_text(json.dumps(manifest))
    (d / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_the_report_is_rebuilt_with_its_markers():
    report = vr.report_of(row("q1", "x"))
    assert report.sources == [A, B]  # marker [1] is A, whatever the row's order
    assert [(c.chunk_id, c.source_url) for c in report.context] == [(1, A), (2, B)]


def test_a_replay_verifies_each_answer_and_marks_the_run(tmp_path):
    write_run(
        tmp_path,
        "r1",
        [row("q1", "Rerankers read query document pairs."), row("q2", "", error="ReadTimeout")],
    )
    out = vr.replay("r1", tmp_path, KeywordNli())
    assert out.name == "r1+verify"
    q1, q2 = [json.loads(line) for line in (out / "outputs.jsonl").read_text().splitlines()]
    assert q1["answer"] == "Rerankers read query document pairs [2]."
    assert q1["verification"]["counts"] == {"verified": 0, "cited": 1, "unverified": 0}
    assert set(q1["timings"]) == {"synthesize", "verify"}
    assert q1["latency_sec"] >= 10.0
    assert q2["verification"] is None and q2["error"] == "ReadTimeout"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["run_id"] == "r1+verify"
    assert manifest["settings"]["verify_claims"] is True
    assert manifest["replay_of"] == {"run_id": "r1", "git": {"commit": "abc"}}


def test_a_replay_is_not_overwritten(tmp_path):
    write_run(tmp_path, "r1", [row("q1", "Fusion sums ranks.")])
    vr.replay("r1", tmp_path, KeywordNli())
    with pytest.raises(SystemExit, match="exists"):
        vr.replay("r1", tmp_path, KeywordNli())
