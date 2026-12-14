"""Splitting a run with the research loop into one run per iteration."""

from __future__ import annotations

import json

import pytest

from evals import iterations


def _source(n: int, url: str) -> list[dict]:
    return [{"n": n, "url": url, "title": None, "passages": []}]


ROWS = [
    {  # three reports
        "id": "q1",
        "answer": "Final.",
        "sources": _source(1, "https://c.example"),
        "verification": None,
        "plan": [{}] * 5,
        "latency_sec": 90.0,
        "cost": {"total_tokens": 900},
        "error": None,
        "iterations": 3,
        "drafts": [
            {
                "iteration": 1,
                "answer": "First.",
                "sources": _source(1, "https://a.example"),
                "verification": None,
                "subquestions": 2,
                "seconds": 30.0,
                "cost": {"total_tokens": 300},
            },
            {
                "iteration": 2,
                "answer": "Second.",
                "sources": _source(1, "https://b.example"),
                "verification": None,
                "subquestions": 4,
                "seconds": 60.0,
                "cost": {"total_tokens": 600},
            },
        ],
    },
    {  # no gaps after the first report
        "id": "q2",
        "answer": "Only.",
        "sources": [],
        "verification": None,
        "plan": [{}] * 2,
        "latency_sec": 20.0,
        "cost": {"total_tokens": 200},
        "error": None,
        "iterations": 1,
        "drafts": [],
    },
]


@pytest.fixture
def run(tmp_path):
    source = tmp_path / "r1"
    source.mkdir()
    manifest = {"run_id": "r1", "strategy": "hybrid", "settings": {"max_iterations": 3}}
    (source / "manifest.json").write_text(json.dumps(manifest))
    (source / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return tmp_path


def _rows(runs_dir, name):
    return [json.loads(line) for line in (runs_dir / name / "outputs.jsonl").open()]


def test_each_level_holds_the_report_after_that_many_iterations(run):
    outs = iterations.split("r1", run)
    assert [o.name for o in outs] == ["r1@1", "r1@2", "r1@3"]
    answers = [[r["answer"] for r in _rows(run, o.name)] for o in outs]
    # q2 stopped after one report: every level keeps it.
    assert answers == [["First.", "Only."], ["Second.", "Only."], ["Final.", "Only."]]
    first = _rows(run, "r1@1")[0]
    assert (first["latency_sec"], first["cost"]["total_tokens"], first["subquestions"]) == (
        30.0,
        300,
        2,
    )
    assert first["drafts"] == [] and first["iterations"] == 3
    manifest = json.loads((run / "r1@2" / "manifest.json").read_text())
    assert manifest["settings"]["max_iterations"] == 2
    assert manifest["split_of"] == {"run_id": "r1", "level": 2}


def test_the_curve_counts_questions_still_iterating(run):
    iterations.split("r1", run)
    table = iterations.curve_table("r1", 3, run)
    assert "| 1 | 2 of 2 | 2.0 | 25 | 250 |" in table
    assert "| 3 | 1 of 2 | 3.5 | 55 | 550 |" in table


def test_a_run_without_the_loop_cant_be_split(run):
    manifest = run / "r1" / "manifest.json"
    manifest.write_text(json.dumps({"settings": {"max_iterations": 1}}))
    with pytest.raises(SystemExit, match="without the loop"):
        iterations.split("r1", run)


def test_the_curve_is_left_out_without_the_split_runs(tmp_path):
    assert iterations.curve_table("r1", 3, tmp_path) == ""
