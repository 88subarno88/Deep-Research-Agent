"""The routing comparison: writers grouped and pooled, costs, the Pareto front, the chart."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import pytest

from evals import routing


def result_file(
    tmp_path,
    run_id,
    synth,
    scores,
    *,
    cost=0.0,
    tokens=1000,
    judge="claude-code/haiku",
    corpus="v1",
):
    """A judged run of one writer: each question scores `scores[i]` (None = crashed)."""
    questions = [
        {
            "id": f"q{i:03d}",
            "question": "?",
            "error": "Boom" if s is None else None,
            "metrics": {}
            if s is None
            else {"correctness": s, "faithfulness": s, "cost_usd": cost, "tokens": tokens},
        }
        for i, s in enumerate(scores)
    ]
    data = {
        "run_id": run_id,
        "run": {
            "strategy": "hybrid",
            "models": {"synth": synth},
            "git": {"commit": "abc", "dirty": False},
            "dataset": {"sha256": "d"},
            "corpus": {"version": corpus} if corpus else None,
            "settings": {},
        },
        "judge": {"spec": judge},
        "aggregate": {"questions": len(scores), "error_rate": 0.0},
        "questions": questions,
    }
    path = tmp_path / f"{run_id}__{judge.replace('/', '-')}.json"
    path.write_text(json.dumps(data))
    return path


SCORES = {
    "local": [0.5, 0.75, 0.5, 0.75, 0.5, 0.75],
    "small": [0.25, 0.5, 0.25, 0.5, 0.25, 0.5],
    "mid": [0.75, 1.0, 0.75, 1.0, 0.75, 1.0],
    "big": [0.75, 0.75, 0.75, 1.0, 0.75, 1.0],
}


@pytest.fixture
def paths(tmp_path):
    return [
        result_file(tmp_path, "r1", "ollama/qwen2.5:7b", SCORES["local"]),
        result_file(tmp_path, "r2", "ollama/qwen2.5:7b", [1.0] * 6),
        result_file(tmp_path, "r3", "ollama/qwen2.5:3b", SCORES["small"]),
        result_file(tmp_path, "r4", "claude-code/claude-haiku-5-5", SCORES["mid"], cost=0.004),
        result_file(tmp_path, "r5", "claude-code/claude-sonnet-5-5", SCORES["big"], cost=0.04),
        result_file(
            tmp_path, "r6", "claude-code/claude-sonnet-5-5", SCORES["big"], cost=0.06, tokens=3000
        ),
    ]


def test_runs_are_grouped_by_writer_pooled_and_sorted_by_cost(paths):
    arms = routing.load_arms(paths)
    assert [a.writer for a in arms] == [
        "qwen2.5:3b",
        "qwen2.5:7b",
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
    ]
    local = arms[1]
    assert local.local and local.runs == 2
    # Pooled per question: each question's mean over the two runs.
    assert local.result.values["correctness"]["q000"] == 0.75
    sonnet = arms[3]
    assert sonnet.cost_per_answer == pytest.approx(0.05)
    assert sonnet.tokens_per_answer == 2000
    assert arms[0].cost_per_answer == 0.0


def test_the_pareto_front_drops_writers_beaten_on_both(paths):
    arms = routing.load_arms(paths)
    # 3b is as cheap as 7b but worse; Sonnet costs more than Haiku and scores less.
    assert [a.writer for a in routing.pareto(arms)] == ["qwen2.5:7b", "claude-haiku-5-5"]


def test_writers_are_compared_with_the_baseline_paired_and_holm_corrected(paths):
    arms = routing.load_arms(paths)
    diffs = routing.against(arms, "qwen2.5:7b")
    assert {(d.writer, d.metric) for d in diffs} == {
        (w, m)
        for w in ("qwen2.5:3b", "claude-haiku-5-5", "claude-sonnet-5-5")
        for m in ("correctness", "faithfulness")
    }
    haiku = next(d for d in diffs if d.writer == "claude-haiku-5-5" and d.metric == "correctness")
    assert haiku.n == 6 and haiku.diff == pytest.approx(0.875 - 0.8125)
    assert all(d.p_holm >= d.p_bootstrap for d in diffs)
    with pytest.raises(ValueError, match="baseline"):
        routing.against(arms, "gpt-5")


def test_crashed_questions_are_left_out(tmp_path):
    path = result_file(tmp_path, "r1", "ollama/qwen2.5:7b", [1.0, None, 0.0])
    (arm,) = routing.load_arms([path])
    assert set(arm.result.values["correctness"]) == {"q000", "q002"}
    assert set(arm.cost) == {"q000", "q002"}


def test_only_frozen_runs_with_one_judge_and_one_setup_are_compared(tmp_path):
    live = result_file(tmp_path, "r1", "ollama/qwen2.5:7b", [1.0], corpus=None)
    with pytest.raises(ValueError, match="frozen corpus"):
        routing.load_arms([live])
    a = result_file(tmp_path, "r2", "ollama/qwen2.5:7b", [1.0])
    b = result_file(tmp_path, "r3", "ollama/qwen2.5:3b", [1.0], judge="ollama/qwen2.5:7b")
    with pytest.raises(ValueError, match="different judges"):
        routing.load_arms([a, b])
    c = result_file(tmp_path, "r4", "ollama/qwen2.5:3b", [1.0], corpus="v2")
    with pytest.raises(ValueError, match="different corpora"):
        routing.load_arms([a, c])


def test_old_runs_name_their_writer_by_provider_and_agent_model():
    old = {"run": {"provider": "ollama", "agent_model": "qwen2.5:7b"}}
    assert routing.writer_of(old) == "ollama/qwen2.5:7b"


def test_the_subtitle_gives_the_range_of_runs(paths):
    assert "× 1–2 runs per writer" in routing.chart_subtitle(routing.load_arms(paths))
    assert "× 1 run per writer" in routing.chart_subtitle(routing.load_arms(paths[:1]))


def test_the_chart_is_valid_svg_naming_every_writer(paths):
    arms = routing.load_arms(paths)
    svg = routing.chart_svg(arms, title="T", subtitle="S")
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    names = " ".join(t.text or "" for t in root.iter(f"{ns}text"))
    for writer in (
        "qwen2.5:3b (local)",
        "qwen2.5:7b (local)",
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
    ):
        assert writer in names
    # The front is one line through its two writers; every writer has a dot.
    (front,) = root.iter(f"{ns}polyline")
    assert len(front.get("points").split()) == 2
    assert len([c for c in root.iter(f"{ns}circle")]) == len(arms) + 2  # + the key
    assert "prefers-color-scheme: dark" in svg


def test_main_prints_the_tables_and_writes_the_chart(paths, tmp_path, capsys):
    chart = tmp_path / "img" / "chart.svg"
    routing.main([*map(str, paths), "--chart", str(chart)])
    out = capsys.readouterr().out
    assert "6 runs, 4 writers, corpus v1" in out
    assert "| qwen2.5:7b (local) | 2 |" in out
    assert "| claude-sonnet-5-5 | 2 |" in out and "$0.0500" in out
    assert "Pareto front (cheapest first): qwen2.5:7b, claude-haiku-5-5" in out
    assert chart.read_text().startswith("<svg")
