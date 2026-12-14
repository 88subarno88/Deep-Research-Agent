"""The verifier's effect: each run against its replay, paired by question."""

from __future__ import annotations

import json

import pytest

from evals import verify_eval as ve

JUDGE = "claude-code-haiku"


def result(path_dir, run_id, writer, faith, replay_of=None, commit="abc"):
    run = {
        "models": {"synth": f"ollama/{writer}"},
        "git": {"commit": commit},
        "dataset": {"sha256": "d"},
        "corpus": {"version": "v1"},
        "settings": {"verify_claims": bool(replay_of)},
    }
    if replay_of:
        run["replay_of"] = {"run_id": replay_of}
    data = {
        "run_id": run_id,
        "run": run,
        "judge": {"spec": "claude-code/haiku"},
        "aggregate": {"questions": len(faith), "error_rate": 0.0},
        "questions": [
            {"id": f"q{i}", "error": None, "metrics": {"faithfulness": f, "correctness": 0.5}}
            for i, f in enumerate(faith)
        ],
    }
    path = path_dir / f"{run_id}__{JUDGE}.json"
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def dirs(tmp_path):
    base, ver = tmp_path / "base", tmp_path / "verify"
    base.mkdir(), ver.mkdir()
    for run, faith, after in (
        ("a1", [0.5, 0.2, 0.0], [0.75, 0.6, 0.5]),
        ("a2", [0.5, 0.4, 0.0], [0.5, 0.6, 0.3]),
    ):
        result(base, run, "small", faith, commit="old")
        result(ver, run + "+verify", "small", after, replay_of=run)
    return base, ver


def test_each_writer_is_paired_with_its_replays_and_pooled(dirs):
    base, ver = dirs
    by_metric = {e.metric: e for e in ve.effects(ver, base)}
    faith = by_metric["faithfulness"]
    assert (faith.writer, faith.n) == ("small", 3)
    assert faith.before == pytest.approx((0.5 + 0.3 + 0.0) / 3)
    assert faith.after == pytest.approx((0.625 + 0.6 + 0.4) / 3)
    assert faith.diff == pytest.approx(faith.after - faith.before)
    assert by_metric["correctness"].diff == 0.0  # untouched: only judge noise moves it


def test_a_result_that_is_not_a_replay_is_refused(dirs):
    base, ver = dirs
    result(ver, "stray", "small", [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="not a verifier replay"):
        ve.effects(ver, base)


def test_a_replay_needs_its_runs_result(dirs):
    base, ver = dirs
    (base / f"a2__{JUDGE}.json").unlink()
    with pytest.raises(ValueError, match="no judged result of a2"):
        ve.effects(ver, base)


def test_activity_sums_what_the_verifier_did(tmp_path):
    run = tmp_path / "r1+verify"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"models": {"synth": "ollama/small"}}))
    rows = [
        {
            "verification": {"counts": {"verified": 3, "cited": 1, "unverified": 0}},
            "timings": {"verify": {"wall_s": 1.0}},
        },
        {
            "verification": {"counts": {"verified": 1, "cited": 1, "unverified": 2}},
            "timings": {"verify": {"wall_s": 3.0}},
        },
        {"verification": None, "error": "ReadTimeout"},
    ]
    (run / "outputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (a,) = ve.activity(tmp_path)
    assert (a.writer, a.runs, a.answers, a.checked) == ("small", 1, 2, 8)
    assert a.share("cited") == 0.25 and a.seconds_at(0.5) == 2.0
    assert "| small | 1 | 2 | 8 | 50% | 25% | 25% |" in ve.activity_table([a])
