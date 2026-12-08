"""Judge calibration: agreement statistics, re-judging the sample, the report."""

from __future__ import annotations

import json

import pytest

from evals import calibrate
from evals.calibrate import Answer, cohen_kappa, sentence_label, spearman
from evals.judge import Judge
from evals.labelling import key, read_jsonl
from tests.eval_fixtures import output, write_run
from tests.fakes import FakeLLM


def test_kappa_matches_a_worked_example():
    # 50 items: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> po 0.7, pe 0.5, kappa 0.4
    pairs = [("y", "y")] * 20 + [("y", "n")] * 5 + [("n", "y")] * 10 + [("n", "n")] * 15
    assert cohen_kappa(pairs) == pytest.approx(0.4)
    assert cohen_kappa([("a", "a"), ("b", "b")]) == 1.0
    assert cohen_kappa([("a", "a")] * 3) is None  # chance agreement is total
    assert cohen_kappa([]) is None


def test_spearman_uses_ranks_and_handles_ties():
    assert spearman([(1, 10), (2, 20), (3, 1000)]) == pytest.approx(1.0)
    assert spearman([(1, 3), (2, 2), (3, 1)]) == pytest.approx(-1.0)
    assert spearman([(1, 1), (2, 1), (3, 2), (4, 2)]) == pytest.approx(0.894, abs=1e-3)
    assert spearman([(1, 5), (2, 5)]) is None


@pytest.mark.parametrize(
    ("verdict", "label"),
    [
        ({"status": "judged", "claim": False, "supported": None}, "not_claim"),
        ({"status": "judged", "claim": True, "supported": True}, "supported"),
        ({"status": "judged", "claim": True, "supported": False}, "unsupported"),
        ({"status": "failed", "claim": None, "supported": None}, None),
        ({"status": "too_long", "claim": None, "supported": None}, None),
    ],
)
def test_judge_verdicts_map_to_hand_label_terms(verdict, label):
    assert sentence_label(verdict) == label


def _record(qid, rating, labels, cites=None):
    cites = cites or [[1]] * len(labels)
    return {
        "run_id": "r",
        "id": qid,
        "correctness": rating,
        "sentences": [
            {"sentence": f"{qid} s{i}", "cites": c, "label": lab}
            for i, (lab, c) in enumerate(zip(labels, cites, strict=True))
        ],
    }


def test_aligned_answers_must_have_the_same_sentences():
    human = [_record("q1", 3, ["supported"])]
    judged = [_record("q1", 4, ["supported"])]
    judged[0]["sentences"][0]["sentence"] = "something else"
    with pytest.raises(ValueError, match="other sentences"):
        calibrate.align(human, judged)


def test_agreement_statistics():
    human = [
        _record("q1", 5, ["supported", "supported", "not_claim"]),
        _record("q2", 2, ["unsupported", "supported", "unsupported"], [[1], [1], []]),
        _record("q3", 4, ["supported", "unsupported"]),
    ]
    judged = [
        _record("q1", 5, ["supported", "unsupported", "not_claim"]),
        _record("q2", 1, ["unsupported", "supported", "unsupported"], [[1], [1], []]),
        _record("q3", 4, ["supported", None]),  # one sentence unjudged
    ]
    a = calibrate.agreement("j", calibrate.align(human, judged), cost_usd=1.5)
    assert (a.answers, a.sentences, a.unjudged) == (3, 8, 1)
    assert a.confusion[("supported", "unsupported")] == 1
    # Support kappa leaves out not-claims, the unjudged and the uncited claim.
    assert a.support_n == 5  # q1: 2, q2: 2, q3: 1
    assert a.exact == pytest.approx(2 / 3) and a.within_one == 1.0
    assert a.rating_bias == pytest.approx(-1 / 3)
    assert a.correctness_rho == pytest.approx(1.0)
    # Per-answer faithfulness: judge (0.5, 1/3, 1.0), reference (1.0, 1/3, 0.5).
    assert a.faithfulness_judge == pytest.approx((0.5 + 1 / 3 + 1.0) / 3)
    assert a.faithfulness_reference == pytest.approx((1.0 + 1 / 3 + 0.5) / 3)
    assert set(a.ci) == {"sentence_kappa", "support_kappa", "correctness_rho"}
    text = calibrate.report([a])
    assert "| j | 3 |" in text and "$1.50" in text and "1 unjudged" in text


def test_bootstrap_is_reproducible():
    answers = [Answer(f"k{i}", i % 5 + 1, (i + 1) % 5 + 1, [("supported", "supported", True)])
               for i in range(20)]  # fmt: skip
    assert calibrate.bootstrap(answers) == calibrate.bootstrap(answers)


# ---- re-judging the sample ----


def _judge_reply(prompt: str) -> dict:
    if "SENTENCE:" in prompt:
        return {"claim": True, "supported_by": [1]}
    return {"rating": 4, "reason": "r"}


async def test_judging_the_sample_resumes_and_keeps_no_passages(tmp_path, monkeypatch):
    monkeypatch.setattr(calibrate, "git_state", lambda: {"commit": "c0ffee", "dirty": False})
    rows = [
        output("q1", "RRF sums ranks [1].", sources=[("https://a.example", ["PASSAGE-TEXT"])]),
        output("q2", "No citation here."),
    ]
    write_run(tmp_path / "runs", "run-1", rows)
    sample = [{"run_id": "run-1", "id": "q1"}, {"run_id": "run-1", "id": "q2"}]
    judges_dir = tmp_path / "judges"

    judge = Judge("ollama", "fake", FakeLLM(_judge_reply))
    out = await calibrate.judge_sample(judge, sample[:1], runs_dir=tmp_path / "runs",
                                       judges_dir=judges_dir)  # fmt: skip
    judge = Judge("ollama", "fake", FakeLLM(_judge_reply))
    await calibrate.judge_sample(judge, sample, runs_dir=tmp_path / "runs", judges_dir=judges_dir)

    records = {key(r): r for r in read_jsonl(out)}
    assert sorted(records) == ["run-1/q1", "run-1/q2"]
    assert len(judge.llm.calls) == 2  # only q2 the second time: correctness + one sentence
    q1 = records["run-1/q1"]
    assert q1["correctness"] == 4 and q1["judge"] == "ollama/fake" and q1["commit"] == "c0ffee"
    assert q1["sentences"] == [
        {"sentence": "RRF sums ranks [1].", "cites": [1], "label": "supported"}
    ]
    # An uncited claim is unsupported whatever the judge says.
    assert records["run-1/q2"]["sentences"][0]["label"] == "unsupported"
    assert q1["cost"]["llm_calls"] == 2
    assert "PASSAGE-TEXT" not in out.read_text()


def test_the_benchmark_judge_covers_the_committed_sample():
    sample = read_jsonl(calibrate.SAMPLE_PATH)
    records = calibrate.benchmark_verdicts(sample)
    assert sorted(map(key, records)) == sorted(map(key, sample))
    assert all(r["correctness"] in (1, 2, 3, 4, 5) for r in records)
    assert all(s["label"] is not None for r in records for s in r["sentences"])
    assert 0 < sum(r["cost"]["cost_usd"] for r in records) < 1


def test_a_reference_with_gaps_only_compares_what_both_labelled():
    reference = [_record("q1", None, ["supported", None]), _record("q2", 3, ["not_claim"])]
    judged = [_record("q1", 4, ["supported", "unsupported"]), _record("q2", 3, ["not_claim"])]
    a = calibrate.agreement("j", calibrate.align(reference, judged), cost_usd=None)
    assert sum(a.confusion.values()) == 2  # the reference's unjudged sentence is left out
    assert a.exact == 1.0  # q1 has no reference rating


def test_report_against_a_model_reference(tmp_path, monkeypatch, capsys):
    sample = [{"run_id": "r", "id": "q1"}]
    judges = tmp_path / "judges"
    judges.mkdir()
    for slug, spec, labels in [
        ("opus", "claude-code/claude-opus-5-5", ["supported", "not_claim"]),
        ("qwen", "ollama/qwen2.5:7b", ["supported", "supported"]),
    ]:
        record = _record("q1", 4, labels) | {"judge": spec, "cost": {"cost_usd": 0.5}}
        (judges / f"{slug}.jsonl").write_text(json.dumps(record) + "\n")
    sample_path = tmp_path / "sample.jsonl"
    sample_path.write_text(json.dumps(sample[0]) + "\n")
    monkeypatch.setattr(calibrate, "SAMPLE_PATH", sample_path)
    monkeypatch.setattr(calibrate, "JUDGES_DIR", judges)
    monkeypatch.setattr(calibrate, "benchmark_verdicts", lambda s: [])

    calibrate.main(["report", "--reference", "claude-code/claude-opus-5-5"])
    out = capsys.readouterr().out
    assert "A model, not people" in out
    assert "| ollama/qwen2.5:7b | 1 |" in out
    assert "| claude-code/claude-opus-5-5 |" not in out  # not compared with itself

    with pytest.raises(SystemExit, match="no verdicts from mistral/large"):
        calibrate.main(["report", "--reference", "mistral/large"])


FAKE_CLAUDE = """#!/usr/bin/env python3
import json, sys, time
prompt = sys.stdin.read()
time.sleep(3 if "SLOW" in prompt else 0.2)
print(json.dumps({"type": "result", "subtype": "success", "is_error": True,
                  "api_error_status": 429, "result": "You've hit your 5-hour limit"}))
"""

DRIVER = """
import sys
from pathlib import Path
from evals import calibrate
from tests.eval_fixtures import output, write_run
tmp = Path(sys.argv[1])
rows = [output(f"q{i}", ("SLOW " if i == 0 else "") + "One fact [1].",
               sources=[("https://a.example", ["p"])]) for i in range(8)]
write_run(tmp / "runs", "run-1", rows)
sample = tmp / "sample.jsonl"
sample.write_text("".join('{"run_id": "run-1", "id": "%s"}\\n' % r["id"] for r in rows))
calibrate.SAMPLE_PATH = sample
calibrate.JUDGES_DIR = tmp / "judges"
calibrate.RUNS_DIR = tmp / "runs"
calibrate.main(["judge", "--judge", "claude-code/fake"])
"""


def test_a_usage_limit_stops_the_run_instead_of_hanging(tmp_path):
    # Regression: the 429 cancelled a task that was starting a claude
    # subprocess, and on Python 3.12 asyncio then waited forever.
    import os
    import subprocess
    import sys
    from pathlib import Path

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "claude"
    fake.write_text(FAKE_CLAUDE)
    fake.chmod(0o755)
    repo = Path(calibrate.__file__).resolve().parent.parent
    env = os.environ | {
        # Only the fake and the system: never the real claude, whatever happens.
        "PATH": os.pathsep.join([str(bin_dir), "/usr/bin", "/bin"]),
        "PYTHONPATH": str(repo),
        "DRA_ENV_FILE": "",
    }
    done = subprocess.run(
        [sys.executable, "-c", DRIVER, str(tmp_path)],
        env=env,
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 1, done.stderr[-2000:]
    assert "stopped: claude hit a usage limit (429)" in done.stderr
    assert "run the same command again" in done.stderr
    assert "0 of 8 answers are saved" in done.stderr
