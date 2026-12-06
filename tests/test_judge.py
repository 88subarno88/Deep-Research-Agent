"""Stage 2 of the eval: judging a saved run."""

from __future__ import annotations

import json

import pytest

from evals import judge as judge_module
from evals.judge import Judge, aggregate, answer_correctness, judge_run
from src import orchestrator
from tests.eval_fixtures import output, write_run
from tests.fakes import FakeLLM


def _judge(*replies) -> Judge:
    return Judge("ollama", "fake-judge", FakeLLM(*replies, model="fake-judge"))


# ---- judge spec ----


def test_judge_spec_is_parsed_and_slugged():
    judge = Judge.from_spec("ollama/qwen2.5:7b")
    assert (judge.provider, judge.model, judge.llm.model) == ("ollama", "qwen2.5:7b", "qwen2.5:7b")
    assert judge.slug == "ollama-qwen2.5-7b"


@pytest.mark.parametrize("spec", ["qwen2.5:7b", "openai/gpt", "ollama/", "/m"])
def test_bad_judge_specs_are_rejected(spec):
    with pytest.raises(ValueError, match="judge must look like"):
        Judge.from_spec(spec)


# ---- correctness ----


@pytest.mark.parametrize("rating,score", [(1, 0.0), (2, 0.25), (3, 0.5), (4, 0.75), (5, 1.0)])
async def test_correctness_maps_the_rubric_to_0_1(rating, score):
    judge = _judge({"rating": rating, "reason": "r"})
    result = await answer_correctness(judge, output("q1", "An answer."))
    assert result["correctness"] == score and result["correctness_rating"] == rating
    call = judge.llm.calls[0]
    assert call["temperature"] == 0.0
    assert "REFERENCE: Reference answer for q1." in call["prompt"]
    assert "CANDIDATE: An answer." in call["prompt"]


@pytest.mark.parametrize("reply", ["not json", {"rating": 7}, {"rating": "five"}, {"score": 3}])
async def test_unusable_correctness_replies_are_empty_and_counted(reply):
    judge = _judge(reply)
    result = await answer_correctness(judge, output("q1", "An answer."))
    assert result["correctness"] is None
    assert judge.failures == 1


async def test_an_empty_answer_scores_zero_without_a_judge_call():
    judge = _judge({"rating": 5})
    result = await answer_correctness(judge, output("q1", "  "))
    assert result["correctness"] == 0.0 and judge.llm.calls == []


# ---- aggregation and failures ----


def test_failed_questions_are_counted_not_scored_zero():
    questions = [
        {"id": "a", "error": None, "metrics": {"correctness": 1.0}},
        {"id": "b", "error": None, "metrics": {"correctness": 0.5}},
        {"id": "c", "error": "RuntimeError: boom", "metrics": {}},
        {"id": "d", "error": None, "metrics": {"correctness": None}},  # judge failed
    ]
    agg = aggregate(questions)
    assert (agg["questions"], agg["errors"], agg["error_rate"]) == (4, 1, 0.25)
    assert agg["correctness"] == {"mean": 0.75, "n": 2}


# ---- a whole run ----


async def test_judge_run_writes_a_result_file_without_running_the_agent(tmp_path, monkeypatch):
    def no_agent(*args, **kwargs):
        raise AssertionError("judging must not run the agent")

    monkeypatch.setattr(orchestrator, "Orchestrator", no_agent)
    monkeypatch.setattr(judge_module, "git_state", lambda: {"commit": "c0ffee", "dirty": False})
    write_run(
        tmp_path / "runs",
        "run1",
        [output("q2", "Second."), output("q1", "First."), output("q3", "", error="Boom")],
    )
    judge = _judge({"rating": 5, "reason": "good"})

    path = await judge_run("run1", judge, runs_dir=tmp_path / "runs", results_dir=tmp_path / "res")

    assert path.name == "run1__ollama-fake-judge.json"
    result = json.loads(path.read_text())
    assert [q["id"] for q in result["questions"]] == ["q1", "q2", "q3"]
    assert result["questions"][2]["error"] == "Boom"
    assert result["aggregate"]["correctness"] == {"mean": 1.0, "n": 2}
    assert result["aggregate"]["error_rate"] == round(1 / 3, 4)
    assert result["judge"]["spec"] == "ollama/fake-judge"
    assert result["judge"]["temperature"] == 0.0
    assert result["judge"]["cost"]["llm_calls"] == 2  # two answers judged, the crash skipped
    assert result["run"]["strategy"] == "hybrid"
