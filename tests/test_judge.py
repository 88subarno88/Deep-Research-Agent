"""Stage 2 of the eval: judging a saved run."""

from __future__ import annotations

import asyncio
import json

import pytest

from evals import judge as judge_module
from evals.judge import Judge, aggregate, answer_correctness, faithfulness, judge_run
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


def test_a_claude_judge_records_that_it_has_no_temperature():
    judge = Judge.from_spec("anthropic/claude-haiku-5-5")
    assert judge.llm.provider == "anthropic" and judge.llm.model == "claude-haiku-5-5"
    assert judge.slug == "anthropic-claude-haiku-5-5"
    assert judge.temperature is None
    assert Judge.from_spec("ollama/qwen2.5:7b").temperature == 0.0
    cc = Judge.from_spec("claude-code/claude-haiku-5-5")
    assert cc.llm.provider == "claude-code" and cc.temperature is None
    assert cc.slug == "claude-code-claude-haiku-5-5"


@pytest.mark.parametrize("spec", ["qwen2.5:7b", "mistral/large", "ollama/", "/m"])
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


def by_kind(rating=None, claim=None):
    """A scripted judge that answers correctness and faithfulness prompts differently."""

    def reply(prompt):
        if "SENTENCE:" not in prompt:
            return rating
        return claim(prompt) if callable(claim) else claim

    return reply


# ---- faithfulness ----

RRF = [
    ("https://a.example", ["RRF sums 1/(k+rank) over the rankings.", "k is usually 60."]),
    ("https://b.example", ["Hybrid search mixes BM25 and dense retrieval."]),
]


def verdicts(**by_sentence):
    """Judge replies keyed by a word that appears in the sentence being judged."""

    def reply(prompt):
        sentence = prompt.split("SENTENCE: ", 1)[1].split("\n", 1)[0]
        for word, verdict in by_sentence.items():
            if word in sentence:
                return verdict
        raise AssertionError(f"no scripted verdict for {sentence!r}")

    return reply


async def test_each_sentence_sees_only_the_passages_it_cites():
    judge = _judge({"claim": True, "supported_by": [1]})
    row = output("q1", "RRF sums reciprocal ranks [1].", sources=RRF)
    result = await faithfulness(judge, row)

    prompt = judge.llm.calls[0]["prompt"]
    assert "SENTENCE: RRF sums reciprocal ranks [1]." in prompt
    assert "RRF sums 1/(k+rank) over the rankings." in prompt and "k is usually 60." in prompt
    assert "Hybrid search" not in prompt  # source 2 isn't cited
    assert judge.llm.calls[0]["temperature"] == 0.0
    assert result["faithfulness"] == 1.0 and result["unsupported_any"] == 0.0


async def test_faithfulness_counts_supported_claims_and_skips_non_claims():
    answer = (
        "Several fusion methods exist. "
        "RRF sums reciprocal ranks [1]. "
        "Hybrid search mixes BM25 and dense vectors [2]. "
        "It was invented in 1950 [1]."
    )
    judge = _judge(
        verdicts(
            Several={"claim": False, "supported_by": []},
            RRF={"claim": True, "supported_by": [1]},
            Hybrid={"claim": True, "supported_by": [2]},
            invented={"claim": True, "supported_by": []},
        )
    )
    result = await faithfulness(judge, output("q1", answer, sources=RRF))

    assert result["claim_count"] == 3
    assert result["faithfulness"] == 2 / 3
    assert result["unsupported_any"] == 1.0
    assert [v["supported"] for v in result["sentences"]] == [None, True, True, False]
    # The previous sentence is given to resolve "It".
    assert "PREVIOUS: Hybrid search mixes" in judge.llm.calls[3]["prompt"]


async def test_an_uncited_claim_is_unsupported_whatever_the_judge_says():
    judge = _judge({"claim": True, "supported_by": [1]})
    result = await faithfulness(judge, output("q1", "RRF was invented in 2009.", sources=RRF))
    assert "(none: the sentence cites no source)" in judge.llm.calls[0]["prompt"]
    assert result["sentences"][0]["supported"] is False
    assert result["faithfulness"] == 0.0


async def test_support_from_a_source_the_sentence_does_not_cite_is_ignored():
    # The judge names source 2, but the sentence cites only 1 (and a missing 9).
    judge = _judge({"claim": True, "supported_by": [2, 9]})
    result = await faithfulness(
        judge, output("q1", "Hybrid search mixes BM25 [1][9].", sources=RRF)
    )
    verdict = result["sentences"][0]
    assert verdict["cites"] == [1, 9] and verdict["supported_by"] == []
    assert verdict["supported"] is False


async def test_the_sources_list_is_not_judged():
    answer = "RRF sums reciprocal ranks [1].\n\nSources:\n[1] https://a.example"
    judge = _judge({"claim": True, "supported_by": [1]})
    result = await faithfulness(judge, output("q1", answer, sources=RRF))
    assert len(judge.llm.calls) == 1 and len(result["sentences"]) == 1


async def test_a_sentence_too_long_for_the_judge_is_left_unjudged_not_cut(monkeypatch):
    monkeypatch.setattr(judge_module.settings, "ollama_num_ctx", 1000)
    long_source = [("https://long.example", ["word " * 2000])]
    answer = "A short claim [1]. Another uncited claim."
    judge = _judge({"claim": True, "supported_by": []})
    result = await faithfulness(judge, output("q1", answer, sources=long_source))

    assert [v["status"] for v in result["sentences"]] == ["too_long", "judged"]
    assert len(judge.llm.calls) == 1  # only the sentence that fits
    assert result["unjudged_sentences"] == 1
    assert result["faithfulness"] == 0.0  # over the one judged claim
    assert result["unsupported_any"] == 1.0


async def test_unjudged_sentences_leave_unsupported_any_open():
    judge = _judge(verdicts(First={"claim": True, "supported_by": [1]}, Second="not json"))
    result = await faithfulness(
        judge, output("q1", "First fact [1]. Second fact [1].", sources=RRF)
    )
    assert [v["status"] for v in result["sentences"]] == ["judged", "failed"]
    assert result["faithfulness"] == 1.0
    assert result["unsupported_any"] is None
    assert judge.failures == 1


@pytest.mark.parametrize(
    "reply",
    [
        {"supported_by": [1]},
        {"claim": "maybe", "supported_by": []},
        {"claim": True, "supported_by": "1"},
    ],
)
async def test_malformed_faithfulness_replies_are_failures(reply):
    judge = _judge(reply)
    result = await faithfulness(judge, output("q1", "A fact [1].", sources=RRF))
    assert result["sentences"][0]["status"] == "failed" and judge.failures == 1
    assert result["faithfulness"] is None


async def test_string_forms_in_replies_are_accepted():
    judge = _judge({"claim": "true", "supported_by": ["1"]})
    result = await faithfulness(judge, output("q1", "A fact [1].", sources=RRF))
    assert result["sentences"][0]["supported_by"] == [1]


async def test_an_answer_without_claims_has_no_faithfulness_score():
    judge = _judge({"claim": False, "supported_by": []})
    result = await faithfulness(judge, output("q1", "The sources do not cover this.", sources=RRF))
    assert result["faithfulness"] is None and result["unsupported_any"] == 0.0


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
    judge = _judge(
        by_kind(rating={"rating": 5, "reason": "good"}, claim={"claim": False, "supported_by": []})
    )

    path = await judge_run("run1", judge, runs_dir=tmp_path / "runs", results_dir=tmp_path / "res")

    assert path.name == "run1__ollama-fake-judge.json"
    result = json.loads(path.read_text())
    assert [q["id"] for q in result["questions"]] == ["q1", "q2", "q3"]
    assert result["questions"][2]["error"] == "Boom"
    assert result["aggregate"]["correctness"] == {"mean": 1.0, "n": 2}
    assert result["aggregate"]["error_rate"] == round(1 / 3, 4)
    assert result["judge"]["spec"] == "ollama/fake-judge"
    assert result["judge"]["temperature"] == 0.0
    # Two answers, one sentence each: a correctness and a faithfulness call
    # apiece. The crash is skipped.
    assert result["judge"]["cost"]["llm_calls"] == 4
    assert result["judge"]["failures"] == 0
    assert result["questions"][0]["metrics"]["sentences"][0]["sentence"] == "First."
    assert result["aggregate"]["unsupported_any"] == {"mean": 0.0, "n": 2}
    # No markers and no required sources: no citation scores, not free ones.
    assert "citation_recall" not in result["aggregate"]
    assert result["questions"][0]["metrics"]["citation_recall"] is None
    assert result["run"]["strategy"] == "hybrid"


async def test_citation_precision_reuses_the_faithfulness_verdicts():
    row = output(
        "q1",
        "RRF sums reciprocal ranks [1][2]. Hybrid search mixes BM25 [2].",
        sources=RRF,
        must_cite_sources=["https://www.a.example/x"],
    )
    judge = _judge(
        by_kind(
            rating={"rating": 4, "reason": "ok"},
            claim=verdicts(
                RRF={"claim": True, "supported_by": [1]},
                Hybrid={"claim": True, "supported_by": [2]},
            ),
        )
    )
    metrics = (await judge_module.judge_question(judge, row))["metrics"]
    assert len(judge.llm.calls) == 3  # correctness + two sentences, nothing for citations
    assert metrics["citation_precision"] == pytest.approx(2 / 3)
    assert metrics["citation_recall"] == 1.0
    assert metrics["invalid_marker_rate"] == 0.0


@pytest.mark.parametrize(
    ("cost", "tokens", "cost_usd"),
    [
        ({"total_tokens": 5200, "cost_usd": 0.0031, "unpriced_calls": 0}, 5200, 0.0031),
        ({"total_tokens": 5200, "cost_usd": 0.0, "unpriced_calls": 1}, 5200, None),
        ({}, None, None),
    ],
)
async def test_the_agents_tokens_and_cost_are_copied_unless_a_call_was_unpriced(
    cost, tokens, cost_usd
):
    row = output("q1", "No claims here.", cost=cost)
    judge = _judge(
        by_kind(rating={"rating": 3, "reason": "ok"}, claim=verdicts(No={"claim": False}))
    )
    metrics = (await judge_module.judge_question(judge, row))["metrics"]
    assert metrics["tokens"] == tokens
    assert metrics["cost_usd"] == cost_usd


# ---- running many judgments ----


async def test_run_bounded_keeps_order_and_limits_concurrency():
    running, peak = 0, 0

    async def work(x):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01 * (5 - x))
        running -= 1
        return x * 10

    assert await judge_module.run_bounded([1, 2, 3, 4], work, 2) == [10, 20, 30, 40]
    assert peak == 2


async def test_run_bounded_stops_starting_and_lets_running_work_finish():
    started, finished = [], []

    async def work(x):
        started.append(x)
        if x == 1:
            raise RuntimeError("limit reached")
        await asyncio.sleep(0.05)
        finished.append(x)  # not cancelled by the other item's error

    with pytest.raises(RuntimeError, match="limit reached"):
        await judge_module.run_bounded([0, 1, 2, 3, 4], work, 2)
    assert started == [0, 1] and finished == [0]
