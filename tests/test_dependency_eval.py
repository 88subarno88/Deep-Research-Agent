"""The dependency-passing checks: rewritten retrieval scored with labels, and the placebo split."""

from __future__ import annotations

import json

import pytest

from evals import dependency_eval as dep

RANKINGS = {
    ("q001", "How does it rank?"): {
        "key": "q001/q2",
        "qid": "q001",
        "rankings": {"hybrid": [[1, 0.9], [2, 0.8], [3, 0.7], [4, 0.6], [5, 0.5], [6, 0.4]]},
    },
}


def _runs(prior_query="ColBERT ranking", chunk_ids=(1, 7, 8, 4, 5)):
    worker = {"sub_question": "How does it rank?", "prior_query": prior_query,
              "chunk_ids": list(chunk_ids)}  # fmt: skip
    plain = {"sub_question": "What is it?", "prior_query": None, "chunk_ids": [1]}
    return {"run-on": [{"id": "q001", "workers": [plain, worker]}]}


def test_only_rewritten_sub_questions_are_compared():
    (item,) = dep.rewritten(_runs(), RANKINGS)
    assert item == {"run": "run-on", "key": "q001/q2", "qid": "q001",
                    "base": [1, 2, 3, 4, 5], "new": [1, 7, 8, 4, 5]}  # fmt: skip
    assert dep.rewritten(_runs(prior_query=None), RANKINGS) == []


def test_chunks_without_a_label_are_found_for_grading():
    items = dep.rewritten(_runs(), RANKINGS)
    assert dep.unlabelled(items, {"q001/q2": {1: 2, 7: 0}}) == {"q001/q2": [4, 5, 8]}
    assert dep.unlabelled(items, {"q001/q2": dict.fromkeys([1, 4, 5, 7, 8], 1)}) == {}


def test_extra_labels_merge_with_the_pool_labels():
    assert dep.merged({"k": {1: 2}}, {"k": {7: 1}, "j": {3: 0}}) == {"k": {1: 2, 7: 1}, "j": {3: 0}}


def test_the_rewrite_is_scored_against_the_query_as_asked():
    items = dep.rewritten(_runs(), RANKINGS)
    grades = {"q001/q2": {1: 2, 2: 0, 3: 0, 4: 0, 5: 0, 7: 2, 8: 2}}
    rows = dep.retrieval_rows(items, grades)["run-on"]
    assert (rows["n"], rows["changed"], rows["unscored"]) == (1, 1, 0)
    q = rows["per_q"]["q001"]
    # Relevant: 1, 7, 8. As asked the top 5 holds 1 of them, rewritten all 3.
    assert q["base"] == pytest.approx([1 / 3]) and q["recall"] == pytest.approx([2 / 3])
    assert "| `run-on` | 1 | 100% | 0.333 | +0.667" in dep.retrieval_table({"run-on": rows})


def test_the_placebo_split_separates_questions_the_flag_can_change(tmp_path):
    def result(name, on, scores):
        data = {
            "run": {"settings": {"dependency_passing": on}},
            "questions": [{"id": q, "metrics": {"correctness": s}} for q, s in scores.items()],
        }
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data))
        return path

    paths = [
        result("off", False, {"a": 0.5, "b": 0.5, "c": 1.0}),
        result("on", True, {"a": 1.0, "b": 0.75, "c": 1.0}),
    ]
    by_arm = dep.correctness_by_arm(paths)
    assert by_arm[True] == {"a": 1.0, "b": 0.75, "c": 1.0}
    table = dep.placebo_table(by_arm, {"a": True, "b": True, "c": False})
    assert "| with a dependent sub-question (the flag can change them) | 2 | +0.375" in table
    assert "| without one (the flag changes nothing: run-to-run noise) | 1 | +0.000" in table
