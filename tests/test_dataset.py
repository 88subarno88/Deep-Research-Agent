"""The eval dataset itself: ids, types, reference answers and URLs."""

from __future__ import annotations

from collections import Counter

import pytest

from evals.dataset import DATASET_PATH, QUESTION_TYPES, load_dataset, validate_dataset

ROWS = load_dataset(DATASET_PATH)


def test_the_dataset_is_valid():
    assert validate_dataset(ROWS) == []


def test_every_row_has_a_permanent_id():
    # load_dataset only fills in missing ids; the file must carry its own.
    raw_ids = [r["id"] for r in ROWS]
    assert all(i.startswith("q") and i[1:].isdigit() for i in raw_ids)
    assert len(set(raw_ids)) == len(raw_ids)


def test_the_mix_of_question_types():
    counts = Counter(r["type"] for r in ROWS)
    assert set(counts) == set(QUESTION_TYPES)
    assert counts["multi_hop"] + counts["comparison"] >= 30
    assert 5 <= counts["unanswerable"] <= 15


def test_unanswerable_references_say_so():
    for row in ROWS:
        if row["type"] == "unanswerable":
            # The correctness rubric scores "the sources don't cover this" as 5
            # only when the reference says the question can't be answered.
            assert row["ground_truth"].startswith("Unanswerable"), row["id"]


def _row(**fields):
    return {"id": "x", "type": "definition", "question": "q", "ground_truth": "a"} | fields


@pytest.mark.parametrize(
    "row,problem",
    [
        ({"type": "definition", "question": "q", "ground_truth": "a"}, "no id"),
        (_row(type="trivia"), "type 'trivia'"),
        (_row(ground_truth=" "), "empty ground_truth"),
        (_row(must_cite_sources=["arxiv.org/abs/1"]), "bad URL"),
        (_row(references=["https://a example"]), "bad URL"),
        (
            _row(type="unanswerable", must_cite_sources=["https://a.example"]),
            "can't require sources",
        ),
    ],
)
def test_validation_catches_bad_rows(row, problem):
    (message,) = validate_dataset([row])
    assert problem in message


def test_duplicate_ids_are_caught():
    row = {"id": "x", "type": "definition", "question": "q", "ground_truth": "a"}
    assert any("duplicate" in p for p in validate_dataset([row, dict(row)]))
