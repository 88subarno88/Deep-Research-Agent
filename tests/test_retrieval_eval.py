"""Retrieval-only eval: the pool, the relevance labels."""

from __future__ import annotations

import json
import math
import re

import pytest

from evals import retrieval_eval as rv
from evals.judge import Judge
from evals.labelling import read_jsonl
from src.memory.retrieval import RetrievalResult, Retrieved
from tests.fakes import FakeLLM

PLANS = [
    {
        "id": "q1",
        "question": "What is RRF?",
        "subquestions": [
            {"id": "sq1", "question": "Define RRF", "depends_on": []},
            {"id": "sq2", "question": "Who proposed RRF", "depends_on": ["sq1"]},
        ],
    },
    {"id": "q2", "question": "What is BM25?", "subquestions": [
        {"id": "sq1", "question": "Define BM25", "depends_on": []}]},
]  # fmt: skip


def test_every_subquestion_becomes_an_item():
    items = rv.subquestions(PLANS)
    assert [i["key"] for i in items] == ["q1/sq1", "q1/sq2", "q2/sq1"]
    assert items[1] == {
        "key": "q1/sq2",
        "qid": "q1",
        "question": "What is RRF?",
        "subquestion": "Who proposed RRF",
    }


class FakeRetriever:
    """Each strategy returns its own fixed ids."""

    ids = {"dense_only": [1, 2, 3], "hybrid": [2, 4], "rerank": [5, 1]}

    def __init__(self):
        self.calls = []

    async def retrieve(self, query, strategy):
        self.calls.append((query, strategy))
        chunks = [Retrieved(i, "text", "https://x.example", "t", 1 / (n + 1))
                  for n, i in enumerate(self.ids[strategy])]  # fmt: skip
        return RetrievalResult(chunks=chunks, strategy=strategy)


async def test_pool_keeps_ids_and_scores_and_resumes(tmp_path):
    out = tmp_path / "rankings.jsonl"
    items = rv.subquestions(PLANS)
    retriever = FakeRetriever()
    await rv.pool(retriever, items[:1], out)
    await rv.pool(retriever, items, out)
    rows = read_jsonl(out)
    assert [r["key"] for r in rows] == ["q1/sq1", "q1/sq2", "q2/sq1"]
    assert len(retriever.calls) == 3 * len(rv.STRATEGIES)  # q1/sq1 not ranked twice
    assert rows[0]["rankings"]["hybrid"] == [[2, 1.0], [4, 0.5]]
    assert "text" not in out.read_text()  # no chunk text is saved
    # The union, in first-seen order: dense, then hybrid's new ones, then rerank's.
    assert rv.pooled_ids(rows[0]) == [1, 2, 3, 4, 5]


def test_the_shuffle_depends_only_on_the_subquestion():
    ids = list(range(1, 21))
    a = rv.shuffled("q1/sq1", ids)
    assert a == rv.shuffled("q1/sq1", list(reversed(ids)))  # not on the pool's order
    assert sorted(a) == ids and a != ids
    assert a != rv.shuffled("q1/sq2", ids)


def _row(key="q1/sq1", ids=(10, 20, 30)):
    ids = list(ids)
    return {"key": key, "qid": key.split("/")[0], "question": "Q?", "subquestion": "SQ?",
            "rankings": {s: [[i, 0.5] for i in ids] for s in rv.STRATEGIES}}  # fmt: skip


def _chunks(ids):
    return {i: {"content": f"content of {i}", "title": None} for i in ids}


def _grade_by_content(prompt: str) -> dict:
    """Grade 2 for chunk 20, 1 for 30, 0 otherwise, wherever they were shuffled to."""
    passages = re.findall(r"\[(\d+)\] Untitled\ncontent of (\d+)", prompt)
    want = {"20": 2, "30": 1}
    return {"grades": [{"n": int(n), "grade": want.get(cid, 0)} for n, cid in passages]}


async def test_grades_map_back_to_chunk_ids_through_the_shuffle():
    judge = Judge("ollama", "fake", FakeLLM(_grade_by_content))
    grades = await rv.grade_pool(judge, _row(), _chunks([10, 20, 30]))
    assert grades == {10: 0, 20: 2, 30: 1}
    call = judge.llm.calls[0]
    assert call["system"] == rv.GRADER_SYSTEM
    assert "SUB-QUESTION: SQ?" in call["prompt"]


@pytest.mark.parametrize(
    "numbers",
    [[1, 2], [1, 2, 2], [1, 2, 3, 4], [0, 1, 2]],
    ids=["skipped", "twice", "invented", "zero-based"],
)
async def test_incomplete_grades_are_rejected(numbers):
    reply = {"grades": [{"n": n, "grade": 1} for n in numbers]}
    judge = Judge("ollama", "fake", FakeLLM(reply))
    with pytest.raises(rv.IncompleteGrades):
        await rv.grade_pool(judge, _row(), _chunks([10, 20, 30]))


def test_the_check_sample_is_a_fixed_fifth():
    rows = [_row(f"q{i}/sq1") for i in range(254)]
    sample = rv.check_sample(rows)
    assert len(sample) == 51
    assert sample == rv.check_sample(list(reversed(rows)))  # not on the file's order
    assert [r["key"] for r in sample] == sorted(r["key"] for r in sample)
    assert sample == rv.check_sample(rows)


def test_label_files_are_named_by_judge():
    judge = Judge("claude-code", "claude-haiku-5-5", FakeLLM({}))
    assert rv.labels_path(judge).name == "qrels_v1__claude-code-claude-haiku-5-5.jsonl"
    assert rv.labels_path(judge, check=True).name.endswith("__check.jsonl")


async def test_labelling_resumes_retries_failures_and_keeps_no_text(tmp_path, monkeypatch):
    monkeypatch.setattr(rv, "git_state", lambda: {"commit": "c0ffee", "dirty": False})

    async def fetch(store, ids):
        return _chunks(ids)

    monkeypatch.setattr(rv, "fetch_chunks", fetch)
    rows = [_row("q1/sq1"), _row("q1/sq2"), _row("q2/sq1")]
    out = tmp_path / "qrels.jsonl"

    def flaky(prompt):  # the second sub-question gets an incomplete reply once
        if "q1/sq2-bad" in prompt:
            return {"grades": [{"n": 1, "grade": 0}]}
        return _grade_by_content(prompt)

    rows[1]["subquestion"] = "q1/sq2-bad"
    judge = Judge("ollama", "fake", FakeLLM(flaky))
    assert await rv.label(judge, rows, store=None, out=out) == (2, 1)
    assert sorted(r["key"] for r in read_jsonl(out)) == ["q1/sq1", "q2/sq1"]

    rows[1]["subquestion"] = "SQ?"
    judge = Judge("ollama", "fake", FakeLLM(_grade_by_content))
    assert await rv.label(judge, rows, store=None, out=out) == (1, 0)
    assert len(judge.llm.calls) == 1  # only the one that failed

    records = {r["key"]: r for r in read_jsonl(out)}
    assert records["q1/sq2"]["grades"] == {"10": 0, "20": 2, "30": 1}
    assert records["q1/sq2"]["judge"] == "ollama/fake"
    assert records["q1/sq2"]["commit"] == "c0ffee"
    assert records["q1/sq2"]["cost"]["llm_calls"] == 1
    assert "content of" not in out.read_text()
    assert all(json.loads(line) for line in out.read_text().splitlines())


# ---- the report ----


def test_scores_of_one_ranking():
    grades = {1: 0, 2: 2, 3: 1, 4: 0, 5: 0, 6: 0, 7: 1}
    s = rv.scores([1, 2, 4, 5, 6, 3, 7], grades, min_grade=1)
    assert s["recall"] == pytest.approx(1 / 3)  # 2 of {2, 3, 7} in the top 5
    assert s["mrr"] == pytest.approx(1 / 2)
    dcg = 3 / math.log2(3)  # grade 2 at rank 2
    ideal = 3 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert s["ndcg"] == pytest.approx(dcg / ideal)
    assert rv.scores([2, 3, 7, 1, 4], grades)["ndcg"] == pytest.approx(1.0)
    assert rv.scores([1, 4, 5], {1: 0, 4: 1, 5: 1}) is None  # nothing graded 2
    assert rv.scores([1, 4], {1: 0, 4: 0, 9: 2})["mrr"] == 0.0
    assert rv.scores([1, 2], grades)["recall"] == 1.0  # the only 2 is found
    # Capped: with 7 relevant chunks, 5 of them in the top 5 is full recall.
    many = {i: 2 for i in range(1, 8)}
    assert rv.scores([1, 2, 3, 4, 5], many)["recall"] == 1.0
    assert rv.scores([1, 2, 3, 99, 98], many | {99: 0, 98: 0})["recall"] == pytest.approx(3 / 5)


def _ranked(key, order):
    return {"key": key, "qid": key.split("/")[0],
            "rankings": {"dense_only": [[i, 0.0] for i in order],
                         "hybrid": [[i, 0.0] for i in reversed(order)],
                         "rerank": [[i, 0.0] for i in order]}}  # fmt: skip


def test_report_averages_subquestions_within_a_question():
    rankings = [_ranked("q1/sq1", [1, 2]), _ranked("q1/sq2", [3, 4]), _ranked("q2/sq1", [5, 6]),
                _ranked("q3/sq1", [7, 8])]  # fmt: skip
    qrels = {"q1/sq1": {1: 2, 2: 0}, "q1/sq2": {3: 0, 4: 2}, "q2/sq1": {5: 0, 6: 0}}
    pq = rv.per_question(rankings, qrels)
    assert pq["dense_only"]["q1"]["mrr"] == pytest.approx((1 + 1 / 2) / 2)
    assert set(pq["dense_only"]) == {"q1"}  # q2: nothing relevant; q3: not labelled
    text = rv.report(rankings, qrels, {"q1": "definition"}, "ollama/fake")
    assert "3 of 4 sub-questions labelled" in text
    assert "1 sub-questions have no relevant chunk" in text
    assert "| dense_only | 1 |" in text and "hybrid - dense_only" in text


def test_label_agreement_between_two_models():
    a = {"k1": {1: 2, 2: 0, 3: 1}, "k2": {4: 0}}
    b = {"k1": {1: 2, 2: 1, 3: 1}}
    ag = rv.label_agreement(a, b)
    assert (ag["subquestions"], ag["chunks"]) == (1, 3)
    assert ag["exact"] == pytest.approx(2 / 3)
    assert ag["confusion"][(0, 1)] == 1
    rankings = [_ranked("k1/x", [1, 2, 3]) | {"key": "k1"}]
    text = rv.agreement_section(a, b, rankings, ("haiku", "sonnet"))
    assert "not with people" in text and "| haiku |" in text and "| sonnet |" in text


# ---- the memory-hit threshold ----


def test_auc_counts_pairs_ordered_correctly():
    assert rv.auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert rv.auc([0.1], [0.9]) == 0.0
    assert rv.auc([0.5], [0.5]) == 0.5  # a tie counts half
    assert rv.auc([0.9, 0.3], [0.5]) == 0.5
    assert rv.auc([], [0.5]) is None


def test_the_threshold_is_where_chunks_above_it_answer_often_enough():
    # Chunk scores: graded-2 chunks score 0.8+, the rest 0.6-0.75.
    grades = {i: 2 for i in range(1, 6)} | {i: 0 for i in range(6, 10)}
    dense = {i: 0.80 + 0.01 * i for i in range(1, 6)} | {6: 0.60, 7: 0.70, 8: 0.75, 9: 0.65}
    order = sorted(dense, key=dense.get, reverse=True)
    rankings = [
        {"key": "q1/sq1", "qid": "q1", "rankings": {"dense_only": [[i, dense[i]] for i in order]}}
    ]
    rows = rv.threshold_rows(rankings, {"q1/sq1": grades}, {"q1/sq1": dense}, [0.6, 0.7, 0.76, 0.8])
    by_t = {r["threshold"]: r for r in rows}
    assert by_t[0.6]["strong"] == 9 and by_t[0.6]["precision"] == pytest.approx(5 / 9)
    assert by_t[0.76]["precision"] == 1.0
    # The 5th best dense score is 0.81, so the rule fires up to 0.81 with a perfect top 5.
    assert by_t[0.8]["fires"] == 1.0 and by_t[0.8]["top_k_precision"] == 1.0
    assert (by_t[0.76]["tpr"], by_t[0.76]["fpr"]) == (1.0, 0.0)
    assert rv.choose_threshold(rows) == 0.76  # all graded-2 chunks above, none of the rest
    text = rv.threshold_report(rankings, {"q1/sq1": grades}, {"q1/sq1": dense}, current=0.8)
    assert "AUC 1.00" in text and "(current)" in text


# ---- the mini corpus for the CI gate ----


def test_the_mini_corpus_hides_words_but_keeps_their_positions():
    from evals.retrieval_gate import FILLER, hashed_text, positions, token

    tsv = "'bi-encod':5 'bi':6 'encod':7,11 'cross':9 'it''s':2A 'cat':1"
    assert positions(tsv)[7] == ["encod"] and positions(tsv)[2] == ["it's"]
    words = hashed_text(b"k" * 32, tsv).split()
    assert len(words) == 11 and words[2] == FILLER  # position 3 held a stop word
    assert words[6] == words[10] == token(b"k" * 32, "encod")  # the same word, the same token
    assert words[6] != token(b"another key" * 3, "encod")
    assert "encod" not in " ".join(words)


def test_a_rotation_keeps_cosine_similarity():
    np = pytest.importorskip("numpy")
    from evals.retrieval_gate import random_rotation, rotate

    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(384), rng.standard_normal(384)
    r = random_rotation(384, seed=1)
    ra, rb = np.array(rotate(r, a)), np.array(rotate(r, b))
    cos = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    assert ra @ rb / np.linalg.norm(ra) / np.linalg.norm(rb) == pytest.approx(cos, abs=1e-4)
    assert not np.allclose(ra, a, atol=0.1)


def test_the_committed_mini_corpus_is_consistent():
    from evals import retrieval_gate as gate

    chunks, fixture = gate.load_fixture()
    ids = {c["id"] for c in chunks}
    assert len(ids) == len(chunks) == gate.SIZE
    assert all(len(c["embedding"]) == 384 for c in chunks)
    # Only hashes and filler: no readable words.
    assert all(set(c["text"].split()) <= {gate.FILLER} | {w for w in c["text"].split()
               if re.fullmatch(r"h[0-9a-f]{11}0", w)} for c in chunks)  # fmt: skip
    assert len({q["qid"] for q in fixture["queries"]}) == gate.QUESTIONS
    for q in fixture["queries"]:
        assert {int(i) for i in q["grades"]} <= ids
        assert any(g >= rv.MIN_GRADE for g in q["grades"].values())
        assert all(re.fullmatch(r"h[0-9a-f]{11}0|the", w) for w in q["query"].split())
    assert set(json.loads(gate.EXPECTED_PATH.read_text())) == set(gate.STRATEGIES)
