"""The claim verifier: what it checks, the citations it adds, what it leaves."""

from __future__ import annotations

import pytest

from src.agents.synthesizer import Report
from src.agents.verifier import (
    NLI_BATCH,
    CrossEncoderNli,
    add_citation,
    check,
    plain,
    verify,
    windows,
)
from src.claims import cited_numbers, split_sentences
from src.config import settings
from src.memory.store import Retrieved

A, B = "https://a.example", "https://b.example"


class KeywordNli:
    """Entails when every word of the hypothesis is in the premise."""

    def __init__(self):
        self.calls: list[list[tuple[str, str]]] = []

    def entailment(self, pairs):
        self.calls.append(pairs)
        words = lambda t: set(t.lower().rstrip(".").replace(",", "").split())  # noqa: E731
        return [1.0 if words(h) <= words(p) else 0.0 for p, h in pairs]


def report(text: str) -> Report:
    context = [
        Retrieved(1, "Fusion sums reciprocal ranks. The constant k is sixty here.", A, "A", 1.0),
        Retrieved(2, "Rerankers read the query and passage together.", B, "B", 0.9),
    ]
    return Report(text=text, sources=[A, B], context=context)


def test_a_sentence_its_source_entails_is_verified_and_unchanged():
    text, v = check(report("The constant k is sixty here [1]."), KeywordNli())
    assert text == "The constant k is sixty here [1]."
    (s,) = v.sentences
    assert (s.status, s.cites, s.added) == ("verified", [1], None)


def test_an_uncited_sentence_gets_the_source_that_entails_it():
    text, v = check(report("Rerankers read the query and passage together."), KeywordNli())
    assert text == "Rerankers read the query and passage together [2]."
    assert (v.sentences[0].status, v.sentences[0].added) == ("cited", 2)


def test_a_wrong_citation_is_kept_and_the_right_one_added():
    text, v = check(report("Rerankers read the query and passage together [1]."), KeywordNli())
    assert text == "Rerankers read the query and passage together [1, 2]."
    assert v.sentences[0].cites == [1, 2]


def test_an_unsupported_sentence_stays_and_is_marked_unverified():
    text, v = check(report("Fusion was invented on the moon [1]."), KeywordNli())
    assert text == "Fusion was invented on the moon [1]."
    assert v.sentences[0].status == "unverified"
    assert v.counts() == {"verified": 0, "cited": 0, "unverified": 1}


def test_the_layout_survives_and_short_lines_are_not_checked():
    answer = (
        "## Answer\n\n"
        "- **Rerankers** read the query and passage together. In short:\n"
        "- The constant k is sixty here [1].\n\n"
        "Sources\n[1] https://a.example\n"
    )
    text, v = check(report(answer), KeywordNli())
    assert text == answer.replace("together.", "together [2].")
    assert [s.status for s in v.sentences] == ["cited", "verified"]  # "In short:" skipped
    # The judge's units read the same, with the marker the verifier added.
    assert [cited_numbers(s) for s in split_sentences(text)] == [[2], [], [1]]


def test_premises_are_windows_of_passage_sentences(monkeypatch):
    monkeypatch.setattr(settings, "verify_window", 2)
    nli = KeywordNli()
    check(report("The constant k is sixty here [1]."), nli)
    premises = {p for p, _ in nli.calls[0]}
    assert premises == {
        "Fusion sums reciprocal ranks.",
        "The constant k is sixty here.",
        "Fusion sums reciprocal ranks. The constant k is sixty here.",
    }
    assert windows("One sentence only.", 3) == ["One sentence only."]


def test_only_sentences_their_sources_miss_are_searched_further():
    nli = KeywordNli()
    check(report("The constant k is sixty here [1]. Fusion was invented on the moon [1]."), nli)
    first, second = nli.calls
    assert {h for _, h in first} == {
        "The constant k is sixty here.",
        "Fusion was invented on the moon.",
    }
    # The miss is tried against source 2 only: source 1 already failed.
    assert {h for _, h in second} == {"Fusion was invented on the moon."}
    assert all(p.startswith("Rerankers") for p, _ in second)


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("It works.", "It works [3]."),
        ("It works [1].", "It works [1, 3]."),
        ("It works [1, 10].", "It works [1, 3, 10]."),
        ("It works. [1]", "It works. [1, 3]"),
        ("It works [2-4].", "It works [2-4] [3]."),
        ('He said "it works."', 'He said "it works [3]."'),
        ("It works", "It works [3]"),
    ],
)
def test_where_an_added_citation_goes(sentence, expected):
    assert add_citation(sentence, 3) == expected


def test_plain_drops_markers_and_bold():
    assert plain("**RRF** sums ranks [1, 2]. ") == "RRF sums ranks."


async def test_a_report_without_passages_is_left_alone():
    closed = Report(text="From memory.", sources=[])
    assert await verify(closed, KeywordNli()) is closed
    assert closed.verification is None


async def test_verify_fills_in_the_report():
    r = await verify(report("Rerankers read the query and passage together."), KeywordNli())
    assert r.text.endswith("[2].")
    assert r.verification.to_dict()["counts"] == {"verified": 0, "cited": 1, "unverified": 0}


class BrokenNli:
    def entailment(self, pairs):
        raise RuntimeError("CUDA out of memory")


async def test_a_failed_check_sends_the_answer_out_unchecked():
    r = report("Rerankers read the query and passage together.")
    out = await verify(r, BrokenNli())
    assert out.text == "Rerankers read the query and passage together."
    assert out.verification is None


class TightModel:
    """Runs out of memory on any pass of more than one pair."""

    def __init__(self):
        self.batches: list[int] = []

    def predict(self, pairs, apply_softmax, batch_size, show_progress_bar):
        self.batches.append(batch_size)
        if batch_size > 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 94.00 MiB.")
        return [[0.1, 0.8, 0.1] for _ in pairs]


def nli_with(model) -> CrossEncoderNli:
    nli = object.__new__(CrossEncoderNli)  # no model download in a test
    nli.device, nli.model, nli.index, nli.batch = "cpu", model, 1, NLI_BATCH
    return nli


def test_out_of_memory_halves_the_batch_until_it_fits_and_keeps_it():
    model = TightModel()
    nli = nli_with(model)
    assert nli.entailment([("p", "h"), ("p2", "h2")]) == [0.8, 0.8]
    assert model.batches == [NLI_BATCH, 8, 4, 2, 1]
    nli.entailment([("p", "h")])
    assert model.batches[-1] == 1  # the next call starts where it fits


def test_out_of_memory_at_one_pair_is_raised():
    class Full:
        def predict(self, *a, **k):
            raise RuntimeError("CUDA out of memory")

    nli = nli_with(Full())
    nli.batch = 1
    with pytest.raises(RuntimeError):
        nli.entailment([("p", "h")])


def test_other_errors_are_not_retried():
    class Broken:
        def predict(self, *a, **k):
            raise ValueError("bad input")

    with pytest.raises(ValueError):
        nli_with(Broken()).entailment([("p", "h")])


def test_only_the_windows_sharing_the_most_words_are_scored(monkeypatch):
    monkeypatch.setattr(settings, "verify_window", 1)
    monkeypatch.setattr(settings, "verify_candidates", 1)
    nli = KeywordNli()
    text, v = check(report("The constant k is sixty here."), nli)
    assert text == "The constant k is sixty here [1]."
    (pairs,) = [p for p in nli.calls if p]  # the claim cites nothing: one search
    assert pairs == [("The constant k is sixty here.", "The constant k is sixty here.")]
