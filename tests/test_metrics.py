"""Tests for the deterministic eval metrics (the LLM-judged ones are tested with fakes in S5)."""

from __future__ import annotations

import pytest

from evals.metrics import citation_accuracy, extract_cited_markers


@pytest.mark.parametrize(
    "text,expected",
    [
        ("No citations here.", []),
        ("", []),
        (None, []),
        ("RRF fuses rankings [1]. BM25 is sparse [2][1].", [1, 2]),
        ("Two sources agree [1, 3]; another says [2;4].", [1, 2, 3, 4]),
        ("A range of sources [2-4] and an en dash [6–7].", [2, 3, 4, 6, 7]),
        ("Mixed group [1, 3-5].", [1, 3, 4, 5]),
        ("Double digits [10] and [12].", [10, 12]),
        ("A typo range [1-9999] stays two markers.", [1, 9999]),
        ("Not citations: [a], [], [1.5], list[0] is code.", [0]),
    ],
)
def test_extract_cited_markers(text, expected):
    assert extract_cited_markers(text) == expected


def test_citation_accuracy_matches_on_domain_only():
    report = ["https://www.arXiv.org/abs/2005.11401", "https://sbert.net/docs/cross_encoder"]
    must_cite = ["https://arxiv.org/abs/9999.0000", "https://www.sbert.net"]
    assert citation_accuracy(report, must_cite) == 1.0


def test_citation_accuracy_is_the_fraction_of_required_domains_found():
    report = ["https://arxiv.org/abs/1", "https://blog.example.com/post"]
    must_cite = ["https://arxiv.org/abs/2", "https://pinecone.io/learn", "https://www.sbert.net"]
    assert citation_accuracy(report, must_cite) == pytest.approx(1 / 3)


def test_citation_accuracy_counts_each_required_domain_once():
    must_cite = ["https://arxiv.org/abs/1", "https://arxiv.org/abs/2"]
    assert citation_accuracy(["https://arxiv.org/abs/3"], must_cite) == 1.0


def test_citation_accuracy_with_no_sources_is_zero():
    assert citation_accuracy([], ["https://arxiv.org/abs/1"]) == 0.0


def test_citation_accuracy_without_required_sources_is_one():
    # Current behaviour, and a known flaw: 28 of the 50 dataset rows have no
    # must_cite_sources and score a free 1.0. S5 averages only over rows that
    # have required sources.
    assert citation_accuracy(["https://arxiv.org/abs/1"], []) == 1.0
