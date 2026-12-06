"""Citation metrics: recall and invalid markers by code, precision from judge verdicts."""

from __future__ import annotations

import pytest

from evals.citations import (
    citation_precision,
    citation_recall,
    cited_urls,
    domain,
    invalid_marker_rate,
)
from tests.eval_fixtures import output

SOURCES = [
    ("https://www.sbert.net/docs/cross_encoder", ["x"]),
    ("https://arxiv.org/abs/2005.11401", ["y"]),
    ("https://blog.example.com/post", ["z"]),
]


def _row(answer, must_cite=()):
    return output("q1", answer, sources=SOURCES, must_cite_sources=list(must_cite))


def test_domain_drops_www_and_path():
    assert domain("https://www.SBERT.net/docs") == "sbert.net"


def test_only_sources_the_answer_cites_count():
    row = _row("Cross-encoders rerank [1].\n\nSources:\n[1] a\n[2] b\n[3] c")
    assert cited_urls(row) == ["https://www.sbert.net/docs/cross_encoder"]


def test_recall_is_the_share_of_required_sites_cited():
    row = _row(
        "Cross-encoders rerank [1]. RAG retrieves [3].", ["https://sbert.net", "https://arxiv.org"]
    )
    assert citation_recall(row) == 0.5


def test_a_listed_but_uncited_source_does_not_count_for_recall():
    # arxiv is in the source list but no sentence cites [2].
    assert citation_recall(_row("Cross-encoders rerank [1].", ["https://arxiv.org/abs/1"])) == 0.0


def test_subdomains_match_the_required_site():
    row = output(
        "q1",
        "Ragas has faithfulness [1].",
        sources=[("https://docs.ragas.io/en", ["x"])],
        must_cite_sources=["https://ragas.io"],
    )
    assert citation_recall(row) == 1.0


def test_no_required_sources_means_no_recall_score():
    # The old harness scored these a free 1.0.
    assert citation_recall(_row("Cross-encoders rerank [1].")) is None


@pytest.mark.parametrize(
    "answer,rate",
    [
        ("A [1]. B [2, 3].", 0.0),
        ("A [1]. B [4]. C [0]. D [2].", 0.5),
        ("No markers at all.", None),
    ],
)
def test_invalid_marker_rate(answer, rate):
    assert invalid_marker_rate(_row(answer)) == rate


def _verdict(cites, supported_by, claim=True, status="judged"):
    return {"cites": cites, "supported_by": supported_by, "claim": claim, "status": status}


def test_precision_counts_sentence_source_pairs():
    verdicts = [
        _verdict([1, 2], [1]),  # one of two cited sources supports it
        _verdict([3], [3]),
        _verdict([], []),  # uncited claim: no pairs (faithfulness counts it)
        _verdict([2], [], claim=False),  # not a claim: skipped
        _verdict([1], [], status="failed"),  # unjudged: skipped
    ]
    assert citation_precision(verdicts) == pytest.approx(2 / 3)


def test_precision_without_cited_claims_is_none():
    assert citation_precision([]) is None
    assert citation_precision([_verdict([], [])]) is None
