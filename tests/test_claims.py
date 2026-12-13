"""Splitting answers into judged sentences, deterministically."""

from __future__ import annotations

import pytest

from src.claims import cited_numbers, map_sentences, split_sentences


def test_plain_sentences_with_markers():
    answer = "RRF fuses rankings [1]. It needs no score calibration [2]. k is often 60 [1, 3]."
    assert split_sentences(answer) == [
        "RRF fuses rankings [1].",
        "It needs no score calibration [2].",
        "k is often 60 [1, 3].",
    ]


def test_a_marker_after_the_full_stop_stays_with_its_sentence():
    assert split_sentences("RRF fuses rankings. [1] It is simple. [2][3]") == [
        "RRF fuses rankings. [1]",
        "It is simple. [2][3]",
    ]


def test_the_sources_list_and_headings_are_left_out():
    answer = """# Reciprocal Rank Fusion

RRF fuses rankings [1].

## How it works
- Each list contributes 1/(k + rank) [2].
- **Scores** are summed [2].

Sources:
1. https://a.example
2. https://b.example
"""
    assert split_sentences(answer) == [
        "RRF fuses rankings [1].",
        "Each list contributes 1/(k + rank) [2].",
        "Scores are summed [2].",
    ]


@pytest.mark.parametrize("heading", ["Sources", "**Sources:**", "## References", "References:"])
def test_source_list_headings(heading):
    assert split_sentences(f"A fact [1].\n\n{heading}\n[1] https://a.example") == ["A fact [1]."]


def test_abbreviations_and_decimals_do_not_split():
    answer = "Dense models (e.g. BGE) score 0.85 on average, i.e. well [1]. Smith et al. agree [2]."
    assert split_sentences(answer) == [
        "Dense models (e.g. BGE) score 0.85 on average, i.e. well [1].",
        "Smith et al. agree [2].",
    ]


def test_bare_url_lines_and_rules_are_dropped():
    assert split_sentences("A fact [1].\n---\nhttps://a.example\n[2] https://b.example") == [
        "A fact [1]."
    ]


def test_empty_answer():
    assert split_sentences("") == [] and split_sentences(None) == []


def test_splitting_is_deterministic():
    answer = "One [1]. Two [2]! Three? Four [3]."
    assert (
        split_sentences(answer)
        == split_sentences(answer)
        == [
            "One [1].",
            "Two [2]!",
            "Three?",
            "Four [3].",
        ]
    )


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
def test_cited_numbers(text, expected):
    assert cited_numbers(text) == expected


def test_map_sentences_rewrites_sentences_and_keeps_the_layout():
    answer = (
        "# Title\n\n"
        "RRF fuses rankings [1]. It needs no scores.\n"
        "  - **BM25** is sparse. [2] Dense is not.\n"
        "---\n"
        "Sources:\n"
        "[1] https://a.example. Not a sentence to touch.\n"
    )
    seen: list[str] = []
    out = map_sentences(answer, lambda s: seen.append(s) or s.upper())
    assert seen == [
        "RRF fuses rankings [1].",
        "It needs no scores.",
        "**BM25** is sparse. [2]",
        "Dense is not.",
    ]
    assert out.split("\n") == [
        "# Title",
        "",
        "RRF FUSES RANKINGS [1]. IT NEEDS NO SCORES.",
        "  - **BM25** IS SPARSE. [2] DENSE IS NOT.",
        "---",
        "Sources:",
        "[1] https://a.example. Not a sentence to touch.",
        "",
    ]
    # Unchanged sentences give back the same sentences to the judge.
    assert split_sentences(map_sentences(answer, lambda s: s)) == split_sentences(answer)
