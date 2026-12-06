"""
Citation metrics. Recall and invalid markers are computed by code alone;
precision reuses the faithfulness judge's per-sentence verdicts, so it costs
no extra judge calls.

  citation_recall      share of the question's must_cite_sources whose domain
                       the answer actually cites. Only for questions that list
                       required sources: the rest get None, not a free 1.0.
  citation_precision   share of (sentence, cited source) pairs where that
                       source supports that sentence, over judged claims.
  invalid_marker_rate  share of the answer's markers that point at no source:
                       [0], or a number above the source count.

Markers are read from the answer's sentences (evals/claims.py), so the
trailing "[1] https://..." source list doesn't count as citing everything.
"""

from __future__ import annotations

from urllib.parse import urlparse

from evals.claims import cited_numbers, split_sentences


def domain(url: str) -> str:
    """'https://www.sbert.net/docs' -> 'sbert.net'."""
    return urlparse(url).netloc.lower().removeprefix("www.")


def _same_site(got: str, want: str) -> bool:
    """docs.ragas.io counts for ragas.io, and the other way round."""
    return got == want or got.endswith("." + want) or want.endswith("." + got)


def markers(row: dict) -> list[int]:
    """Every citation marker in the answer's sentences, repeats included."""
    return [n for sentence in split_sentences(row["answer"]) for n in cited_numbers(sentence)]


def cited_urls(row: dict) -> list[str]:
    """URLs of the sources the answer cites at least once."""
    numbers = set(markers(row))
    return [s["url"] for s in row["sources"] if s["n"] in numbers]


def citation_recall(row: dict) -> float | None:
    want = {domain(u) for u in row.get("must_cite_sources") or []}
    if not want:
        return None
    got = {domain(u) for u in cited_urls(row)}
    return sum(any(_same_site(g, w) for g in got) for w in want) / len(want)


def invalid_marker_rate(row: dict) -> float | None:
    found = markers(row)
    if not found:
        return None
    valid = {s["n"] for s in row["sources"]}
    return sum(n not in valid for n in found) / len(found)


def citation_precision(verdicts: list[dict]) -> float | None:
    """Supported (sentence, source) pairs over cited pairs, for judged claims.

    A pair whose marker points at no source counts as unsupported.
    """
    pairs = supported = 0
    for v in verdicts:
        if v.get("status") != "judged" or not v.get("claim"):
            continue
        for n in v["cites"]:
            pairs += 1
            supported += n in v["supported_by"]
    return supported / pairs if pairs else None
