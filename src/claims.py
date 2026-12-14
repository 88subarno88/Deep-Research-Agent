"""
Split an answer into the sentences the judge checks one by one.

Done with code, not an LLM, so the units are deterministic: the hand labels
for judge calibration (S10) cover exactly the same sentences. The agent's
claim verifier (src/agents/verifier.py) checks the same units.

Left out: headings, horizontal rules, and the "Sources" list the synthesizer
appends (URLs, not claims). Markdown bullets and emphasis are removed. A
citation marker written after the full stop ("... fusion. [2] Next ...")
stays with the sentence it follows.
"""

from __future__ import annotations

import re
from collections.abc import Callable

# A citation marker: [1], [1, 3], [2;4], [2-4], [1, 3-5].
_MARKER = re.compile(r"\[(\d+(?:\s*[,;\-–]\s*\d+)*)\]")
_MAX_RANGE = 50  # a range like [1-9999] is a typo, not 9,999 citations

# A line that starts the trailing source list: "Sources", "## References:", "**Sources**".
_SOURCES_HEADING = re.compile(r"^\s*(#+\s*)?\**\s*(sources|references)\s*\**\s*:?\s*\**\s*$", re.I)
_HEADING = re.compile(r"^\s*#{1,6}\s")
_RULE = re.compile(r"^\s*([-*_]\s*){3,}$")
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d{1,3}[.)])\s+")
_URL_ONLY = re.compile(r"^\s*(?:\[\d+\]\s*)?<?https?://\S+>?\s*$")
_LEADING_MARKERS = re.compile(r"^((?:\[\d+(?:\s*[,;\-–]\s*\d+)*\]\s*)+)")

# Words whose trailing full stop doesn't end a sentence.
_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "et al.",
    "Fig.",
    "Eq.",
    "Dr.",
    "Mr.",
    "Ms.",
    "No.",
)
_PLACEHOLDER = "\x00"

# A sentence ends at . ! or ? followed by space and something that starts a
# new sentence: a capital, a digit, a quote or bracket, or a citation marker.
# After a cited full stop ("... [2]. k is ...") any next word starts one.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|(?<=\][.!?])\s+")


def _lines(answer: str) -> list[str]:
    """The content lines of the answer, without the trailing source list."""
    lines = []
    for line in answer.splitlines():
        if _SOURCES_HEADING.match(line):
            break
        if not line.strip() or _HEADING.match(line) or _RULE.match(line) or _URL_ONLY.match(line):
            continue
        line = _BULLET.sub("", line)
        line = re.sub(r"\*\*|__", "", line).strip()
        if line:
            lines.append(line)
    return lines


def _split_line(line: str) -> list[str]:
    protected = line
    for abbr in _ABBREVIATIONS:
        protected = protected.replace(abbr, abbr.replace(".", _PLACEHOLDER))
    parts = [p.replace(_PLACEHOLDER, ".").strip() for p in _BOUNDARY.split(protected)]
    sentences: list[str] = []
    for part in parts:
        # "... fusion. [2] Next sentence": the marker belongs to the sentence before.
        lead = _LEADING_MARKERS.match(part)
        if lead and sentences:
            sentences[-1] = f"{sentences[-1]} {lead.group(1).strip()}"
            part = part[lead.end() :].strip()
        if part:
            sentences.append(part)
    return sentences


def split_sentences(answer: str) -> list[str]:
    """The answer's sentences, in order."""
    return [s for line in _lines(answer or "") for s in _split_line(line)]


def map_sentences(answer: str, fn: Callable[[str], str]) -> str:
    """The answer with each sentence replaced by `fn(sentence)`, in order.

    The sentences are split_sentences's, except that bold markers stay in
    them; headings, rules, bullets, blank lines and the source list are kept
    as they are. A line's sentences are rejoined with single spaces.
    """
    out: list[str] = []
    in_sources = False
    for line in (answer or "").split("\n"):
        in_sources = in_sources or bool(_SOURCES_HEADING.match(line))
        skip = not line.strip() or _HEADING.match(line) or _RULE.match(line)
        if in_sources or skip or _URL_ONLY.match(line):
            out.append(line)
            continue
        bullet = _BULLET.match(line)
        head = bullet.group(0) if bullet else line[: len(line) - len(line.lstrip())]
        out.append(head + " ".join(fn(s) for s in _split_line(line[len(head) :].strip())))
    return "\n".join(out)


def cited_numbers(text: str) -> list[int]:
    """Source numbers cited in the text, sorted and deduplicated.

    Handles single markers [1], grouped markers [1, 2] / [1; 2], and
    ranges [2-4] / [2–4].
    """
    cited: set[int] = set()
    for group in _MARKER.findall(text or ""):
        for part in re.split(r"\s*[,;]\s*", group):
            bounds = [int(n) for n in re.split(r"\s*[-–]\s*", part)]
            if len(bounds) == 2 and 0 <= bounds[1] - bounds[0] <= _MAX_RANGE:
                cited.update(range(bounds[0], bounds[1] + 1))
            else:
                cited.update(bounds)
    return sorted(cited)
