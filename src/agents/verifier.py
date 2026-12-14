"""
Verifier: checks each sentence of a written report against its sources with
an NLI cross-encoder, and repairs citations (VERIFY_CLAIMS, off by default).

For each sentence of the report (the units the faithfulness judge scores,
src/claims.py):
  verified    a passage it cites entails it;
  cited       no cited passage does, but another passage the writer saw does:
              that source's marker is added to the sentence;
  unverified  no passage entails it. It stays, marked.

A passage is scored as windows of up to VERIFY_WINDOW consecutive sentences,
and the best window counts. Per sentence, only the VERIFY_CANDIDATES windows
sharing the most words with it are scored: every window is ~16 s an answer.

Nothing is deleted: measured on the S17 runs, the
NLI model's "entailed" agrees with the Haiku judge's "supported" 99% of the
time, but it also fails to confirm about half the claims the judge accepts
(paraphrases, facts joined from two passages). Deleting what it can't confirm
would delete good content. Adding a citation it can confirm is safe.

The NLI model verifies and the LLM judge scores, so a gain in faithfulness
isn't one model agreeing with itself.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Protocol

from src.agents.synthesizer import Report
from src.claims import cited_numbers, map_sentences, split_sentences
from src.config import settings
from src.models.gpu import model_kwargs, on_gpu, resolve_device, run_on
from src.observability import traced

log = logging.getLogger(__name__)

# The NLI model shares the GPU with Ollama's 7B (src/models/gpu.py). Passes
# start at 16 pairs (~460 pairs/s) and halve on out-of-memory, down to one:
# next to the 7B, the embedder and reranker, 16 can run out (S18 smoke run).
NLI_BATCH = 16
# A window of 3 sentences and a claim is under ~200 tokens; a longer one is
# cut, not allowed to grow the pass.
NLI_MAX_TOKENS = 256
_MARKER = re.compile(r"\s*\[\d+(?:\s*[,;\-–]\s*\d+)*\]")
# Fewer words than this isn't a claim worth a model call ("In summary:").
_MIN_WORDS = 4
# Where an added marker goes: before the sentence's closing punctuation.
_END = re.compile(r"([.!?:;]+[\"')\]]*)\s*$")
# A plain list of sources ending the sentence, "[3]" or "[1, 10]"; a range
# ("[2-4]") is left alone and the new marker goes after it.
_LAST_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]$")


class Nli(Protocol):
    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        """P(premise entails hypothesis) for each (premise, hypothesis)."""
        ...


class CrossEncoderNli:
    """An NLI cross-encoder, in half precision on a GPU, one pass at a time."""

    def __init__(self, model_name: str, device: str):
        from sentence_transformers import CrossEncoder

        self.device = device
        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=NLI_MAX_TOKENS,
            model_kwargs=model_kwargs(device),
        )
        labels = {v.lower(): int(k) for k, v in self.model.model.config.id2label.items()}
        self.index = labels["entailment"]
        self.batch = NLI_BATCH

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        while True:
            try:
                probs = self._predict(pairs, self.batch)
                break
            except Exception as e:  # torch.OutOfMemoryError, without importing torch here
                if "out of memory" not in str(e).lower() or self.batch == 1:
                    raise
                # Something else on the GPU grew (Ollama reloaded, a second
                # process): free what's cached and try half as many at once.
                if on_gpu(self.device):
                    import torch

                    torch.cuda.empty_cache()
                self.batch //= 2
                log.warning("NLI ran out of GPU memory; %d pairs a pass from now on", self.batch)
        return [float(p[self.index]) for p in probs]

    def _predict(self, pairs: list[tuple[str, str]], batch_size: int):
        return run_on(
            self.device,
            self.model.predict,
            pairs,
            apply_softmax=True,
            batch_size=batch_size,
            show_progress_bar=False,
        )


@lru_cache(maxsize=1)
def _load(model_name: str, device: str) -> CrossEncoderNli:
    return CrossEncoderNli(model_name, device)


def load_nli() -> CrossEncoderNli:
    """The configured NLI model, loaded once per process."""
    return _load(settings.nli_model, resolve_device(settings.nli_device))


@dataclass
class SentenceCheck:
    sentence: str  # as it reads in the verified report
    status: str  # "verified", "cited" or "unverified"
    cites: list[int]  # the sentence's markers, including an added one
    added: int | None  # the marker the verifier added, if any
    score: float  # the best window's entailment probability


@dataclass
class Verification:
    sentences: list[SentenceCheck] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out = {"verified": 0, "cited": 0, "unverified": 0}
        for s in self.sentences:
            out[s.status] += 1
        return out

    def to_dict(self) -> dict:
        return {"counts": self.counts(), "sentences": [asdict(s) for s in self.sentences]}


def plain(sentence: str) -> str:
    """The sentence as NLI should read it: no citation markers or bold."""
    return re.sub(r"\s+", " ", _MARKER.sub("", sentence).replace("**", "")).strip()


def windows(text: str, size: int) -> list[str]:
    """Runs of 1..size consecutive sentences of a passage."""
    sents = split_sentences(text) or [text.strip()]
    return [
        " ".join(sents[i : i + n]) for n in range(1, size + 1) for i in range(len(sents) - n + 1)
    ] or [text.strip()]


_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "the and for are was were with that this from into its has have had not but "
    "can may also more than such they their them which when what how who all any "
    "one two use used uses using each other these those then there here been being".split()
)


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOP}


def add_citation(sentence: str, n: int) -> str:
    """The sentence with source n cited before its closing punctuation: in
    the marker that ends it, if one does ("[1, 10]" becomes "[1, 2, 10]")."""
    end = _END.search(sentence)
    body, tail = (sentence[: end.start()], end.group(1)) if end else (sentence, "")
    body = body.rstrip()
    last = _LAST_MARKER.search(body)
    if last:
        numbers = sorted({*map(int, re.findall(r"\d+", last.group(1))), n})
        return f"{body[: last.start()]}[{', '.join(map(str, numbers))}]{tail}"
    return f"{body} [{n}]{tail}"


def _best(scores: list[float], owners: list[int], count: int) -> list[tuple[float, int]]:
    """Per hypothesis, the highest score and the source number that gave it."""
    best = [(0.0, 0)] * count
    for (k, n), s in zip(owners, scores, strict=True):
        if s > best[k][0]:
            best[k] = (s, n)
    return best


def check(report: Report, nli: Nli) -> tuple[str, Verification]:
    """The report's text with citations repaired, and each sentence's check."""
    sources = {url: i + 1 for i, url in enumerate(report.sources)}
    by_source: dict[int, list[str]] = {}
    for chunk in report.context:
        n = sources.get(chunk.source_url or "unknown")
        if n is not None:
            by_source.setdefault(n, []).extend(windows(chunk.content, settings.verify_window))

    sentences: list[str] = []
    map_sentences(report.text, lambda s: sentences.append(s) or s)
    claims = [k for k, s in enumerate(sentences) if len(plain(s).split()) >= _MIN_WORDS]

    words = {n: [_content_words(w) for w in ws] for n, ws in by_source.items()}
    limit = settings.verify_candidates

    def score(targets: list[int], sources_of) -> list[tuple[float, int]]:
        pairs, owners = [], []
        for slot, k in enumerate(targets):
            claim = plain(sentences[k])
            candidates = [(n, i) for n in sources_of(k) for i in range(len(by_source.get(n, [])))]
            if limit and len(candidates) > limit:
                mine = _content_words(claim)
                weights = [len(mine & words[n][i]) for n, i in candidates]
                ranked = sorted(range(len(candidates)), key=weights.__getitem__, reverse=True)
                candidates = [candidates[j] for j in ranked[:limit]]
            for n, i in candidates:
                pairs.append((by_source[n][i], claim))
                owners.append((slot, n))
        return _best(nli.entailment(pairs), owners, len(targets))

    threshold = settings.verify_threshold
    cited = {k: [n for n in cited_numbers(sentences[k]) if n in by_source] for k in claims}
    first = dict(zip(claims, score(claims, lambda k: cited[k]), strict=True))
    misses = [k for k in claims if first[k][0] < threshold]
    others = score(misses, lambda k: [n for n in by_source if n not in cited[k]])
    second = dict(zip(misses, others, strict=True))

    checks: dict[int, SentenceCheck] = {}
    for k in claims:
        sentence, (best, n) = sentences[k], first[k]
        status, added = "verified", None
        if best < threshold:
            best, n = second[k]
            status = "cited" if best >= threshold else "unverified"
            if status == "cited":
                sentence, added = add_citation(sentence, n), n
        checks[k] = SentenceCheck(sentence, status, cited_numbers(sentence), added, round(best, 4))

    replaced = iter([checks[k].sentence if k in checks else s for k, s in enumerate(sentences)])
    text = map_sentences(report.text, lambda _: next(replaced))
    return text, Verification([checks[k] for k in claims])


@traced("verify")
async def verify(report: Report, nli: Nli | None = None) -> Report:
    """The report with citations repaired and `verification` filled in.

    A report the synthesizer wrote without passages (nothing retrieved, a
    closed-book answer) is returned as it is. So is one the check fails on
    (the GPU ran out of memory twice): the answer is worth more than its
    check, and `verification` stays None to show it wasn't checked.
    """
    if not report.context:
        return report
    try:
        nli = nli or await asyncio.to_thread(load_nli)
        text, verification = await asyncio.to_thread(check, report, nli)
    except Exception:
        log.warning("claim check failed; the report goes out unchecked", exc_info=True)
        return report
    counts = verification.counts()
    log.info(
        "verified %d, cited %d, unverified %d sentences",
        counts["verified"],
        counts["cited"],
        counts["unverified"],
    )
    report.text = text
    report.verification = verification
    return report
