"""
Stage 3 of the eval: compare judged runs, with uncertainty.

    python -m evals.compare [RESULT.json ...] [--judge ollama-qwen2.5-7b]
                            [--baseline closed_book] [--write-readme]

With no files, takes the latest result per strategy in evals/results/. All
results must come from the same judge and read the same corpus: scores from
different judges, or from runs on different corpora, aren't comparable.

Prints two tables:

  1. each strategy's mean per metric with a 95% bootstrap confidence interval
     (1,000 resamples of the questions, fixed seed);
  2. paired comparisons on the questions both runs answered: each step of the
     ablation ladder (closed_book -> dense_only -> hybrid -> rerank), or every
     strategy against --baseline. For each: the mean difference with a paired
     bootstrap 95% CI, and two p-values (paired bootstrap, Wilcoxon
     signed-rank), each Holm-corrected over every test in the table.

--write-readme puts both tables in README.md between the
<!-- results:start --> and <!-- results:end --> markers.

The statistics are written out here (no scipy dependency); tests check them
against scipy when it's installed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from evals.judge import RESULTS_DIR
from src.orchestrator import STRATEGIES

README = Path(__file__).resolve().parent.parent / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"

SEED = 0
RESAMPLES = 1000

# (key, column title, higher is better)
METRICS = [
    ("correctness", "Correctness", True),
    ("faithfulness", "Faithfulness", True),
    ("unsupported_any", "Answers w/ unsupported claim", False),
    ("citation_recall", "Citation recall", True),
    ("citation_precision", "Citation precision", True),
    ("invalid_marker_rate", "Invalid markers", False),
    ("latency_sec", "Latency (s)", False),
]


# ---- statistics ----


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile of already sorted values, q in [0, 1]."""
    pos = (len(sorted_values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _resampled_means(values: list[float], resamples: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    n = len(values)
    return sorted(mean(rng.choices(values, k=n)) for _ in range(resamples))


def bootstrap_ci(
    values: list[float], resamples: int = RESAMPLES, seed: int = SEED, level: float = 0.95
) -> tuple[float, float] | None:
    """Percentile bootstrap CI of the mean. None for fewer than 2 values."""
    if len(values) < 2:
        return None
    means = _resampled_means(values, resamples, seed)
    tail = (1 - level) / 2
    return _percentile(means, tail), _percentile(means, 1 - tail)


def paired_bootstrap_p(diffs: list[float], resamples: int = RESAMPLES, seed: int = SEED) -> float:
    """Two-sided p-value for "mean difference is 0".

    Resamples the differences re-centred on 0 (the null) and counts how often
    the resampled mean is at least as far from 0 as the observed one.
    """
    if not diffs:
        return 1.0
    observed = abs(mean(diffs))
    centred = [d - mean(diffs) for d in diffs]
    null_means = _resampled_means(centred, resamples, seed)
    extreme = sum(abs(m) >= observed - 1e-12 for m in null_means)
    return (extreme + 1) / (resamples + 1)


def _average_ranks(values: list[float]) -> list[float]:
    """Ranks starting at 1; tied values share the average of their ranks."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def wilcoxon_p(diffs: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value, normal approximation.

    Zero differences are dropped; tied |differences| get average ranks and the
    variance is corrected for them. No continuity correction. (Matches
    scipy.stats.wilcoxon(d, zero_method="wilcox", correction=False,
    method="approx").) With fewer than ~10 non-zero pairs the approximation is
    rough; the bootstrap p-value is reported beside it.
    """
    nonzero = [d for d in diffs if d != 0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    ranks = _average_ranks([abs(d) for d in nonzero])
    w_plus = sum(r for r, d in zip(ranks, nonzero, strict=True) if d > 0)
    expected = n * (n + 1) / 4
    ties: dict[float, int] = {}
    for d in nonzero:
        ties[abs(d)] = ties.get(abs(d), 0) + 1
    variance = n * (n + 1) * (2 * n + 1) / 24 - sum(t**3 - t for t in ties.values()) / 48
    if variance <= 0:
        return 1.0
    z = (w_plus - expected) / math.sqrt(variance)
    return math.erfc(abs(z) / math.sqrt(2))


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


# ---- loading results ----


@dataclass
class Result:
    label: str
    strategy: str
    run_id: str
    judge: str
    commit: str | None
    dirty: bool
    dataset_sha256: str | None
    corpus: str | None  # frozen corpus version; None for live runs
    error_rate: float | None
    questions: int
    values: dict[str, dict[str, float]]  # metric -> question id -> value


def _number(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def load_result(path: Path) -> Result:
    data = json.loads(path.read_text())
    run = data.get("run", {})
    values: dict[str, dict[str, float]] = {key: {} for key, _, _ in METRICS}
    for q in data["questions"]:
        if q.get("error"):
            continue
        for key in values:
            v = q["metrics"].get(key)
            if _number(v):
                values[key][q["id"]] = float(v)
    git = run.get("git", {})
    return Result(
        label=run.get("strategy", data["run_id"]),
        strategy=run.get("strategy", "?"),
        run_id=data["run_id"],
        judge=data["judge"]["spec"],
        commit=git.get("commit"),
        dirty=bool(git.get("dirty")),
        dataset_sha256=run.get("dataset", {}).get("sha256"),
        corpus=(run.get("corpus") or {}).get("version"),
        error_rate=data["aggregate"].get("error_rate"),
        questions=data["aggregate"].get("questions", len(data["questions"])),
        values=values,
    )


def latest_results(results_dir: Path, judge_slug: str | None) -> list[Path]:
    """The newest result file per strategy (optionally for one judge)."""
    newest: dict[str, tuple[str, Path]] = {}
    for path in results_dir.glob("*__*.json"):
        if judge_slug and not path.stem.endswith(f"__{judge_slug}"):
            continue
        data = json.loads(path.read_text())
        strategy = data.get("run", {}).get("strategy", data["run_id"])
        stamp = data.get("judged_at", "")
        if strategy not in newest or stamp > newest[strategy][0]:
            newest[strategy] = (stamp, path)
    return [p for _, p in newest.values()]


def ladder_order(results: list[Result]) -> list[Result]:
    rank = {s: i for i, s in enumerate(STRATEGIES)}
    return sorted(results, key=lambda r: (rank.get(r.strategy, len(rank)), r.label))


# ---- tables ----


@dataclass
class Comparison:
    a: str
    b: str
    metric: str
    n: int
    diff: float
    ci: tuple[float, float] | None
    p_bootstrap: float
    p_wilcoxon: float
    p_bootstrap_holm: float = 1.0
    p_wilcoxon_holm: float = 1.0


def pairs(results: list[Result], baseline: str | None) -> list[tuple[Result, Result]]:
    if baseline:
        base = next((r for r in results if r.label == baseline), None)
        if base is None:
            raise ValueError(f"no result for baseline {baseline!r}")
        return [(base, r) for r in results if r is not base]
    return list(zip(results, results[1:], strict=False))


def compare(results: list[Result], baseline: str | None = None) -> list[Comparison]:
    """Paired tests for every (pair, metric), Holm-corrected together."""
    out = []
    for a, b in pairs(results, baseline):
        for key, _, _ in METRICS:
            common = sorted(set(a.values[key]) & set(b.values[key]))
            if not common:
                continue
            diffs = [b.values[key][q] - a.values[key][q] for q in common]
            out.append(
                Comparison(
                    a.label,
                    b.label,
                    key,
                    len(common),
                    mean(diffs),
                    bootstrap_ci(diffs),
                    paired_bootstrap_p(diffs),
                    wilcoxon_p(diffs),
                )
            )
    for attr in ("p_bootstrap", "p_wilcoxon"):
        for c, adj in zip(out, holm([getattr(c, attr) for c in out]), strict=True):
            setattr(c, f"{attr}_holm", adj)
    return out


def _fmt(v: float, key: str) -> str:
    return f"{v:.1f}" if key == "latency_sec" else f"{v:.2f}"


def _cell(values: dict[str, float], key: str) -> str:
    if not values:
        return "–"
    vals = list(values.values())
    ci = bootstrap_ci(vals)
    text = _fmt(mean(vals), key)
    if ci:
        text += f" [{_fmt(ci[0], key)}, {_fmt(ci[1], key)}]"
    return f"{text} (n={len(vals)})"


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def summary_rows(results: list[Result]) -> list[dict]:
    """One flat dict per strategy (for a dataframe): mean, CI and n per metric."""
    rows = []
    for r in results:
        row: dict = {"strategy": r.label, "error_rate": r.error_rate, "questions": r.questions}
        for key, _, _ in METRICS:
            vals = list(r.values[key].values())
            ci = bootstrap_ci(vals)
            row[key] = round(mean(vals), 4) if vals else None
            row[f"{key}_ci"] = (round(ci[0], 4), round(ci[1], 4)) if ci else None
            row[f"{key}_n"] = len(vals)
        rows.append(row)
    return rows


def summary_table(results: list[Result]) -> str:
    head = ["Strategy", "Errors"] + [f"{title} {'↑' if up else '↓'}" for _, title, up in METRICS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        errors = "–" if r.error_rate is None else f"{r.error_rate:.0%} of {r.questions}"
        cells = [f"`{r.label}`", errors] + [_cell(r.values[k], k) for k, _, _ in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparison_table(comparisons: list[Comparison]) -> str:
    titles = {key: title for key, title, _ in METRICS}
    head = [
        "Comparison",
        "Metric",
        "Pairs",
        "Δ mean [95% CI]",
        "p boot (Holm)",
        "p Wilcoxon (Holm)",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in comparisons:
        ci = f" [{c.ci[0]:+.2f}, {c.ci[1]:+.2f}]" if c.ci else ""
        diff = f"{c.diff:+.1f}" if c.metric == "latency_sec" else f"{c.diff:+.2f}"
        if c.ci and c.metric == "latency_sec":
            ci = f" [{c.ci[0]:+.1f}, {c.ci[1]:+.1f}]"
        lines.append(
            f"| `{c.a}` → `{c.b}` | {titles[c.metric]} | {c.n} | {diff}{ci} "
            f"| {_p(c.p_bootstrap_holm)} | {_p(c.p_wilcoxon_holm)} |"
        )
    return "\n".join(lines)


def report(results: list[Result], baseline: str | None = None) -> str:
    judges = {r.judge for r in results}
    parts = [
        summary_table(results),
        "",
        "Means over the questions each run answered; 95% bootstrap CIs in brackets. "
        "↑ higher is better, ↓ lower is better. Citation recall covers only questions "
        "that list required sources.",
    ]
    comparisons = compare(results, baseline)
    if comparisons:
        parts += [
            "",
            comparison_table(comparisons),
            "",
            "Δ is the second strategy minus the first, on the questions both answered. "
            f"p-values are Holm-corrected over all {len(comparisons)} tests in this table.",
        ]
    corpora = {r.corpus for r in results}
    if len(corpora) > 1:
        corpus_note = "**Warning:** the runs read different corpora; don't compare them."
    elif corpora == {None}:
        corpus_note = "Corpus: live memory (not a benchmark)."
    else:
        corpus_note = f"Corpus: frozen `{next(iter(corpora))}`."
    notes = [f"Judge: `{next(iter(judges))}`.", corpus_note]
    notes += [
        f"`{r.label}`: run `{r.run_id}`" + (" (dirty tree)" if r.dirty else "") for r in results
    ]
    if len({r.dataset_sha256 for r in results}) > 1:
        notes.append("**Warning:** the runs used different versions of the dataset.")
    return "\n".join(parts + [""] + [f"- {n}" for n in notes])


def write_readme(text: str, readme: Path = README) -> None:
    content = readme.read_text()
    if START not in content or END not in content:
        raise ValueError(f"{readme} has no {START} ... {END} markers")
    head, rest = content.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{text}\n{END}{tail}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "results", nargs="*", type=Path, help="result files (default: latest per strategy)"
    )
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument(
        "--judge", metavar="SLUG", help="only results from this judge, e.g. ollama-qwen2.5-7b"
    )
    ap.add_argument("--baseline", metavar="STRATEGY", help="compare every strategy with this one")
    ap.add_argument("--write-readme", action="store_true", help="update the README results table")
    args = ap.parse_args(argv)

    paths = args.results or latest_results(args.results_dir, args.judge)
    if not paths:
        sys.exit(f"error: no results in {args.results_dir}")
    results = ladder_order([load_result(p) for p in paths])
    if len({r.judge for r in results}) > 1:
        sys.exit(
            "error: these results come from different judges "
            f"({', '.join(sorted({r.judge for r in results}))}); pick one with --judge"
        )
    if len({r.corpus for r in results}) > 1:
        names = sorted(str(r.corpus or "live") for r in results)
        sys.exit(
            f"error: these runs read different corpora ({', '.join(names)}); "
            "a table must not mix them"
        )
    if len({r.label for r in results}) < len(results):
        sys.exit("error: two results for the same strategy; pass the files explicitly")
    try:
        text = report(results, args.baseline)
    except ValueError as exc:
        sys.exit(f"error: {exc}")
    print(text)
    if args.write_readme:
        write_readme(text)


if __name__ == "__main__":
    main()
