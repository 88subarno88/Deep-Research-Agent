"""
Stage 3 of the eval: compare judged runs, with uncertainty.

    python -m evals.compare [RESULT.json ...] [--judge ollama-qwen2.5-7b]
                            [--baseline closed_book] [--write-readme]

With no files, takes every result in evals/results/. All results must come
from the same judge and read the same corpus: scores from different judges, or
from runs on different corpora, aren't comparable. Repeated runs of a strategy
are pooled (see pool): each question scores its mean over the runs.

Prints these tables:

  1. each strategy's mean per metric with a 95% bootstrap confidence interval
     (1,000 resamples of the questions, fixed seed);
  2. paired comparisons on the questions both runs answered: each step of the
     ablation ladder (closed_book -> dense_only -> hybrid -> rerank), or every
     strategy against --baseline. For each: the mean difference with a paired
     bootstrap 95% CI, and two p-values (paired bootstrap, Wilcoxon
     signed-rank), each Holm-corrected over every test in the table;
  3. correctness by question type, when the runs used the current dataset;
  4. with repeated runs, each run's own mean, to show the run-to-run spread.

--write-readme puts the tables in README.md between the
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

from evals.dataset import DATASET_PATH, dataset_sha256, load_dataset
from evals.generate import ARM_FLAGS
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
    """One judged run, or several runs of one strategy pooled (see pool)."""

    label: str
    strategy: str
    run_ids: list[str]
    judge: str
    commit: str | None
    dirty: bool
    dataset_sha256: str | None
    corpus: str | None  # frozen corpus version; None for live runs
    error_rate: float | None  # pooled: the mean over the runs
    questions: int  # per run
    values: dict[str, dict[str, float]]  # metric -> question id -> value
    run_means: dict[str, list[float]]  # metric -> each run's mean

    @property
    def run_id(self) -> str:
        return ", ".join(self.run_ids)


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
    label = run.get("strategy", data["run_id"])
    for name, tag in ARM_FLAGS:  # its own arm: same strategy, a different agent
        if (run.get("settings") or {}).get(name):
            label += f" +{tag}"
    return Result(
        label=label,
        strategy=run.get("strategy", "?"),
        run_ids=[data["run_id"]],
        judge=data["judge"]["spec"],
        commit=git.get("commit"),
        dirty=bool(git.get("dirty")),
        dataset_sha256=run.get("dataset", {}).get("sha256"),
        corpus=(run.get("corpus") or {}).get("version"),
        error_rate=data["aggregate"].get("error_rate"),
        questions=data["aggregate"].get("questions", len(data["questions"])),
        values=values,
        run_means={key: [mean(v.values())] for key, v in values.items() if v},
    )


def result_files(results_dir: Path, judge_slug: str | None = None) -> list[Path]:
    """Every judged result in results_dir, optionally from one judge only."""
    return sorted(
        path
        for path in results_dir.glob("*__*.json")
        if not judge_slug or path.stem.endswith(f"__{judge_slug}")
    )


def pool(results: list[Result]) -> list[Result]:
    """One result per strategy: repeated runs of a strategy are pooled.

    A question's pooled score is its mean over the runs that answered it, so
    the question stays the unit that the CIs and paired tests resample: three
    runs give each question a steadier score, not three times the questions.
    Each run's own mean is kept in run_means, to show the run-to-run spread.
    Only repeats of one setup are pooled: same judge, corpus, code and dataset.
    """
    groups: dict[str, list[Result]] = {}
    for r in results:
        groups.setdefault(r.label, []).append(r)
    pooled = []
    for strategy, group in groups.items():
        if len(group) == 1:
            pooled.append(group[0])
            continue
        for attr, what in (
            ("judge", "judges"),
            ("corpus", "corpora"),
            ("commit", "commits"),
            ("dataset_sha256", "datasets"),
        ):
            if len({getattr(r, attr) for r in group}) > 1:
                raise ValueError(
                    f"the {strategy} runs come from different {what}; "
                    "only repeats of one setup can be pooled"
                )
        values: dict[str, dict[str, float]] = {}
        for key, _, _ in METRICS:
            per_question: dict[str, list[float]] = {}
            for r in group:
                for q, v in r.values[key].items():
                    per_question.setdefault(q, []).append(v)
            values[key] = {q: mean(vs) for q, vs in sorted(per_question.items())}
        rates = [r.error_rate for r in group]
        first = group[0]
        pooled.append(
            Result(
                label=strategy,
                strategy=strategy,
                run_ids=[i for r in group for i in r.run_ids],
                judge=first.judge,
                commit=first.commit,
                dirty=any(r.dirty for r in group),
                dataset_sha256=first.dataset_sha256,
                corpus=first.corpus,
                error_rate=None if None in rates else mean(rates),
                questions=first.questions,
                values=values,
                run_means={
                    key: [m for r in group for m in r.run_means.get(key, [])]
                    for key, _, _ in METRICS
                    if any(key in r.run_means for r in group)
                },
            )
        )
    return pooled


def load_results(paths: list[Path]) -> list[Result]:
    """Load, pool repeated runs, and put the strategies in ladder order."""
    return ladder_order(pool([load_result(p) for p in paths]))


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
    head = ["Strategy", "Runs", "Errors"] + [
        f"{title} {'↑' if up else '↓'}" for _, title, up in METRICS
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        errors = "–" if r.error_rate is None else f"{r.error_rate:.0%} of {r.questions}"
        cells = [f"`{r.label}`", str(len(r.run_ids)), errors]
        cells += [_cell(r.values[k], k) for k, _, _ in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def spread_table(results: list[Result]) -> str:
    """Each run's own mean, for the strategies that were run more than once."""
    repeated = [r for r in results if len(r.run_ids) > 1]
    keys = [(k, t) for k, t, _ in METRICS if any(r.run_means.get(k) for r in repeated)]
    head = ["Strategy"] + [title for _, title in keys]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in repeated:
        cells = [f"`{r.label}`"]
        for key, _ in keys:
            means = r.run_means.get(key, [])
            cells.append(" / ".join(_fmt(m, key) for m in means) if means else "–")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


BREAKDOWN_METRIC = "correctness"


def type_table(results: list[Result], types: dict[str, str], key: str = BREAKDOWN_METRIC) -> str:
    """One metric per question type: mean [95% CI] (n) for each strategy."""
    counts: dict[str, int] = {}
    for t in types.values():
        counts[t] = counts.get(t, 0) + 1
    order = sorted(counts, key=lambda t: (-counts[t], t))
    head = ["Strategy"] + [f"{t.replace('_', ' ')} ({counts[t]})" for t in order]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        cells = [f"`{r.label}`"]
        for t in order:
            cells.append(_cell({q: v for q, v in r.values[key].items() if types.get(q) == t}, key))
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


def report(
    results: list[Result], baseline: str | None = None, types: dict[str, str] | None = None
) -> str:
    """The README results section. `types` (question id -> type) adds the breakdown."""
    judges = {r.judge for r in results}
    repeated = any(len(r.run_ids) > 1 for r in results)
    explain = "Means over the questions each run answered; 95% bootstrap CIs in brackets. "
    if repeated:
        explain = (
            "Each question's score is its mean over the strategy's runs; the table gives "
            "the mean over questions, with 95% bootstrap CIs (resampling questions) in "
            "brackets. Errors: the mean share of questions a run crashed on. "
        )
    parts = [
        summary_table(results),
        "",
        explain + "↑ higher is better, ↓ lower is better. Citation recall covers only "
        "questions that list required sources.",
    ]
    comparisons = compare(results, baseline)
    if comparisons:
        parts += [
            "",
            comparison_table(comparisons),
            "",
            "Δ is the second strategy minus the first, on the questions both answered. "
            f"p-values are Holm-corrected over all {len(comparisons)} tests in this table. "
            f"With {RESAMPLES:,} resamples a bootstrap p-value can't go below "
            f"1/{RESAMPLES + 1:,}, so here the corrected one can't go below "
            f"{_p(min(1.0, len(comparisons) / (RESAMPLES + 1)))}; "
            "the Wilcoxon p-value has no such floor.",
        ]
    if types:
        title = next(t for k, t, _ in METRICS if k == BREAKDOWN_METRIC)
        parts += [
            "",
            f"{title} by question type (number of questions in brackets):",
            "",
            type_table(results, types),
        ]
    if repeated:
        parts += [
            "",
            "Run to run: each run's own mean, run by run.",
            "",
            spread_table(results),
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
        f"`{r.label}`: {'runs' if len(r.run_ids) > 1 else 'run'} "
        + ", ".join(f"`{i}`" for i in r.run_ids)
        + (" (dirty tree)" if r.dirty else "")
        for r in results
    ]
    if len({r.dataset_sha256 for r in results}) > 1:
        notes.append("**Warning:** the runs used different versions of the dataset.")
    return "\n".join(parts + [""] + [f"- {n}" for n in notes])


def question_types(results: list[Result], dataset: Path = DATASET_PATH) -> dict[str, str] | None:
    """Question id -> type from the dataset, if the runs used this very dataset."""
    if {r.dataset_sha256 for r in results} != {dataset_sha256(dataset)}:
        return None
    return {row["id"]: row["type"] for row in load_dataset(dataset) if row.get("type")}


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

    paths = args.results or result_files(args.results_dir, args.judge)
    if not paths:
        sys.exit(f"error: no results in {args.results_dir}")
    try:
        results = load_results(paths)
    except ValueError as exc:
        sys.exit(f"error: {exc}")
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
    try:
        text = report(results, args.baseline, question_types(results))
    except ValueError as exc:
        sys.exit(f"error: {exc}")
    print(text)
    if args.write_readme:
        write_readme(text)


if __name__ == "__main__":
    main()
