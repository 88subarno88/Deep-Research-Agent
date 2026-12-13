"""
Which model should write the answer? Cost against correctness, per writer.

    python -m evals.routing [RESULT.json ...] [--results-dir evals/results/routing]
                            [--baseline qwen2.5:7b] [--chart docs/img/cost_vs_quality.svg]

Each result is a judged run on a frozen corpus. There, plans are saved and
workers only retrieve, so the writer (SYNTH_MODEL) is the one model that runs:
runs are grouped by it, and repeated runs of a writer are pooled (see
evals.compare.pool). All runs must share the judge, corpus, code and dataset.

Prints, per writer, correctness and faithfulness with 95% bootstrap CIs and
the mean cost and tokens per answer; then each writer against --baseline
(paired differences, Holm-corrected); then the Pareto front (no other writer
is both cheaper and more correct). --chart writes the cost-vs-correctness
chart as an SVG.

Cost is the writer's tokens at API list prices (src/models/pricing.py), even
for calls made through a Claude subscription; a local model costs $0 (its
electricity and hardware are not counted).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from evals.compare import (
    Result,
    bootstrap_ci,
    holm,
    load_result,
    paired_bootstrap_p,
    pool,
    result_files,
    wilcoxon_p,
)
from evals.judge import RESULTS_DIR

ROUTING_DIR = RESULTS_DIR / "routing"
CHART = Path(__file__).resolve().parent.parent / "docs" / "img" / "cost_vs_quality.svg"
QUALITY = ("correctness", "faithfulness")


@dataclass
class Arm:
    """One writer: its pooled quality scores and its cost per answer."""

    writer: str  # the model, e.g. "qwen2.5:7b"
    spec: str  # provider/model
    result: Result  # pooled over its runs
    cost: dict[str, float]  # question id -> mean USD per answer over the runs
    tokens: dict[str, float]  # question id -> mean tokens per answer

    @property
    def local(self) -> bool:
        return self.spec.startswith("ollama/")

    @property
    def runs(self) -> int:
        return len(self.result.run_ids)

    def mean(self, metric: str) -> float:
        return mean(self.result.values[metric].values())

    def ci(self, metric: str) -> tuple[float, float] | None:
        return bootstrap_ci(list(self.result.values[metric].values()))

    @property
    def cost_per_answer(self) -> float:
        return mean(self.cost.values()) if self.cost else float("nan")

    @property
    def tokens_per_answer(self) -> float:
        return mean(self.tokens.values()) if self.tokens else float("nan")


def writer_of(data: dict) -> str:
    """The writer's provider/model, from the run's manifest."""
    run = data.get("run", {})
    models = run.get("models") or {}
    if "synth" in models:
        return models["synth"]
    # Runs from before per-role models name one model for everything.
    return f"{run.get('provider', '?')}/{run.get('agent_model', '?')}"


def _per_question(paths: list[Path], key: str) -> dict[str, float]:
    """A metric copied into the results (cost, tokens), averaged over runs."""
    values: dict[str, list[float]] = {}
    for path in paths:
        for q in json.loads(path.read_text())["questions"]:
            v = (q.get("metrics") or {}).get(key)
            if not q.get("error") and isinstance(v, int | float):
                values.setdefault(q["id"], []).append(float(v))
    return {q: mean(vs) for q, vs in values.items()}


def load_arms(paths: list[Path]) -> list[Arm]:
    by_writer: dict[str, list[Path]] = {}
    for path in paths:
        by_writer.setdefault(writer_of(json.loads(path.read_text())), []).append(path)
    corpora = set()
    arms = []
    for spec, group in by_writer.items():
        writer = spec.split("/", 1)[1]
        results = [dataclasses.replace(load_result(p), label=writer) for p in group]
        (pooled,) = pool(results)
        corpora.add(pooled.corpus)
        arms.append(
            Arm(
                writer,
                spec,
                pooled,
                _per_question(group, "cost_usd"),
                _per_question(group, "tokens"),
            )
        )
    if None in corpora:
        raise ValueError("routing compares writers on a frozen corpus; a run here was live")
    if len(corpora) > 1:
        raise ValueError(f"the runs read different corpora: {sorted(corpora)}")
    if len({a.result.judge for a in arms}) > 1:
        raise ValueError("the runs were scored by different judges")
    return sorted(arms, key=lambda a: (a.cost_per_answer, a.writer))


@dataclass
class Difference:
    writer: str
    metric: str
    n: int
    diff: float
    ci: tuple[float, float] | None
    p_bootstrap: float
    p_wilcoxon: float
    p_holm: float = 1.0


def against(arms: list[Arm], baseline: str) -> list[Difference]:
    """Each writer minus the baseline, paired by question; Holm over every row."""
    base = next((a for a in arms if a.writer == baseline), None)
    if base is None:
        raise ValueError(f"no runs of the baseline writer {baseline!r}")
    out = []
    for arm in arms:
        if arm is base:
            continue
        for metric in QUALITY:
            a, b = base.result.values[metric], arm.result.values[metric]
            common = sorted(set(a) & set(b))
            diffs = [b[q] - a[q] for q in common]
            if diffs:
                out.append(
                    Difference(
                        arm.writer,
                        metric,
                        len(common),
                        mean(diffs),
                        bootstrap_ci(diffs),
                        paired_bootstrap_p(diffs),
                        wilcoxon_p(diffs),
                    )
                )
    for d, p in zip(out, holm([d.p_bootstrap for d in out]), strict=True):
        d.p_holm = p
    return out


def pareto(arms: list[Arm]) -> list[Arm]:
    """Writers no other writer beats on both cost (lower) and correctness (higher)."""

    def beats(o: Arm, a: Arm) -> bool:
        cheaper = o.cost_per_answer <= a.cost_per_answer
        better = o.mean("correctness") >= a.mean("correctness")
        strictly = o.cost_per_answer < a.cost_per_answer or o.mean("correctness") > a.mean(
            "correctness"
        )
        return cheaper and better and strictly

    front = [a for a in arms if not any(beats(o, a) for o in arms if o is not a)]
    return sorted(front, key=lambda a: a.cost_per_answer)


# ---- tables ----


def _ci(ci: tuple[float, float] | None) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "n/a"


def _signed_ci(ci: tuple[float, float] | None) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "n/a"


def _usd(v: float) -> str:
    return "$0" if v == 0 else f"${v:.4f}"


def arms_table(arms: list[Arm]) -> str:
    rows = [
        "| Writer | Runs | Correctness | Faithfulness | Cost per answer | Tokens per answer |",
        "|---|---|---|---|---|---|",
    ]
    for a in arms:
        name = f"{a.writer} (local)" if a.local else a.writer
        rows.append(
            f"| {name} | {a.runs} "
            f"| {a.mean('correctness'):.2f} {_ci(a.ci('correctness'))} "
            f"| {a.mean('faithfulness'):.2f} {_ci(a.ci('faithfulness'))} "
            f"| {_usd(a.cost_per_answer)} | {a.tokens_per_answer:,.0f} |"
        )
    return "\n".join(rows)


def differences_table(diffs: list[Difference], baseline: str) -> str:
    rows = [
        f"| Writer vs {baseline} | Metric | n | Difference [95% CI] | p (Holm) |",
        "|---|---|---|---|---|",
    ]
    for d in diffs:
        rows.append(
            f"| {d.writer} | {d.metric} | {d.n} | {d.diff:+.2f} {_signed_ci(d.ci)} "
            f"| {d.p_holm:.3f} |"
        )
    return "\n".join(rows)


# ---- chart ----

# Light and dark values for the roles the chart uses (the dataviz reference
# palette): the front in the first categorical hue, everything else in ink.
_STYLE = """
.viz { --surface: #ffffff; --ink: #191919; --ink-2: #666666; --grid: #e7e7e7;
       --axis: #c2c2c2; --front: #257de0; --off: #9c9c9c; }
@media (prefers-color-scheme: dark) {
  .viz { --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c; --grid: #303030;
         --axis: #474747; --front: #338ced; --off: #666666; }
}
text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; fill: var(--ink-2); }
.title { font-size: 15px; font-weight: 600; fill: var(--ink); }
.sub, .tick, .axis-title { font-size: 12px; }
.tick { font-variant-numeric: tabular-nums; }
.name { font-size: 12.5px; fill: var(--ink); }
"""


@dataclass
class CostAxis:
    """Where each writer sits on the cost axis. $0 writers (local) get a band at
    the left, wide enough for their labels; paid writers a log scale after a
    gap. On one linear axis a $0.002 writer would sit on top of the $0 ones."""

    x: dict[str, float]  # writer -> position
    ticks: list[tuple[float, str]]
    segments: list[tuple[float, float]]  # the baseline, broken between the parts

    @classmethod
    def build(cls, arms: list[Arm], left: float, width: float) -> CostAxis:
        free = [a for a in arms if a.cost_per_answer == 0]
        paid = [a for a in arms if a.cost_per_answer > 0]
        band = 175.0 if free and paid else (width if free else 0.0)
        gap = 25.0 if free and paid else 0.0
        x, ticks, segments = {}, [], []
        if free:
            for i, a in enumerate(free):
                x[a.writer] = left + 16 + 20 * i
            ticks.append((left + 16 + 10 * (len(free) - 1), "$0"))
            segments.append((left, left + band))
        if paid:
            costs = [a.cost_per_answer for a in paid]
            lo = 10 ** math.floor(math.log10(min(costs)))
            hi = max(10 ** math.ceil(math.log10(max(costs))), lo * 10)
            start, span = left + band + gap, width - band - gap

            def at(v: float) -> float:
                return start + span * math.log10(v / lo) / math.log10(hi / lo)

            for a in paid:
                x[a.writer] = at(a.cost_per_answer)
            decade = lo
            while decade <= hi * 1.0001:
                ticks.append((at(decade), f"${decade:g}"))
                decade *= 10
            segments.append((start, left + width))
        return cls(x, ticks, segments)


def chart_svg(arms: list[Arm], *, title: str, subtitle: str) -> str:
    """Cost per answer (x) against correctness (y), 95% CIs as whiskers, the
    Pareto front joined by a line. Every point is named; the table beside the
    chart holds the numbers."""
    W, H = 760, 440
    left, right, top, bottom = 64, 190, 70, 56
    pw, ph = W - left - right, H - top - bottom
    axis = CostAxis.build(arms, left, pw)
    lows = [a.ci("correctness")[0] for a in arms if a.ci("correctness")]
    highs = [a.ci("correctness")[1] for a in arms if a.ci("correctness")]
    ylo = max(0.0, (int(min(lows) * 10) / 10) if lows else 0.0)
    yhi = min(1.0, (int(max(highs) * 10) + 1) / 10 if highs else 1.0)

    def x(a: Arm) -> float:
        return axis.x[a.writer]

    def y(v: float) -> float:
        return top + ph * (1 - (v - ylo) / (yhi - ylo))

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}" class="viz" role="img" aria-label="{title}">',
        f"<style>{_STYLE}</style>",
        f'<rect width="{W}" height="{H}" fill="var(--surface)"/>',
        f'<text x="{left}" y="28" class="title">{title}</text>',
        f'<text x="{left}" y="48" class="sub">{subtitle}</text>',
    ]
    # Gridlines and y ticks every 0.1.
    steps = round((yhi - ylo) * 10)
    for i in range(steps + 1):
        v = ylo + i / 10
        out.append(
            f'<line x1="{left}" x2="{left + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
            f'stroke="var(--grid)" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end" class="tick">{v:.1f}</text>'
        )
    # X axis: $0, then a log scale, the baseline broken between them.
    for x1, x2 in axis.segments:
        out.append(
            f'<line x1="{x1:.1f}" x2="{x2:.1f}" y1="{top + ph}" y2="{top + ph}" '
            f'stroke="var(--axis)" stroke-width="1"/>'
        )
    for tx, label in axis.ticks:
        out.append(
            f'<text x="{tx:.1f}" y="{top + ph + 18}" text-anchor="middle" class="tick">'
            f"{label}</text>"
        )
    out.append(
        f'<text x="{left + pw / 2}" y="{H - 12}" text-anchor="middle" class="axis-title">'
        "Writer cost per answer (USD at API list price; log scale after $0)</text>"
    )
    out.append(
        f'<text transform="translate(16 {top + ph / 2}) rotate(-90)" text-anchor="middle" '
        'class="axis-title">Answer correctness (0–1)</text>'
    )
    front = pareto(arms)
    if len(front) > 1:
        points = " ".join(f"{x(a):.1f},{y(a.mean('correctness')):.1f}" for a in front)
        out.append(
            f'<polyline points="{points}" fill="none" stroke="var(--front)" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
    for a in arms:
        cx, cy = x(a), y(a.mean("correctness"))
        color = "var(--front)" if a in front else "var(--off)"
        ci = a.ci("correctness")
        if ci:
            out.append(
                f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(ci[0]):.1f}" y2="{y(ci[1]):.1f}" '
                f'stroke="{color}" stroke-width="2" stroke-linecap="round"/>'
            )
        out.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{color}" '
            f'stroke="var(--surface)" stroke-width="2"/>'
        )
        name = f"{a.writer} (local)" if a.local else a.writer
        # Beside the point, clear of the front line: below it where the line
        # climbs away to the right, above it where the line falls.
        dy = 4.0
        if a in front and front.index(a) < len(front) - 1:
            climbs = front[front.index(a) + 1].mean("correctness") > a.mean("correctness")
            dy = 18.0 if climbs else -9.0
        out.append(
            f'<text x="{cx + 9:.1f}" y="{cy + dy:.1f}" class="name">{name} '
            f"{a.mean('correctness'):.2f}</text>"
        )
    # Key for the two point colors.
    kx, ky = left + pw + 24, top + 8
    out += [
        f'<circle cx="{kx}" cy="{ky}" r="5" fill="var(--front)"/>',
        f'<text x="{kx + 10}" y="{ky + 4}" class="sub">best value (Pareto front)</text>',
        f'<circle cx="{kx}" cy="{ky + 20}" r="5" fill="var(--off)"/>',
        f'<text x="{kx + 10}" y="{ky + 24}" class="sub">dominated</text>',
        f'<line x1="{kx}" x2="{kx}" y1="{ky + 34}" y2="{ky + 50}" stroke="var(--off)" '
        'stroke-width="2" stroke-linecap="round"/>',
        f'<text x="{kx + 10}" y="{ky + 46}" class="sub">95% CI</text>',
        "</svg>",
    ]
    return "\n".join(out) + "\n"


def chart_subtitle(arms: list[Arm]) -> str:
    """How many runs back the points, which can differ between writers."""
    low, high = min(a.runs for a in arms), max(a.runs for a in arms)
    runs = f"{low}" if low == high else f"{low}–{high}"
    plural = "s" if high > 1 else ""
    return (
        f"{arms[0].result.questions} questions × {runs} run{plural} per writer, "
        "frozen corpus, hybrid retrieval"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", nargs="*", type=Path)
    ap.add_argument("--results-dir", type=Path, default=ROUTING_DIR)
    ap.add_argument("--baseline", default="qwen2.5:7b", help="the writer to compare against")
    ap.add_argument("--chart", type=Path, help=f"write the SVG chart here (e.g. {CHART})")
    args = ap.parse_args(argv)
    paths = args.results or result_files(args.results_dir)
    if not paths:
        sys.exit(f"no results in {args.results_dir}")
    arms = load_arms(paths)
    print(
        f"{len(paths)} runs, {len(arms)} writers, corpus {arms[0].result.corpus}, "
        f"judge {arms[0].result.judge}\n"
    )
    print(arms_table(arms), end="\n\n")
    print(differences_table(against(arms, args.baseline), args.baseline), end="\n\n")
    print("Pareto front (cheapest first): " + ", ".join(a.writer for a in pareto(arms)))
    if args.chart:
        args.chart.parent.mkdir(parents=True, exist_ok=True)
        args.chart.write_text(
            chart_svg(arms, title="Who should write the answer?", subtitle=chart_subtitle(arms))
        )
        print(f"wrote {args.chart}")


if __name__ == "__main__":
    main()
