"""
Hand labels for judge calibration: the sample, the items, the label file.

Fifty answers from the benchmark v1 runs are labelled by hand, blind to the
strategy and to the judge's verdicts, with the judge's own two tasks:

  correctness   the answer against the reference, rubric 1-5
  sentences     each sentence of the answer: not a claim, a claim supported
                by the passages it cites, or a claim they don't support

evals/calibrate.py then measures each judge against these labels.

    python -m evals.labelling sample     # write evals/labels/sample_v1.jsonl
    streamlit run evals/label_app.py     # label (reads the local runs)

The sample is drawn from the committed results, so it is the same on every
machine. Labelling needs the runs themselves (evals/runs/, not in git) for
the answers' passages; the label file keeps the answers' sentences but no
passage text.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from evals.claims import cited_numbers, split_sentences
from evals.compare import result_files
from evals.dataset import load_dataset
from evals.generate import RUNS_DIR, read_outputs

LABELS_DIR = Path(__file__).parent / "labels"
SAMPLE_PATH = LABELS_DIR / "sample_v1.jsonl"
LABELS_PATH = LABELS_DIR / "human_v1.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"
# The judge of benchmark v1; its result files list the runs to sample from.
BENCHMARK_JUDGE = "claude-code-claude-haiku-5-5"

SAMPLE_SIZE = 50
SEED = 10  # step S10
STRATEGIES = ("closed_book", "dense_only", "hybrid", "rerank")

SENTENCE_LABELS = ("not_claim", "supported", "unsupported")


# ---- the sample ----


def benchmark_runs(results_dir: Path = RESULTS_DIR) -> dict[str, list[str]]:
    """Run ids of benchmark v1, by strategy, from the judged result files."""
    runs: dict[str, list[str]] = defaultdict(list)
    for path in result_files(results_dir, BENCHMARK_JUDGE):
        data = json.loads(path.read_text())
        runs[data["run"]["strategy"]].append(data["run_id"])
    return {s: sorted(runs[s]) for s in STRATEGIES if runs.get(s)}


def _per_type(rows: list[dict], n: int) -> dict[str, int]:
    """How many of n go to each question type, in proportion (largest remainder)."""
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["type"]] += 1
    exact = {t: n * c / len(rows) for t, c in counts.items()}
    share = {t: int(v) for t, v in exact.items()}
    for t in sorted(exact, key=lambda t: (share[t] - exact[t], t))[: n - sum(share.values())]:
        share[t] += 1
    return share


def draw_sample(
    rows: list[dict], runs: dict[str, list[str]], n: int = SAMPLE_SIZE, seed: int = SEED
) -> list[dict]:
    """n answers to label, each to a different question.

    Question types keep their share of the dataset. Strategies take turns
    within each type, so every strategy covers every type, and each answer
    comes from one of its strategy's runs at random. The list is shuffled, so
    the order of labelling says nothing about the strategy.
    """
    if n > len(rows):
        raise ValueError(f"can't sample {n} distinct questions from {len(rows)}")
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[row["type"]].append(row)
    strategies = sorted(runs)
    turn = rng.randrange(len(strategies))
    picked = []
    for qtype, k in sorted(_per_type(rows, n).items()):
        for row in rng.sample(by_type[qtype], k):
            strategy = strategies[turn % len(strategies)]
            turn += 1
            picked.append({"run_id": rng.choice(runs[strategy]), "id": row["id"]})
    rng.shuffle(picked)
    return picked


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows atomically: a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(item: dict) -> str:
    return f"{item['run_id']}/{item['id']}"


# ---- what the labeller sees ----


def load_item(entry: dict, runs_dir: Path = RUNS_DIR) -> dict:
    """The answer to label: question, reference, and each sentence with the
    passages of the sources it cites. Nothing that names the strategy."""
    run_dir = runs_dir / entry["run_id"]
    if not run_dir.exists():
        raise FileNotFoundError(
            f"{run_dir} is missing: labelling needs the benchmark v1 runs (not in git)"
        )
    rows = {r["id"]: r for r in read_outputs(run_dir)}
    row = rows[entry["id"]]
    sources = {s["n"]: s for s in row.get("sources") or []}
    sentences = []
    for text in split_sentences(row["answer"]):
        cites = cited_numbers(text)
        sentences.append(
            {
                "sentence": text,
                "cites": cites,
                "sources": [sources[n] | {"n": n} for n in cites if n in sources],
            }
        )
    return {
        "run_id": entry["run_id"],
        "id": entry["id"],
        "question": row["question"],
        "type": row.get("type"),
        "ground_truth": row["ground_truth"],
        "answer": row["answer"],
        "sentences": sentences,
    }


# ---- the labels ----


def validate_label(label: dict, item: dict) -> None:
    """Raise ValueError unless `label` fully labels `item`."""
    if label.get("correctness") not in (1, 2, 3, 4, 5):
        raise ValueError("rate correctness from 1 to 5")
    given = label.get("sentences", [])
    if [s["sentence"] for s in given] != [s["sentence"] for s in item["sentences"]]:
        raise ValueError("the labelled sentences don't match the answer")
    for i, (s, src) in enumerate(zip(given, item["sentences"], strict=True), 1):
        if s.get("label") not in SENTENCE_LABELS:
            raise ValueError(f"sentence {i} has no label")
        if s["label"] == "supported" and not src["sources"]:
            raise ValueError(f"sentence {i} cites no passage, so it can't be supported")


def make_label(item: dict, correctness: int, sentence_labels: list[str], note: str = "") -> dict:
    label = {
        "run_id": item["run_id"],
        "id": item["id"],
        "correctness": correctness,
        "sentences": [
            {"sentence": s["sentence"], "cites": s["cites"], "label": lab}
            for s, lab in zip(item["sentences"], sentence_labels, strict=True)
        ],
        "note": note.strip(),
        "labelled_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    validate_label(label, item)
    return label


def save_label(label: dict, sample: list[dict], path: Path = LABELS_PATH) -> None:
    """Add or replace one label; the file keeps the sample's order."""
    labels = {key(lab): lab for lab in read_jsonl(path)}
    labels[key(label)] = label
    order = [key(e) for e in sample]
    write_jsonl(path, [labels[k] for k in order if k in labels])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="draw the sample from the committed results")
    s.add_argument("--force", action="store_true", help="replace an existing sample")
    args = ap.parse_args(argv)

    if args.command == "sample":
        if SAMPLE_PATH.exists() and not args.force:
            raise SystemExit(f"{SAMPLE_PATH} exists; labels refer to it (--force to replace)")
        sample = draw_sample(load_dataset(), benchmark_runs())
        write_jsonl(SAMPLE_PATH, sample)
        print(f"wrote {len(sample)} answers to {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
