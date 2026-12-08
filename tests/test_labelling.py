"""Hand labels for judge calibration: the sample, the items, the label file, the page."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from evals import labelling
from tests.eval_fixtures import output, write_run

ROWS = [
    {"id": f"q{i:03d}", "type": t}
    for i, t in enumerate(
        ["definition"] * 30 + ["comparison"] * 26 + ["multi_hop"] * 12 + ["unanswerable"] * 10
    )
]  # fmt: skip  - the benchmark's 78 questions, by type
RUNS = {s: [f"run-{s}-{i}" for i in range(3)] for s in labelling.STRATEGIES}


def strategy(entry: dict) -> str:
    return entry["run_id"].split("-")[1]


def test_types_keep_their_share():
    assert labelling._per_type(ROWS, 50) == {
        "definition": 19,
        "comparison": 17,
        "multi_hop": 8,
        "unanswerable": 6,
    }


def test_the_sample_spreads_strategies_over_distinct_questions_of_every_type():
    sample = labelling.draw_sample(ROWS, RUNS)
    assert len(sample) == 50 and len({e["id"] for e in sample}) == 50
    assert sorted(Counter(map(strategy, sample)).values()) == [12, 12, 13, 13]
    types = {r["id"]: r["type"] for r in ROWS}
    for s in labelling.STRATEGIES:
        covered = {types[e["id"]] for e in sample if strategy(e) == s}
        assert covered == {"definition", "comparison", "multi_hop", "unanswerable"}
    assert all(e["run_id"] in RUNS[strategy(e)] for e in sample)


def test_the_sample_is_reproducible_and_shuffled():
    first = labelling.draw_sample(ROWS, RUNS)
    assert first == labelling.draw_sample(ROWS, RUNS)
    assert first != labelling.draw_sample(ROWS, RUNS, seed=11)
    # Not grouped by type or strategy: the order gives nothing away.
    assert [strategy(e) for e in first[:4]] != [strategy(first[0])] * 4


def test_the_sample_comes_from_the_committed_benchmark_results():
    runs = labelling.benchmark_runs()
    assert sorted(runs) == sorted(labelling.STRATEGIES)
    assert all(len(ids) == 3 for ids in runs.values())


def test_the_committed_sample_is_the_one_drawn_from_the_results():
    from evals.dataset import load_dataset

    drawn = labelling.draw_sample(load_dataset(), labelling.benchmark_runs())
    assert labelling.read_jsonl(labelling.SAMPLE_PATH) == drawn


ANSWER = "RRF sums reciprocal ranks [1]. It was proposed in 2009 [2]. Several methods exist."


@pytest.fixture
def runs_dir(tmp_path) -> Path:
    row = output(
        "q001",
        ANSWER,
        sources=[("https://a.example", ["RRF adds 1/(k+rank)."]), ("https://b.example", ["x"])],
        type="definition",
    )
    write_run(tmp_path / "runs", "run-hybrid-0", [row])
    return tmp_path / "runs"


ENTRY = {"run_id": "run-hybrid-0", "id": "q001"}


def test_an_item_shows_sentences_with_their_passages_and_not_the_strategy(runs_dir):
    item = labelling.load_item(ENTRY, runs_dir)
    assert [s["sentence"] for s in item["sentences"]] == [
        "RRF sums reciprocal ranks [1].",
        "It was proposed in 2009 [2].",
        "Several methods exist.",
    ]
    first = item["sentences"][0]
    assert first["cites"] == [1]
    assert first["sources"][0]["passages"][0]["text"] == "RRF adds 1/(k+rank)."
    assert item["sentences"][2]["sources"] == []
    assert "strategy" not in item and "hybrid" not in json.dumps({**item, "run_id": ""})


def test_a_missing_run_says_what_is_needed(tmp_path):
    with pytest.raises(FileNotFoundError, match="benchmark v1 runs"):
        labelling.load_item(ENTRY, tmp_path)


def test_labels_must_be_complete_and_consistent(runs_dir):
    item = labelling.load_item(ENTRY, runs_dir)
    good = ["supported", "unsupported", "not_claim"]
    with pytest.raises(ValueError, match="1 to 5"):
        labelling.make_label(item, None, good)
    with pytest.raises(ValueError, match="sentence 2 has no label"):
        labelling.make_label(item, 4, ["supported", None, "not_claim"])
    with pytest.raises(ValueError, match="sentence 3 cites no passage"):
        labelling.make_label(item, 4, ["supported", "supported", "supported"])
    label = labelling.make_label(item, 4, good, note="  fine ")
    assert [s["label"] for s in label["sentences"]] == good
    assert label["note"] == "fine" and label["correctness"] == 4


def test_saving_replaces_a_label_and_keeps_the_sample_order(runs_dir, tmp_path):
    item = labelling.load_item(ENTRY, runs_dir)
    sample = [{"run_id": "run-x", "id": "q009"}, ENTRY]
    path = tmp_path / "labels.jsonl"
    other = {"run_id": "run-x", "id": "q009", "correctness": 1, "sentences": []}
    labelling.save_label(
        labelling.make_label(item, 2, ["supported"] * 2 + ["not_claim"]), sample, path
    )
    labelling.save_label(other, sample, path)
    labelling.save_label(
        labelling.make_label(item, 5, ["supported"] * 2 + ["not_claim"]), sample, path
    )
    saved = labelling.read_jsonl(path)
    assert [labelling.key(s) for s in saved] == ["run-x/q009", "run-hybrid-0/q001"]
    assert saved[1]["correctness"] == 5


def test_an_existing_sample_is_not_replaced(monkeypatch, tmp_path):
    path = tmp_path / "sample.jsonl"
    path.write_text("{}\n")
    monkeypatch.setattr(labelling, "SAMPLE_PATH", path)
    with pytest.raises(SystemExit, match="labels refer to it"):
        labelling.main(["sample"])


# ---- the page ----


def test_the_page_labels_an_answer_end_to_end(runs_dir, tmp_path, monkeypatch):
    # The UI extra; CI's slimmer environment leaves it out.
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

    sample = tmp_path / "sample.jsonl"
    labelling.write_jsonl(sample, [ENTRY])
    out = tmp_path / "labels.jsonl"
    monkeypatch.setenv("DRA_LABEL_SAMPLE", str(sample))
    monkeypatch.setenv("DRA_LABEL_OUT", str(out))
    monkeypatch.setenv("DRA_LABEL_RUNS", str(runs_dir))

    app = AppTest.from_file(str(Path(labelling.__file__).parent / "label_app.py"))
    app.run(timeout=30)
    assert not app.exception
    page = json.dumps([m.value for m in app.markdown])
    assert "Question q001?" in page and "hybrid" not in page

    app.button[0].click().run(timeout=30)  # nothing chosen yet
    assert "1 to 5" in app.error[0].value and not out.exists()

    sentence_radios = [r for r in app.radio if r.key.split("#")[-1].isdigit()]
    choices = ["supported", "unsupported", "not_claim"]
    for radio, choice in zip(sentence_radios, choices, strict=True):
        radio.set_value(choice)
    app.radio(key="run-hybrid-0/q001#correctness").set_value(4)
    app.button[0].click().run(timeout=30)

    (saved,) = labelling.read_jsonl(out)
    assert saved["correctness"] == 4
    assert [s["label"] for s in saved["sentences"]] == ["supported", "unsupported", "not_claim"]
