"""Comparing judged runs: bootstrap CIs, paired tests, Holm, the README table."""

from __future__ import annotations

import json
import random

import pytest

from evals import compare as cmp

# ---- statistics on known data ----


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    values = [0.0, 0.25, 0.5, 0.75, 1.0] * 8
    lo, hi = cmp.bootstrap_ci(values)
    assert lo < 0.5 < hi
    assert (lo, hi) == cmp.bootstrap_ci(values)  # fixed seed
    assert 0.35 < lo and hi < 0.65  # sd ~0.36, n=40 -> half-width ~0.11


def test_bootstrap_ci_of_a_constant_is_a_point():
    assert cmp.bootstrap_ci([0.7] * 10) == pytest.approx((0.7, 0.7))


def test_bootstrap_ci_needs_two_values():
    assert cmp.bootstrap_ci([1.0]) is None and cmp.bootstrap_ci([]) is None


def test_bootstrap_ci_narrows_with_more_data():
    rng = random.Random(1)
    small = [rng.random() for _ in range(10)]
    large = [rng.random() for _ in range(200)]
    width = lambda ci: ci[1] - ci[0]  # noqa: E731
    assert width(cmp.bootstrap_ci(large)) < width(cmp.bootstrap_ci(small))


def test_paired_bootstrap_p():
    assert cmp.paired_bootstrap_p([0.0] * 10) == 1.0
    assert cmp.paired_bootstrap_p([0.5] * 10) == pytest.approx(1 / 1001)  # no null resample as far
    assert cmp.paired_bootstrap_p([0.1, -0.1] * 10) > 0.5
    assert cmp.paired_bootstrap_p([]) == 1.0


def test_average_ranks_share_ties():
    assert cmp._average_ranks([3.0, 1.0, 3.0, 2.0]) == [3.5, 1.0, 3.5, 2.0]


def test_wilcoxon_known_value():
    # 10 distinct positive differences: W+ = 55, mean 27.5, var 96.25,
    # z = 27.5 / 9.8107 = 2.803, two-sided p = 0.00506.
    assert cmp.wilcoxon_p([float(i) for i in range(1, 11)]) == pytest.approx(0.00506, abs=1e-5)
    assert cmp.wilcoxon_p([0.0, 0.0]) == 1.0
    assert cmp.wilcoxon_p([1.0, -1.0, 2.0, -2.0]) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(5))
def test_wilcoxon_matches_scipy(seed):
    stats = pytest.importorskip("scipy.stats")
    rng = random.Random(seed)
    # Rubric-like data: many ties and zeros, as in real judge scores.
    diffs = [rng.choice([-0.5, -0.25, 0, 0, 0.25, 0.25, 0.5, 0.75]) for _ in range(30)]
    expected = stats.wilcoxon(diffs, zero_method="wilcox", correction=False, method="approx")
    assert cmp.wilcoxon_p(diffs) == pytest.approx(expected.pvalue, rel=1e-9)


def test_holm_known_values():
    # Sorted p = .01, .02, .03, .04 with m=4: 4*.01=.04, 3*.02=.06, 2*.03=.06, 1*.04=.04 -> .06
    assert cmp.holm([0.03, 0.01, 0.04, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert cmp.holm([0.5, 0.9]) == [1.0, 1.0]
    assert cmp.holm([]) == []


def test_holm_matches_statsmodels_when_installed():
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    p = [0.001, 0.2, 0.013, 0.04, 0.5, 0.0049]
    expected = multitest.multipletests(p, method="holm")[1]
    assert cmp.holm(p) == pytest.approx(list(expected))


# ---- results ----


def _result_file(
    results_dir,
    strategy,
    scores,
    judge="ollama/fake",
    judged_at="2026-12-07T10:00:00",
    corpus="v1",
    run=None,
    commit="abc",
    dataset="d",
    settings=None,
):
    """A judge result whose questions score `scores` (None = crashed question)."""
    run_id = run or f"run-{strategy}"
    questions = [
        {
            "id": f"q{i:03d}",
            "question": "?",
            "error": "Boom" if s is None else None,
            "metrics": {}
            if s is None
            else {"correctness": s, "faithfulness": s, "latency_sec": 10.0},
        }
        for i, s in enumerate(scores)
    ]
    errors = sum(s is None for s in scores)
    data = {
        "run_id": run_id,
        "run": {
            "strategy": strategy,
            "git": {"commit": commit, "dirty": False},
            "dataset": {"sha256": dataset},
            "corpus": {"version": corpus},
            "settings": settings or {},
        },
        "judge": {"spec": judge},
        "judged_at": judged_at,
        "aggregate": {"questions": len(scores), "error_rate": errors / len(scores)},
        "questions": questions,
    }
    path = results_dir / f"{run_id}-{judged_at[-2:]}__{judge.replace('/', '-')}.json"
    path.write_text(json.dumps(data))
    return path


def test_crashed_questions_are_left_out_of_the_means(tmp_path):
    result = cmp.load_result(_result_file(tmp_path, "hybrid", [1.0, None, 0.5]))
    assert result.values["correctness"] == {"q000": 1.0, "q002": 0.5}
    assert result.error_rate == pytest.approx(1 / 3)


def test_the_ladder_compares_consecutive_strategies_on_shared_questions(tmp_path):
    results = cmp.ladder_order(
        [
            cmp.load_result(_result_file(tmp_path, "hybrid", [1.0, 1.0, 1.0, None])),
            cmp.load_result(_result_file(tmp_path, "closed_book", [0.0, 0.25, 0.0, 0.5])),
            cmp.load_result(_result_file(tmp_path, "dense_only", [0.5, 0.5, 0.75, 1.0])),
        ]
    )
    assert [r.label for r in results] == ["closed_book", "dense_only", "hybrid"]
    comparisons = cmp.compare(results)
    pairs = {(c.a, c.b, c.metric): c for c in comparisons}
    c = pairs[("dense_only", "hybrid", "correctness")]
    assert c.n == 3  # hybrid crashed on q003
    assert c.diff == pytest.approx((0.5 + 0.5 + 0.25) / 3)
    assert ("closed_book", "hybrid", "correctness") not in pairs
    # Holm never lowers a p-value.
    assert all(x.p_wilcoxon_holm >= x.p_wilcoxon for x in comparisons)


def test_baseline_compares_everything_with_one_strategy(tmp_path):
    results = [
        cmp.load_result(_result_file(tmp_path, s, [0.5, 0.5]))
        for s in ("closed_book", "dense_only", "hybrid")
    ]
    pairs = {(c.a, c.b) for c in cmp.compare(results, baseline="closed_book")}
    assert pairs == {("closed_book", "dense_only"), ("closed_book", "hybrid")}
    with pytest.raises(ValueError, match="no result for baseline"):
        cmp.compare(results, baseline="rerank")


def test_result_files_for_one_judge(tmp_path):
    a = _result_file(tmp_path, "hybrid", [0.5], run="r1")
    b = _result_file(tmp_path, "hybrid", [0.5], run="r2")
    other_judge = _result_file(tmp_path, "rerank", [0.5], judge="gemini/flash")
    assert cmp.result_files(tmp_path, "ollama-fake") == sorted([a, b])
    assert set(cmp.result_files(tmp_path)) == {a, b, other_judge}


def test_repeated_runs_pool_into_per_question_means(tmp_path):
    files = [
        _result_file(tmp_path, "hybrid", [1.0, 0.5, 0.0], run="r1"),
        _result_file(tmp_path, "hybrid", [0.5, None, 0.0], run="r2"),  # r2 crashed on q001
        _result_file(tmp_path, "hybrid", [0.0, 0.5, 0.0], run="r3"),
        _result_file(tmp_path, "dense_only", [0.25, 0.25, 0.25]),
    ]
    dense, hybrid = cmp.load_results(files)
    assert dense.run_ids == ["run-dense_only"] and dense.run_means["correctness"] == [0.25]
    assert hybrid.run_ids == ["r1", "r2", "r3"]
    # Each question once, scored by its mean over the runs that answered it.
    assert hybrid.values["correctness"] == {"q000": 0.5, "q001": 0.5, "q002": 0.0}
    assert hybrid.run_means["correctness"] == pytest.approx([0.5, 0.25, 1 / 6])
    assert hybrid.error_rate == pytest.approx(1 / 9) and hybrid.questions == 3
    # The paired test still pairs questions: three, not nine.
    (c,) = [c for c in cmp.compare([dense, hybrid]) if c.metric == "correctness"]
    assert c.n == 3 and c.diff == pytest.approx((0.25 + 0.25 - 0.25) / 3)


def test_dependency_passing_runs_are_their_own_arm(tmp_path):
    on = {"dependency_passing": True}
    files = [
        _result_file(tmp_path, "hybrid", [0.5, 0.5], run="off1"),
        _result_file(tmp_path, "hybrid", [0.5, 0.0], run="off2"),
        _result_file(tmp_path, "hybrid", [1.0, 0.5], run="on1", settings=on),
        _result_file(tmp_path, "hybrid", [1.0, 1.0], run="on2", settings=on),
    ]
    results = cmp.load_results(files)
    by_label = {r.label: r for r in results}
    assert set(by_label) == {"hybrid", "hybrid +deps"}
    assert by_label["hybrid"].run_ids == ["off1", "off2"]
    assert by_label["hybrid +deps"].values["correctness"] == {"q000": 1.0, "q001": 0.75}
    (c,) = [c for c in cmp.compare(results, "hybrid") if c.metric == "correctness"]
    assert (c.a, c.b, c.n) == ("hybrid", "hybrid +deps", 2)


def test_verified_runs_are_their_own_arm(tmp_path):
    files = [
        _result_file(tmp_path, "hybrid", [0.5, 0.5], run="off"),
        _result_file(tmp_path, "hybrid", [1.0, 0.5], run="on", settings={"verify_claims": True}),
    ]
    assert {r.label for r in cmp.load_results(files)} == {"hybrid", "hybrid +verify"}


@pytest.mark.parametrize(
    ("change", "what"),
    [
        ({"commit": "fff"}, "commits"),
        ({"corpus": "v2"}, "corpora"),
        ({"dataset": "e"}, "datasets"),
        ({"judge": "gemini/flash"}, "judges"),
    ],
)
def test_only_repeats_of_one_setup_are_pooled(tmp_path, change, what):
    a = _result_file(tmp_path, "hybrid", [0.5], run="r1")
    b = _result_file(tmp_path, "hybrid", [0.5], run="r2", **change)
    with pytest.raises(ValueError, match=f"different {what}"):
        cmp.load_results([a, b])
    with pytest.raises(SystemExit, match=f"different {what}"):
        cmp.main([str(a), str(b)])


def test_the_report_shows_the_run_to_run_spread(tmp_path):
    files = [
        _result_file(tmp_path, "hybrid", [1.0, 0.5], run="r1"),
        _result_file(tmp_path, "hybrid", [0.5, 0.5], run="r2"),
        _result_file(tmp_path, "dense_only", [0.5, 0.25]),
    ]
    text = cmp.report(cmp.load_results(files))
    assert "| `hybrid` | 2 | 0% of 2 | 0.62 [" in text
    assert "Each question's score is its mean over the strategy's runs" in text
    assert "| `hybrid` | 0.75 / 0.50 | 0.75 / 0.50 | 10.0 / 10.0 |" in text
    assert "| `dense_only` | 0.38" not in text.split("Run to run")[1]  # one run: no spread row
    assert "`hybrid`: runs `r1`, `r2`" in text


def test_the_breakdown_by_question_type(tmp_path):
    files = [
        _result_file(tmp_path, "dense_only", [0.0, 0.5, 1.0]),
        _result_file(tmp_path, "hybrid", [0.5, 0.5, 0.0]),
    ]
    types = {"q000": "multi_hop", "q001": "definition", "q002": "definition"}
    text = cmp.report(cmp.load_results(files), types=types)
    assert "Correctness by question type" in text
    # Commonest type first, the question count in the header.
    assert "| Strategy | definition (2) | multi hop (1) |" in text
    assert "| `dense_only` | 0.75 [0.50, 1.00] (n=2) | 0.00 (n=1) |" in text
    assert "by question type" not in cmp.report(cmp.load_results(files))


def test_question_types_come_from_the_dataset_the_runs_used(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        '{"question": "a", "type": "definition"}\n{"question": "b", "type": "multi_hop"}\n'
    )
    sha = cmp.dataset_sha256(dataset)
    same = cmp.load_results([_result_file(tmp_path, "hybrid", [0.5], dataset=sha)])
    assert cmp.question_types(same, dataset) == {"q001": "definition", "q002": "multi_hop"}
    other = cmp.load_results([_result_file(tmp_path, "rerank", [0.5], dataset="old")])
    assert cmp.question_types(other, dataset) is None  # ids may mean other questions


def test_results_from_different_judges_are_refused(tmp_path, capsys):
    a = _result_file(tmp_path, "hybrid", [0.5])
    b = _result_file(tmp_path, "rerank", [0.5], judge="gemini/flash")
    with pytest.raises(SystemExit, match="different judges"):
        cmp.main([str(a), str(b)])


def test_results_from_different_corpora_are_refused(tmp_path):
    a = _result_file(tmp_path, "hybrid", [0.5])
    b = _result_file(tmp_path, "rerank", [0.5], corpus=None)
    with pytest.raises(SystemExit, match=r"different corpora \(live, v1\)"):
        cmp.main([str(a), str(b)])


def test_the_report_names_the_corpus_or_warns(tmp_path):
    def report(*corpora):
        files = [
            _result_file(tmp_path, s, [0.5], corpus=c)
            for s, c in zip(["dense_only", "hybrid"], corpora, strict=False)
        ]
        return cmp.report([cmp.load_result(f) for f in files])

    assert "Corpus: frozen `v1`." in report("v1", "v1")
    assert "Corpus: live memory (not a benchmark)." in report(None, None)
    assert "read different corpora" in report("v1", None)  # e.g. in the UI


def test_report_and_readme(tmp_path, capsys):
    a = _result_file(tmp_path, "dense_only", [0.25, 0.5, 0.5, 0.75, None])
    b = _result_file(tmp_path, "hybrid", [0.75, 0.75, 1.0, 1.0, 1.0])
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\nIntro.\n\n{cmp.START}\nold table\n{cmp.END}\n\nAfter.\n")

    results = cmp.ladder_order([cmp.load_result(a), cmp.load_result(b)])
    text = cmp.report(results)
    assert "| `dense_only` | 1 | 20% of 5 | 0.50 [" in text
    assert "(n=4)" in text and "(n=5)" in text
    assert "| `dense_only` → `hybrid` | Correctness | 4 | +0.38 [" in text
    # Three tests (correctness, faithfulness, latency): the floor is 3/1001.
    assert "the corrected one can't go below 0.003;" in text
    assert "Judge: `ollama/fake`" in text and "Corpus: frozen `v1`." in text

    cmp.write_readme(text, readme)
    content = readme.read_text()
    assert content.startswith("# Title\n\nIntro.\n\n<!-- results:start -->\n| Strategy")
    assert "old table" not in content and content.endswith("<!-- results:end -->\n\nAfter.\n")
    cmp.write_readme(text, readme)  # idempotent
    assert readme.read_text() == content


def test_readme_without_markers_is_refused(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# No markers\n")
    with pytest.raises(ValueError, match="markers"):
        cmp.write_readme("table", readme)


def test_summary_rows_for_the_ui(tmp_path):
    result = cmp.load_result(_result_file(tmp_path, "hybrid", [0.5, 1.0, None]))
    (row,) = cmp.summary_rows([result])
    assert row["strategy"] == "hybrid" and row["error_rate"] == pytest.approx(1 / 3)
    assert row["correctness"] == 0.75 and row["correctness_n"] == 2
    assert row["correctness_ci"][0] <= 0.75 <= row["correctness_ci"][1]
    assert row["citation_recall"] is None and row["citation_recall_n"] == 0
