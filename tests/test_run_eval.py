"""run_eval: generate then judge, from one command."""

from __future__ import annotations

import json

import pytest

from evals import judge as judge_module
from evals import run_eval
from tests.eval_fixtures import output, write_run
from tests.fakes import FakeLLM


async def test_generates_then_judges_the_same_run(tmp_path, monkeypatch):
    seen = {}

    async def fake_generate(strategy, provider, *, limit, allow_dirty, corpus, runs_dir):
        seen.update(
            strategy=strategy,
            provider=provider,
            limit=limit,
            allow_dirty=allow_dirty,
            corpus=corpus,
        )
        return write_run(runs_dir, "run-x", [output("q1", "An answer.")], strategy)

    monkeypatch.setattr(run_eval, "generate", fake_generate)
    monkeypatch.setattr(judge_module, "git_state", lambda: {"commit": "c", "dirty": False})
    judge = run_eval.Judge(
        "ollama", "fake", FakeLLM({"rating": 5, "reason": "r", "claim": False, "supported_by": []})
    )

    run_id, result = await run_eval.run_eval(
        "closed_book",
        "ollama",
        judge,
        limit=1,
        corpus="v1",
        runs_dir=tmp_path / "runs",
        results_dir=tmp_path / "res",
    )
    assert run_id == "run-x" and result == tmp_path / "res" / "run-x__ollama-fake.json"
    assert json.loads(result.read_text())["aggregate"]["correctness"]["mean"] == 1.0
    assert seen == {
        "strategy": "closed_book",
        "provider": "ollama",
        "limit": 1,
        "allow_dirty": False,
        "corpus": "v1",
    }


def test_cli_rejects_the_old_baseline_option(capsys):
    with pytest.raises(SystemExit):
        run_eval.main(["--strategy", "baseline"])
    assert "invalid choice: 'baseline'" in capsys.readouterr().err


def test_cli_rejects_a_bad_judge_spec():
    with pytest.raises(SystemExit, match="judge must look like"):
        run_eval.main(["--judge", "gpt-4"])
