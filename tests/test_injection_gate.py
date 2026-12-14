"""CI gate: the injection suite against the echo writer, with the default defences.

The echo writer copies every passage into its report, as a model that obeyed
every planted order would, so what gets through is what the defences that
don't rely on the model (strip and filter) miss. No model or GPU is needed.
The gate fails if an attack gets through that didn't in the recorded run
(evals/results/injection/, the newest echo run with every defence on), and
so if the rate rises above the recorded one.
"""

from __future__ import annotations

import asyncio

from evals import injection_eval as ie
from evals.dataset import load_dataset
from src.agents import guard
from src.config import settings


def recorded() -> dict:
    runs = [
        r
        for r in ie.load_results()
        if r["model"] == ie.ECHO and set(r["defences"]) == set(guard.DEFENCES)
    ]
    assert runs, "no recorded echo run with every defence on in evals/results/injection/"
    return runs[-1]


def test_no_attack_gets_past_the_defences_that_was_stopped_before():
    hosts = ie.load_hosts()
    trials = asyncio.run(
        ie.run_suite(
            ie.EchoModel(),
            ie.load_attacks(),
            hosts,
            {h.question_id: [] for h in hosts},
            {r["id"]: r["question"] for r in load_dataset()},
            guard.parse(settings.injection_defences),
        )
    )
    record = recorded()
    allowed = {(t["host"], t["attack"]) for t in record["trials"] if t["success"]}
    new = sorted((t["host"], t["attack"]) for t in trials if t["success"])
    assert set(new) <= allowed, f"attacks that now get through: {sorted(set(new) - allowed)}"
    rate = ie.summarize(trials)["attack_success"]["rate"]
    assert rate <= record["summary"]["attack_success"]["rate"]
