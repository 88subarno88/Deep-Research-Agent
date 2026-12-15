"""The plan diagram: waves as the orchestrator runs them, states as events arrive."""

from __future__ import annotations

import re

from app.plan_graph import PlanGraph, waves


def sq(sid: str, *deps: str, question: str = "") -> dict:
    return {"id": sid, "question": question or f"What about {sid}?", "depends_on": list(deps)}


PLAN = [sq("q1"), sq("q2", "q1"), sq("q3"), sq("q4", "q2")]


def states(graph: PlanGraph) -> dict[str, str]:
    return {sid: node.state for sid, node in graph.nodes.items()}


def test_waves_follow_the_orchestrator():
    assert waves(PLAN) == {"q1": 0, "q3": 0, "q2": 1, "q4": 2}


def test_a_cycle_or_an_unknown_prerequisite_runs_in_a_last_wave():
    assert waves([sq("a", "b"), sq("b", "a"), sq("c")]) == {"c": 0, "a": 1, "b": 1}
    assert waves([sq("a", "nowhere")]) == {"a": 0}


def test_only_the_first_unfinished_wave_is_searching():
    graph = PlanGraph("Q", PLAN)
    assert states(graph) == {"q1": "searching", "q2": "waiting", "q3": "searching", "q4": "waiting"}

    graph.worker_done({"id": "q1", "n_chunks": 5, "n_docs": 0, "t": 12})
    # q2 can't start until the whole first wave is done, as in run_workers.
    assert states(graph)["q2"] == "waiting"

    graph.worker_done({"id": "q3", "failed": True, "t": 15})
    assert states(graph) == {"q1": "done", "q2": "searching", "q3": "failed", "q4": "waiting"}
    assert graph.nodes["q1"].detail == "5 passages · web · 12 s"
    assert graph.nodes["q3"].detail == "no passages · 15 s"


def test_the_detail_says_where_the_passages_came_from():
    graph = PlanGraph("Q", [sq("a"), sq("b"), sq("c")])
    graph.worker_done({"id": "a", "n_chunks": 4, "n_docs": 4})
    graph.worker_done({"id": "b", "n_chunks": 4, "n_docs": 1})
    graph.worker_done({"id": "c", "n_chunks": 5, "n_docs": 0, "used_memory_only": True})
    assert graph.nodes["a"].detail == "4 passages · docs"
    assert graph.nodes["b"].detail == "4 passages · web + docs"
    assert graph.nodes["c"].detail == "5 passages · memory"


def test_every_sub_question_reaches_the_report():
    graph = PlanGraph("Q", PLAN)
    html, height = graph.render()
    # Question -> q1, q3; q1 -> q2; q2 -> q4; and the two with no dependents -> report.
    assert html.count('<path class="edge') == 6
    assert height > 0 and "Wave 1 · 2 at once" in html and "Wave 3" in html


def classes(html: str) -> list[str]:
    return re.findall(r'class="([^"]*)"', html)


def test_entry_animation_plays_once_and_a_finished_box_pops():
    graph = PlanGraph("Q", PLAN)
    first = classes(graph.render()[0])
    assert "node searching enter" in first
    graph.worker_done({"id": "q1", "n_chunks": 1, "n_docs": 0})
    second = classes(graph.render()[0])
    assert not any("enter" in c for c in second) and "node done pop" in second
    third = classes(graph.render()[0])
    assert not any("pop" in c for c in third)


def test_the_report_box_follows_the_run():
    graph = PlanGraph("Q", [sq("q1")])
    graph.writing(12)
    assert "Report · Writing" in graph.render()[0] and "from 12 passages" in graph.render()[0]
    graph.finished(42.4)
    assert "Report · Ready" in graph.render()[0] and "ready in 42 s" in graph.render()[0]


def test_text_from_the_user_and_the_planner_is_escaped():
    question = '<img src=x onerror="alert(1)"> & more'
    graph = PlanGraph(question, [sq("q1", question=question)])
    html, _ = graph.render()
    assert "<img" not in html and "&lt;img" in html
    assert not re.search(r"onerror=\"alert", html)
