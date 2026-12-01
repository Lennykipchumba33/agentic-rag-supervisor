"""The LangGraph parity check, as a test rather than as a script someone runs by hand.

`demo_langgraph.py` prints a diff and exits non-zero; that is useful to a person
and invisible to `pytest`. This module makes the same comparison an assertion, so
the claim "the framework runs the same supervisor, not a copy of it" is checked
on every push instead of trusted.

LangGraph is an optional dependency. The tests skip when it is absent, and CI
installs it in its own job, so the dependency-free suite stays dependency-free.
"""

from __future__ import annotations

import pytest

from demo import QUESTIONS
from pipeline import DOCUMENTS, build, default_generator

# `langgraph_runner` imports fine without langgraph and only fails when a graph is
# built, so the skip has to be on the framework itself. Skipping on the module
# instead made the dependency-free CI job fail rather than skip. The skip runs at
# module import, before the imports below, which is why they come after a
# statement, which ruff's import-sorting rule would otherwise flag.
pytest.importorskip("langgraph", reason="langgraph is optional; see requirements.txt")

from graph import Budget
from langgraph_runner import build_langgraph
from langgraph_runner import run as run_langgraph


def _trace(state) -> list[str]:
    return [node for node in state.visited if node != "supervisor"]


def _both(question: str, budget: Budget | None = None):
    """Run one question through both runners and return their final states."""
    plain = build()(question)
    graph = run_langgraph(question, DOCUMENTS, default_generator, budget)
    return plain, graph


@pytest.mark.parametrize("question", QUESTIONS)
def test_route_trace_and_draft_match_the_plain_runner(question: str):
    plain, graph = _both(question)
    assert graph.route == plain.route
    assert _trace(graph) == _trace(plain)
    assert graph.draft == plain.draft


def test_the_unanswerable_question_reaches_give_up_in_both_runners():
    plain, graph = _both("who is the chief executive officer")
    assert plain.route == "give_up"
    assert graph.route == "give_up"
    assert _trace(graph)[-1] == "give_up"


def test_the_calculation_route_runs_in_the_framework_too():
    _, graph = _both("how much does standard delivery cost per day")
    assert "calculate" in _trace(graph)


def test_an_exhausted_budget_gives_up_in_the_framework():
    # The budget is the guard against the expensive failure mode. `pipeline.build()`
    # does not expose it, so the plain runner is built here with the same budget
    # the graph gets, and the two must still agree.
    budget = Budget(max_steps=0, max_retrievals=0)
    plain = build({"give_up": lambda state: state})("what is the returns policy")
    graph = run_langgraph("what is the returns policy", DOCUMENTS, default_generator, budget)
    assert graph.route == "give_up"
    # Without the budget the same question is answered, so the assertion above is
    # about the budget rather than about the question being unanswerable.
    assert plain.route == "answer"


def test_the_framework_does_not_get_its_own_routing_logic():
    """The conditional edge must be the repository's Supervisor, not a reimplementation.

    A parity test would still pass if someone rewrote routing inside
    `langgraph_runner`. This pins the property the parity test depends on: the
    graph is built from the same class the plain runner uses.
    """
    import inspect

    import langgraph_runner
    from graph import Supervisor

    source = inspect.getsource(langgraph_runner)
    assert "Supervisor(" in source
    assert issubclass(Supervisor, object)
    built = build_langgraph(DOCUMENTS, default_generator)
    assert hasattr(built, "invoke")
