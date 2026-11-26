"""A small, dependency-free multi-agent graph.

This mirrors the LangGraph execution model on purpose: typed state passed
between nodes, a supervisor deciding the route, and an explicit budget that
stops the loop. It has no third-party dependencies so the control flow can be
tested directly, but the shapes are the ones LangGraph uses, so the same
supervisor and agents can be dropped into a real LangGraph StateGraph by
wrapping each node in `graph.add_node(name, node)`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum


class Route(str, Enum):
    RETRIEVE = "retrieve"
    CALCULATE = "calculate"
    ANSWER = "answer"
    GIVE_UP = "give_up"


@dataclass
class State:
    question: str
    passages: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    draft: str = ""
    steps: int = 0
    visited: list[str] = field(default_factory=list)
    route: str = Route.RETRIEVE.value

    def record(self, node: str) -> None:
        self.visited.append(node)
        self.steps += 1


@dataclass(frozen=True)
class Budget:
    max_steps: int = 8
    max_retrievals: int = 2


class Supervisor:
    """Decides the next node from the state. This is the only place routing lives."""

    def __init__(self, budget: Budget | None = None) -> None:
        self.budget = budget or Budget()

    def __call__(self, state: State) -> str:
        state.record("supervisor")

        if state.steps > self.budget.max_steps:
            state.route = Route.GIVE_UP.value
            return state.route

        retrievals = state.visited.count("retrieve")
        has_evidence = bool(state.passages)
        needs_maths = any(
            token in state.question.lower()
            for token in ("how much", "total", "how many days", "calculate", "per year", "cost")
        )
        maths_done = any(n.startswith("calculate") for n in state.visited)
        answered = bool(state.draft)

        if not has_evidence and retrievals < self.budget.max_retrievals:
            state.route = Route.RETRIEVE.value
        elif needs_maths and has_evidence and not maths_done:
            state.route = Route.CALCULATE.value
        elif has_evidence and not answered:
            state.route = Route.ANSWER.value
        else:
            state.route = Route.GIVE_UP.value
        return state.route


def run_graph(
    question: str,
    nodes: dict[str, Callable[[State], State]],
    supervisor: Supervisor,
    budget: Budget | None = None,
) -> State:
    """Execute until the supervisor routes to a terminal node or the budget runs out."""
    state = State(question=question)
    terminal = {Route.GIVE_UP.value, Route.ANSWER.value}
    while True:
        route = supervisor(state)
        node = nodes.get(route)
        if node is None:
            raise KeyError(f"no node registered for route {route!r}")
        state = node(state)
        state.record(route)
        if route in terminal:
            return state
        if state.steps > (budget or Budget()).max_steps:
            state.route = Route.GIVE_UP.value
            return state
