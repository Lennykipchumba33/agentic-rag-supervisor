"""Run this repository's supervisor and agents inside a real LangGraph StateGraph.

The rest of the repository is dependency-free on purpose: the control flow can be
tested without a framework. This module is the bridge, and it is optional — if
`langgraph` is not installed, nothing else here changes.

The design constraint that makes it worth doing: **the supervisor is not
reimplemented for the framework.** A conditional edge calls the same
`Supervisor` instance the plain-Python runner uses. If routing had to be rewritten
for LangGraph, the plain-Python tests would be testing something the framework
never runs. `demo_langgraph.py` prints both runners side by side on the same
questions so the claim "same routing, same trace" is checked, not asserted.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

from agents import AnswerAgent, CalculationAgent, RetrievalAgent
from graph import Budget, Route, State, Supervisor


class GraphState(TypedDict, total=False):
    """The channel LangGraph carries between nodes: `graph.State` as a plain dict."""

    question: str
    passages: list[str]
    notes: list[str]
    draft: str
    steps: int
    visited: list[str]
    route: str


def to_graph_state(state: State) -> GraphState:
    return {
        "question": state.question,
        "passages": list(state.passages),
        "notes": list(state.notes),
        "draft": state.draft,
        "steps": state.steps,
        "visited": list(state.visited),
        "route": state.route,
    }


def to_state(data: dict[str, Any]) -> State:
    return State(
        question=data.get("question", ""),
        passages=list(data.get("passages", [])),
        notes=list(data.get("notes", [])),
        draft=data.get("draft", ""),
        steps=data.get("steps", 0),
        visited=list(data.get("visited", [])),
        route=data.get("route", Route.RETRIEVE.value),
    )


def build_langgraph(
    documents: dict[str, str],
    generate: Callable[[str, list[str], list[str]], str],
    budget: Budget | None = None,
):
    """Compile a StateGraph wired from this repository's agents and supervisor."""
    try:
        from langgraph.graph import END, StateGraph
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "langgraph is not installed. `pip install -r requirements.txt`, "
            "or use pipeline.build(), which needs no third-party dependency."
        ) from exc

    budget = budget or Budget()
    supervisor = Supervisor(budget)
    nodes = {
        Route.RETRIEVE.value: RetrievalAgent(documents),
        Route.CALCULATE.value: CalculationAgent(),
        Route.ANSWER.value: AnswerAgent(generate),
        Route.GIVE_UP.value: lambda state: state,
    }
    routing_map = {name: name for name in nodes}
    routing_map[Route.GIVE_UP.value] = END

    def node_for(name: str) -> Callable[[GraphState], GraphState]:
        def node(data: GraphState) -> GraphState:
            state = nodes[name](to_state(data))
            state.record(name)
            # Ask the same supervisor for the route this node leaves by, so the
            # final state carries the route it terminated on - exactly as
            # run_graph() records it. Without this the terminal state would still
            # hold the route the supervisor chose *before* the last node ran.
            # Answer nodes are terminal in the plain runner, so they keep the route
            # they were entered by; every other node records where it hands off to.
            if name != Route.ANSWER.value:
                state.route = supervisor(state)
            return to_graph_state(state)

        node.__name__ = name
        return node

    def route(data: GraphState) -> str:
        # The same Supervisor, unchanged. This is the point of the module.
        return supervisor(to_state(data))

    graph = StateGraph(GraphState)
    for name in nodes:
        graph.add_node(name, node_for(name))
    graph.set_entry_point(Route.RETRIEVE.value)
    for name in nodes:
        graph.add_conditional_edges(name, route, routing_map)
    graph.add_edge(Route.GIVE_UP.value, END)
    return graph.compile()


def run(
    question: str,
    documents: dict[str, str],
    generate: Callable[[str, list[str], list[str]], str],
    budget: Budget | None = None,
) -> State:
    """Ask one question through the compiled graph and return the final State."""
    app = build_langgraph(documents, generate, budget)
    final = to_state(app.invoke({"question": question}))
    # LangGraph stops as soon as an edge resolves to END, so the give-up node's
    # own update may never be applied. Apply it here instead of relying on it:
    # the trace then ends the way run_graph()'s does, with the terminal route
    # recorded, and the two runners are comparable entry for entry.
    if final.route == Route.GIVE_UP.value and (
        not final.visited or final.visited[-1] != Route.GIVE_UP.value
    ):
        final.record(Route.GIVE_UP.value)
    return final
