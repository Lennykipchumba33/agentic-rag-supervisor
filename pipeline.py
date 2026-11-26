"""Wire the supervisor and agents into one callable pipeline."""

from __future__ import annotations

from collections.abc import Callable

from agents import AnswerAgent, CalculationAgent, RetrievalAgent
from graph import Budget, State, Supervisor, run_graph

DOCUMENTS: dict[str, str] = {
    "delivery-rates": (
        "Standard delivery costs 300 KES per day per rider on the standard tier. "
        "Express delivery costs 550 KES per day per rider."
    ),
    "volume": (
        "The current schedule covers 40 items per day across two riders."
    ),
    "returns-policy": (
        "Customers may return unopened items within thirty days. "
        "Refunds reach the original payment method in five to ten working days."
    ),
    "warranty": (
        "Solar panels carry a ten year warranty and inverters carry five years."
    ),
}


def default_generator(question: str, passages: list[str], notes: list[str]) -> str:
    """Placeholder for an LLM call. Everything under test is the routing and evidence path."""
    if not passages:
        return "I cannot answer that from the available documents."
    body = " ".join(passages)
    extra = (" " + "; ".join(notes)) if notes else ""
    return f"Based on the retrieved evidence: {body[:240]}{extra}"


def build(nodes: dict[str, Callable] | None = None) -> Callable[[str], State]:
    agents = {
        "retrieve": RetrievalAgent(DOCUMENTS),
        "calculate": CalculationAgent(),
        "answer": AnswerAgent(default_generator),
    }
    if nodes:
        agents.update(nodes)
    supervisor = Supervisor(Budget(max_steps=8, max_retrievals=2))
    give_up = lambda s: s

    return lambda question: run_graph(
        question,
        {**agents, "give_up": give_up},
        supervisor,
        Budget(max_steps=8, max_retrievals=2),
    )
