"""Run the same questions through the plain runner and through LangGraph, and diff them.

    pip install -r requirements.txt
    python demo_langgraph.py

If the two runners disagree on route or trace, this script exits non-zero. That is
the whole claim being checked: the framework runs the same supervisor, not a copy
of it.
"""

from __future__ import annotations

import sys

from demo import QUESTIONS
from pipeline import DOCUMENTS, build, default_generator

NODE_NAMES = {
    "retrieve": "RetrievalAgent",
    "calculate": "CalculationAgent",
    "answer": "AnswerAgent",
    "give_up": "terminal",
}


def trace(state) -> str:
    return " -> ".join(NODE_NAMES.get(n, n) for n in state.visited if n != "supervisor")


def main() -> int:
    try:
        from langgraph_runner import run as run_langgraph
    except RuntimeError as exc:
        print(exc)
        return 1

    ask = build()
    mismatches = 0
    for question in QUESTIONS:
        plain = ask(question)
        graph = run_langgraph(question, DOCUMENTS, default_generator)
        same_route = plain.route == graph.route
        same_trace = trace(plain) == trace(graph)
        same_draft = plain.draft == graph.draft
        status = "OK  " if (same_route and same_trace and same_draft) else "DIFF"
        if status == "DIFF":
            mismatches += 1
        print(f"{status} Q: {question}")
        print(f"     plain     : route={plain.route} trace={trace(plain)}")
        print(f"     langgraph : route={graph.route} trace={trace(graph)}")

    print()
    print(f"{len(QUESTIONS) - mismatches}/{len(QUESTIONS)} questions agree between runners")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
