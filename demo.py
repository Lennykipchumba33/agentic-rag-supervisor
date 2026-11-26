"""Trace the graph on a few questions.

    python demo.py

Shows the route the supervisor chose and what each agent contributed. The point
is that every answer can be traced back to a retrieval, and every unanswered
question can be traced to a budget or an empty retrieval.
"""

from pipeline import build

QUESTIONS = [
    "what is the returns policy",
    "how much does standard delivery cost per day",
    "what does standard delivery cost per day for 40 items",
    "what is the warranty on inverters",
    "who is the chief executive officer",
]

NODE_NAMES = {
    "retrieve": "retrieve   (RetrievalAgent)",
    "calculate": "calculate  (CalculationAgent)",
    "answer": "answer     (AnswerAgent)",
    "give_up": "give_up    (terminal)",
}


def main() -> None:
    ask = build()
    for question in QUESTIONS:
        state = ask(question)
        print("=" * 78)
        print(f"Q: {question}")
        nodes = [n for n in state.visited if n != "supervisor"]
        print(f"route: {' -> '.join(NODE_NAMES.get(n, n) for n in nodes)}")
        print(f"steps: {state.steps}")
        if state.passages:
            print("evidence:")
            for p in state.passages:
                print(f"   - {p[:96]}")
        else:
            print("evidence: none retrieved")
        if state.notes:
            print("calculation:")
            for note in state.notes:
                print(f"   - {note}")
        print(f"answer: {state.draft or '[none produced]'}")
        print()


if __name__ == "__main__":
    main()
