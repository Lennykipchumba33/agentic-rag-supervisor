"""The three specialised agents the supervisor can route to.

Each agent does one job and returns state. None of them decides where to go
next, which is what keeps routing testable in one place.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from graph import State
from guard import GuardLog, label_notes, screen_passages

Documents = dict[str, str]


STOPWORDS = {
    "the", "and", "for", "what", "does", "how", "much", "many", "cost", "costs",
    "per", "are", "was", "were", "with", "from", "that", "this", "you", "your",
    "our", "can", "will", "would", "should", "there", "their", "have", "has",
}


def _terms(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9]+", text.lower())
        if len(w) > 2 and w not in STOPWORDS
    }


def _normalise(terms: set[str]) -> set[str]:
    """Strip plural endings so 'items' matches 'item' and 'refunds' matches 'refund'."""
    out = set()
    for t in terms:
        out.add(t)
        if t.endswith("ies") and len(t) > 4:
            out.add(t[:-3] + "y")
        elif t.endswith("es") and len(t) > 4:
            out.add(t[:-2])
        elif t.endswith("s") and len(t) > 3:
            out.add(t[:-1])
    return out


class RetrievalAgent:
    """Pulls the passages worth reasoning over. Lexical on purpose, so it is inspectable."""

    def __init__(self, documents: Documents, top_k: int = 3,
                 log: GuardLog | None = None, screen: bool = True) -> None:
        self.documents = documents
        self.top_k = top_k
        # Shared, so a poisoned document anywhere in the run is visible at the end.
        self.log = log if log is not None else GuardLog()
        self.screen = screen

    def __call__(self, state: State) -> State:
        query = _normalise(_terms(state.question))
        scored = []
        for doc_id, text in self.documents.items():
            overlap = len(query & _normalise(_terms(text)))
            if overlap:
                scored.append((overlap, doc_id, text))
        scored.sort(key=lambda row: row[0], reverse=True)
        passages = [f"{doc_id}: {text}" for _, doc_id, text in scored[: self.top_k]]
        if self.screen:
            # A passage goes into the prompt, so it is a prompt channel. Refuse the
            # ones that carry instructions instead of passing them to the generator.
            kept = screen_passages(passages, self.log)
            if len(kept) != len(passages):
                state.notes.append(
                    f"{len(passages) - len(kept)} passage(s) refused as injection attempts")
            passages = kept
        state.passages = passages
        if not scored:
            state.notes.append("retrieval found nothing above zero overlap")
        elif not passages:
            state.notes.append("retrieval returned only passages that failed the injection screen")
        return state


class CalculationAgent:
    """Resolves the arithmetic in a question against the retrieved text.

    Deliberately narrow: it only handles the shapes it recognises and says so
    when it does not, rather than pretending to compute something it cannot.
    """

    # Currency must follow the number, not precede it. An earlier version of this
    # pattern put the currency first and silently matched nothing.
    AMOUNT = re.compile(
        r"(\d[\d,]*)\s*(?:KES|USD|\$)\s*(?:/|per\s+|a\s+)?(day|week|month|year)s?",
        re.IGNORECASE,
    )
    TOTAL_QTY = re.compile(r"(\d[\d,]*)\s+(?:items|units|orders|packages|users)", re.IGNORECASE)

    def __call__(self, state: State) -> State:
        text = " ".join(state.passages)
        amounts = self.AMOUNT.findall(text)
        quantities = self.TOTAL_QTY.findall(text)
        if not amounts and not quantities:
            state.notes.append("calculation skipped: no rate or quantity found in the passages")
            return state

        lines = []
        for value, unit in amounts:
            lines.append(f"rate {value} per {unit}")
        for qty in quantities:
            lines.append(f"quantity {qty}")

        if amounts and quantities:
            rate = float(amounts[0][0].replace(",", ""))
            qty = float(quantities[0].replace(",", ""))
            per = amounts[0][1].lower()
            factor = {"day": 1, "week": 7, "month": 30, "year": 365}[per]
            lines.append(f"projected {rate * qty * factor:.2f} over 365 days")
        state.notes.extend(lines)
        return state


class AnswerAgent:
    """Composes the final answer from retrieved passages and any computed notes.

    The generator is injected so the agent stays testable without a network call.
    """

    def __init__(self, generate: Callable[[str, list[str], list[str]], str]) -> None:
        self.generate = generate

    def __call__(self, state: State) -> State:
        # Notes are another agent's output, so they reach the generator labelled
        # as untrusted data rather than mixed into the instructions.
        state.draft = self.generate(state.question, state.passages, label_notes(state.notes))
        return state
