from agents import CalculationAgent, RetrievalAgent
from graph import State

DOCS = {
    "rates": "Standard delivery costs 300 KES per day per rider.",
    "returns": "Customers may return unopened items within thirty days. Refunds take five to ten days.",
}


def test_retrieval_picks_the_matching_document():
    state = RetrievalAgent(DOCS)(State(question="what is the returns policy"))
    assert state.passages
    assert state.passages[0].startswith("returns")


def test_retrieval_ranks_by_overlap_not_document_order():
    state = RetrievalAgent(DOCS)(State(question="standard delivery rider"))
    assert state.passages[0].startswith("rates")


def test_retrieval_normalises_plurals():
    state = RetrievalAgent(DOCS)(State(question="refund timing"))
    assert state.passages
    assert state.passages[0].startswith("returns")


def test_retrieval_records_a_note_when_nothing_matches():
    state = RetrievalAgent(DOCS)(State(question="zzzz qqqq"))
    assert state.passages == []
    assert any("found nothing" in n for n in state.notes)


def test_retrieval_respects_top_k():
    many = {f"d{i}": f"delivery note {i}" for i in range(10)}
    assert len(RetrievalAgent(many, top_k=2)(State(question="delivery")).passages) == 2


def test_calculation_ignores_plain_day_counts():
    # "five to ten days" is a duration, not a rate. It must not be read as money.
    state = State(question="how much", passages=["Refunds take five to ten working days."])
    CalculationAgent()(state)
    assert not any(n.startswith("rate") for n in state.notes)
    assert any("skipped" in n for n in state.notes)


def test_calculation_extracts_a_currency_rate():
    state = State(question="how much", passages=["Standard delivery costs 300 KES per day."])
    CalculationAgent()(state)
    assert any("rate 300 per day" in n for n in state.notes)


def test_calculation_projects_a_total():
    state = State(
        question="how much for 40 items",
        passages=["Standard delivery costs 300 KES per day.", "Covers 40 items per day."],
    )
    CalculationAgent()(state)
    assert any("projected 12000.00" in n for n in state.notes)


def test_calculation_says_nothing_when_there_is_nothing_to_compute():
    state = State(question="warranty", passages=["Solar panels carry ten years."])
    CalculationAgent()(state)
    assert any("skipped" in n for n in state.notes)
