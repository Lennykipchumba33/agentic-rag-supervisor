from pipeline import build


def ask(question):
    return build()(question)


def test_simple_question_retrieves_then_answers():
    state = ask("what is the returns policy")
    assert state.visited == ["supervisor", "retrieve", "supervisor", "answer"]
    assert state.draft


def test_maths_question_routes_through_calculate():
    state = ask("how much does standard delivery cost per day")
    assert "calculate" in state.visited
    assert any(n.startswith("rate") for n in state.notes)


def test_calculation_never_runs_without_evidence():
    state = ask("zzzz qqqq")
    assert "calculate" not in state.visited
    assert state.route == "give_up"


def test_unanswerable_question_does_not_invent_an_answer():
    state = ask("who is the chief executive officer")
    assert state.draft == "" or "cannot answer" in state.draft.lower()


def test_evidence_travels_with_the_answer():
    state = ask("what is the warranty on inverters")
    assert state.passages
    assert "warranty" in state.passages[0]


def test_step_count_stays_within_budget():
    state = ask("what does standard delivery cost per day for 40 items")
    assert state.steps <= 8


def test_every_question_reaches_a_terminal_route():
    for q in ["returns", "delivery cost per day", "warranty", "unrelated thing here"]:
        assert ask(q).route in {"answer", "give_up"}
