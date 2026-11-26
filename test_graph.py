import pytest

from graph import Budget, Route, State, Supervisor, run_graph


def _nodes(state):
    """Nodes that do not change the interesting part of the state."""
    return state


def make_supervisor(**kw):
    return Supervisor(Budget(**kw))


def test_fresh_state_routes_to_retrieve():
    assert make_supervisor()(State(question="anything")) == Route.RETRIEVE.value


def test_evidence_without_maths_routes_to_answer():
    state = State(question="plain question", passages=["something"])
    assert make_supervisor()(state) == Route.ANSWER.value


def test_maths_question_with_evidence_routes_to_calculate():
    state = State(question="how much does it cost per year", passages=["300 per year"])
    assert make_supervisor()(state) == Route.CALCULATE.value


def test_maths_already_done_goes_to_answer():
    state = State(
        question="how much does it cost per year",
        passages=["300 per year"],
        visited=["supervisor", "retrieve", "calculate"],
    )
    assert make_supervisor()(state) == Route.ANSWER.value


def test_answered_state_gives_up_rather_than_looping():
    state = State(question="plain", passages=["x"], draft="done")
    assert make_supervisor()(state) == Route.GIVE_UP.value


def test_retrieval_budget_is_enforced():
    state = State(question="plain")
    state.visited = ["retrieve", "retrieve"]
    # budget spent and still no evidence: the supervisor must not retrieve a third time
    assert make_supervisor()(state) == Route.GIVE_UP.value


def test_step_budget_forces_give_up():
    state = State(question="plain", steps=99)
    assert make_supervisor(max_steps=5)(state) == Route.GIVE_UP.value


def test_run_graph_terminates_on_answer():
    def retrieve(state):
        state.passages = ["evidence"]
        return state

    state = run_graph(
        "plain",
        {"retrieve": retrieve, "calculate": lambda s: s,
         "answer": lambda s: s, "give_up": lambda s: s},
        make_supervisor(),
    )
    assert state.route == Route.ANSWER.value
    assert state.passages == ["evidence"]


def test_run_graph_raises_on_missing_node():
    with pytest.raises(KeyError):
        run_graph("plain", {"give_up": lambda s: s}, make_supervisor())
