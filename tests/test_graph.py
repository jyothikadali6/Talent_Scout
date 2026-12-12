import os

os.environ.setdefault("OFFLINE", "1")

from langgraph.types import Command  # noqa: E402

from talent_scout.graph import build_graph  # noqa: E402


def test_clear_request_runs_straight_through():
    graph = build_graph()
    config = {"configurable": {"thread_id": "t-clear"}}
    state = graph.invoke(
        {"request": {"role": "Data Analyst", "location": "Bangalore"}}, config
    )
    assert "__interrupt__" not in state
    assert len(state["postings"]) >= 12
    assert state["brief"]["hiring_outlook"] in ("Favourable", "Competitive", "Hard to fill")
    assert state["brief_md"].startswith("# Talent market brief")


def test_ambiguous_request_pauses_and_resumes():
    graph = build_graph()
    config = {"configurable": {"thread_id": "t-ambig"}}
    state = graph.invoke({"request": {"role": "Engineer", "location": "Texas"}}, config)

    assert "__interrupt__" in state
    payload = state["__interrupt__"][0].value
    assert payload["kind"] == "clarify"
    assert 1 <= len(payload["questions"]) <= 3

    state = graph.invoke(Command(resume=["Software Engineer", "Austin, TX"]), config)

    assert "__interrupt__" not in state
    assert state["request"]["role"] == "Software Engineer"
    assert state["request"]["location"] == "Austin, TX"
    # City-scoped fixtures are thin, so the retry loop must have broadened.
    assert state["fetch_rounds"] >= 2
    assert len(state["postings"]) >= 12
    assert state["clarification"][0]["answer"] == "Software Engineer"


def test_empty_market_still_produces_brief():
    graph = build_graph()
    config = {"configurable": {"thread_id": "t-empty"}}
    state = graph.invoke(
        {"request": {"role": "Niche Aquaculture Analyst", "location": "Bangalore"}}, config
    )
    assert "__interrupt__" not in state
    assert state["brief"]["insights"]
