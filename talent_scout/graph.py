"""Graph assembly: nodes, conditional edges, checkpointer.

Topology:

    START -> intake -> (clarify?) -> plan -> (approve?) -> fetch -> (enough?) -> analyse -> brief -> END
                         |                           |         |
                         +--> plan (after answers)    |         +--> broaden -> fetch  (retry loop)

The two examined routing decisions are conditional edges:
    route_after_intake  -- clarify or skip (Step 2)
    route_after_fetch   -- analyse, or broaden and fetch again (Step 3), capped
                            at MAX_ROUNDS so the run always terminates.
An optional third conditional edge routes the plan-approval pause.
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .nodes.fetch import MAX_ROUNDS, MIN_POSTINGS
from .state import GraphState


def route_after_intake(state: dict) -> str:
    return "clarify" if state.get("clarify_needed") else "plan"


def route_after_plan(state: dict) -> str:
    if state.get("approve_plan") and not state.get("plan_approved"):
        return "approve_plan"
    return "fetch"


def route_after_approval(state: dict) -> str:
    return "fetch" if state.get("plan_approved") else "plan"


def route_after_fetch(state: dict) -> str:
    postings = state.get("postings", [])
    rounds = state.get("fetch_rounds", 0)
    if len(postings) >= MIN_POSTINGS or rounds >= MAX_ROUNDS:
        return "analyse"
    return "broaden"


def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("intake", nodes.intake_node)
    graph.add_node("clarify", nodes.clarify_node)
    graph.add_node("plan", nodes.plan_node)
    graph.add_node("approve_plan", nodes.approve_plan_node)
    graph.add_node("fetch", nodes.fetch_node)
    graph.add_node("broaden", nodes.broaden_node)
    graph.add_node("analyse", nodes.analyse_node)
    graph.add_node("brief", nodes.brief_node)

    graph.add_edge(START, "intake")

    graph.add_conditional_edges(
        "intake", route_after_intake, {"clarify": "clarify", "plan": "plan"}
    )
    graph.add_edge("clarify", "plan")

    graph.add_conditional_edges(
        "plan",
        route_after_plan,
        {"approve_plan": "approve_plan", "fetch": "fetch"},
    )
    graph.add_conditional_edges(
        "approve_plan",
        route_after_approval,
        {"fetch": "fetch", "plan": "plan"},
    )

    graph.add_edge("broaden", "fetch")
    graph.add_conditional_edges(
        "fetch",
        route_after_fetch,
        {"analyse": "analyse", "broaden": "broaden"},
    )

    graph.add_edge("analyse", "brief")
    graph.add_edge("brief", END)

    return graph.compile(checkpointer=MemorySaver())
