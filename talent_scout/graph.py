"""Graph assembly: nodes, conditional edges, Send fan-out, checkpointer, Store.

Topology:

    START → intake → load_prefs → (clarify?) → clarify → plan
                                              ↘ plan (skip)
            plan → (approve?) → fetch → route_fetch_or_broaden
                                   ↓              ↓
                               broaden         fan_out (Send x N batches)
                                   ↓              ↓
                                fetch    [analyse_batch] × N  ← parallel
                                                   ↓
                                            merge_batches → brief → save_prefs → END

Two required conditional edges:
    route_after_intake   clarify or skip to plan
    route_fetch_or_send  broaden (too few postings) OR fan-out Send per batch

Send fan-out (RECOMMENDED):
    route_fetch_or_send returns list[Send] when we have enough postings.
    Each Send("analyse_batch", {batch, ...}) runs in parallel.
    merge_batches collects via the batch_results reducer.

LangGraph Store (STRETCH GOAL):
    load_prefs_node reads saved currency/seniority before planning.
    save_prefs_node persists them after the brief is written.
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import nodes
from .nodes.analyse import fan_out_batches
from .nodes.fetch import MAX_ROUNDS, MIN_POSTINGS
from .state import GraphState


# ── routing functions ─────────────────────────────────────────────────────────

def route_after_intake(state: dict) -> str:
    return "clarify" if state.get("clarify_needed") else "plan"


def route_after_plan(state: dict) -> str:
    if state.get("approve_plan") and not state.get("plan_approved"):
        return "approve_plan"
    return "fetch"


def route_after_approval(state: dict) -> str:
    return "fetch" if state.get("plan_approved") else "plan"


def route_fetch_or_send(state: dict) -> str | list[Send]:
    """Either broaden the search OR fan-out Send objects for parallel analysis.

    This is the second required routing decision. When enough postings exist
    (or retries exhausted), return list[Send] — one per batch — so LangGraph
    executes all analyse_batch calls in parallel.
    """
    postings = state.get("postings", [])
    rounds   = state.get("fetch_rounds", 0)

    if len(postings) < MIN_POSTINGS and rounds < MAX_ROUNDS:
        return "broaden"

    # Fan out: one Send per batch → all run in parallel
    return fan_out_batches(state)


# ── graph builder ─────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(GraphState)

    # nodes
    graph.add_node("intake",        nodes.intake_node)
    graph.add_node("load_prefs",    nodes.load_prefs_node)
    graph.add_node("clarify",       nodes.clarify_node)
    graph.add_node("plan",          nodes.plan_node)
    graph.add_node("approve_plan",  nodes.approve_plan_node)
    graph.add_node("fetch",         nodes.fetch_node)
    graph.add_node("broaden",       nodes.broaden_node)
    graph.add_node("analyse_batch", nodes.analyse_batch)   # parallel worker
    graph.add_node("merge_batches", nodes.merge_batches)   # collects results
    graph.add_node("brief",         nodes.brief_node)
    graph.add_node("save_prefs",    nodes.save_prefs_node)

    # edges
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "load_prefs")

    graph.add_conditional_edges(
        "load_prefs",
        route_after_intake,
        {"clarify": "clarify", "plan": "plan"}
    )
    graph.add_edge("clarify", "plan")

    graph.add_conditional_edges(
        "plan",
        route_after_plan,
        {"approve_plan": "approve_plan", "fetch": "fetch"}
    )
    graph.add_conditional_edges(
        "approve_plan",
        route_after_approval,
        {"fetch": "fetch", "plan": "plan"}
    )

    graph.add_edge("broaden", "fetch")

    # KEY: route_fetch_or_send returns either "broaden" (string) or
    # list[Send("analyse_batch", ...)] for the parallel fan-out.
    graph.add_conditional_edges(
        "fetch",
        route_fetch_or_send,
        ["broaden", "analyse_batch"]   # all possible destinations
    )

    # All analyse_batch instances converge on merge_batches
    graph.add_edge("analyse_batch", "merge_batches")
    graph.add_edge("merge_batches", "brief")
    graph.add_edge("brief",         "save_prefs")
    graph.add_edge("save_prefs",    END)

    return graph.compile(checkpointer=MemorySaver())
