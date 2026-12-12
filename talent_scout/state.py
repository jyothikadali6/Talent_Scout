"""Typed graph state.

Every field the graph carries across nodes lives here, so the whole run is
inspectable at any pause (checkpointer serialises exactly this dict).

Field-by-field:
    messages         -- LangChain message history (reducer: append). Keeps tool
                        calls and LLM turns traceable for the run notes.
    request          -- the hiring request: role, location, seniority, work_mode,
                        currency, free-text details. Mutable: clarifying answers
                        are merged into it, never replacing it wholesale.
    clarify_needed   -- routing flag set by the intake gate (clarify vs plan).
    clarify_questions -- list of {question, field} dicts shown at the pause.
    clarification    -- list of {question, answer, field} records so the brief's
                        run notes can quote exactly what was asked and answered.
    plan             -- search plan dict (title variants, locations, country,
                        days_back, target postings). Regenerated when the search
                        broadens.
    approve_plan     -- enables the optional second pause where the user approves
                        the plan before fetching.
    plan_approved    -- set True when the user approves the plan at the pause.
    plan_feedback    -- free-text edits the user supplied at the approval pause.
    postings         -- deduplicated relevant postings accumulated across fetch
                        rounds. Each posting is a plain dict (Adzuna-normalised).
    raw_fetched      -- total postings seen before relevance filtering/dedupe.
    dedupe_removed   -- how many duplicates the fetch node dropped.
    fetch_rounds     -- number of fetch attempts (broadening retries used).
    batch_results    -- per-batch skill extraction results accumulated via Send.
    analysis         -- deterministic market statistics computed by analyse node:
                        demand, salary percentiles, skills counts.
    brief            -- final structured brief (Pydantic-validated dict).
    brief_md         -- the same brief rendered as Markdown.
    user_id          -- stable user identifier used to key the LangGraph Store.
"""

from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


def _merge_batch_results(existing: list[dict], new: list[dict]) -> list[dict]:
    """Reducer: accumulate per-batch skill results sent via Send."""
    return (existing or []) + (new or [])


class GraphState(TypedDict, total=False):
    messages: Annotated[list[Any], add_messages]

    request: dict
    clarify_needed: bool
    clarify_questions: list[dict]
    clarification: list[dict]

    plan: dict
    approve_plan: bool
    plan_approved: bool
    plan_feedback: str

    postings: list[dict]
    raw_fetched: int
    dedupe_removed: int
    fetch_rounds: int

    # Parallel batch results accumulated by the Send fan-out
    batch_results: Annotated[list[dict], _merge_batch_results]

    analysis: dict

    brief: dict
    brief_md: str

    # LangGraph Store key — set at intake, used for preference persistence
    user_id: str
