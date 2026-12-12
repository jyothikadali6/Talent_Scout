"""Fetching via tool calling, dedupe, relevance filtering and the broaden retry."""

import json
import re

from langchain_core.messages import AIMessage, ToolMessage

from .. import prompts
from ..llm import get_llm
from ..tools import search_jobs

MIN_POSTINGS = 12   # below this the search broadens
MAX_ROUNDS   = 3    # initial fetch + at most 2 broaden retries
AGENT_STEPS  = 4    # max model/tool iterations — keep low to avoid slow runs
MAX_TOOL_CALLS_PER_STEP = 2  # cap parallel tool calls per LLM turn

_GENERIC_TOKENS = {
    "engineer", "analyst", "developer", "manager", "specialist",
    "scientist", "consultant", "designer", "technician", "engineers",
    "senior", "junior", "lead", "staff", "principal", "associate",
}

_SENIORITY_TOKENS = {"senior", "junior", "lead", "staff", "principal", "associate", "sr", "entry"}


def _relevant(posting: dict, plan: dict) -> bool:
    """Relevance filter: at least one meaningful role token must match the posting title."""
    title_words = set(re.findall(r"[a-z]+", (posting.get("title") or "").lower()))
    variant_words = {
        w.lower()
        for v in plan.get("title_variants", [])
        for w in re.findall(r"[a-z]+", v.lower())
    }
    meaningful = variant_words - _GENERIC_TOKENS - {"and", "the", "of", "level"}
    if not variant_words:
        return True
    if meaningful:
        return bool(title_words & meaningful)
    return bool(title_words & variant_words)


def _seniority_match(posting: dict, plan: dict) -> bool:
    """Optional seniority filter — only applied when plan specifies a level."""
    seniority = (plan.get("seniority") or "any").lower().strip()
    if seniority in ("any", "", "any level"):
        return True  # no filter

    title = (posting.get("title") or "").lower()
    desc  = (posting.get("description") or "").lower()

    seniority_map = {
        "junior": {"junior", "entry", "associate", "graduate", "fresher"},
        "mid":    set(),   # mid-level has no specific keywords — accept all
        "senior": {"senior", "sr.", "sr ", "lead", "principal", "staff", "experienced"},
        "lead":   {"lead", "principal", "staff", "head", "director", "manager"},
    }

    keywords = seniority_map.get(seniority, set())
    if not keywords:
        return True  # mid-level: accept everything

    text = title + " " + desc
    return any(kw in text for kw in keywords)


def _dedupe_key(posting: dict) -> tuple:
    title    = re.sub(r"[^a-z0-9 ]", "", (posting.get("title")    or "").lower()).strip()
    company  = re.sub(r"[^a-z0-9 ]", "", (posting.get("company")  or "").lower()).strip()
    location = re.sub(r"[^a-z0-9 ]", "", (posting.get("location") or "").lower()).strip()
    return (title, company, location)


def _accumulate(
    existing: list[dict], incoming: list[dict], plan: dict
) -> tuple[list[dict], int]:
    seen = {_dedupe_key(p) for p in existing}
    kept, dropped = [], 0
    for posting in incoming:
        key = _dedupe_key(posting)
        if key in seen or not posting.get("title"):
            dropped += 1
            continue
        seen.add(key)
        if not _relevant(posting, plan):
            dropped += 1
            continue
        kept.append(posting)
    return existing + kept, dropped


def _run_tool_calls(calls: list[dict]) -> list[tuple[dict, str]]:
    return [(call, search_jobs.invoke(call.get("args", {}))) for call in calls]


def fetch_node(state: dict) -> dict:
    """Model-driven tool loop against the jobs API, then dedupe and filter."""
    plan       = state["plan"]
    rounds     = state.get("fetch_rounds", 0) + 1
    target     = plan.get("target_postings", 50)
    existing   = state.get("postings") or []
    raw_fetched = state.get("raw_fetched", 0)

    llm = get_llm()
    new_messages: list = []
    incoming: list[dict] = []

    if llm is None:
        use_direct = True
    else:
        use_direct = True  # Always use direct fetch — faster, predictable, no extra LLM call

    if use_direct:
        # ── Direct fetch path (fast, no LLM overhead) ─────────────────────
        for title in plan["title_variants"][:3]:
            if len(existing) + len(incoming) >= target:
                break
            for location in plan["locations"][:1]:
                if len(existing) + len(incoming) >= target:
                    break
                result  = search_jobs.invoke({
                    "what":        title,
                    "where":       location,
                    "country":     plan["country"],
                    "days_back":   plan["days_back"],
                    "max_results": min(target, 50),
                })
                payload  = json.loads(result)
                batch    = payload.get("postings", [])
                incoming.extend(batch)
                raw_fetched += len(batch)
                new_messages.append(AIMessage(
                    content=f"search_jobs({title!r}, {location!r}) -> {len(batch)} postings"
                ))
    else:
        # ── LLM-driven tool calling path ──────────────────────────────────
        from langchain_core.messages import HumanMessage
        bound = llm.bind_tools([search_jobs])
        # Give the model just the first 2 title variants and 1 location to
        # keep the number of tool calls small and responses fast.
        fast_plan = dict(plan)
        fast_plan["title_variants"] = plan["title_variants"][:2]
        fast_plan["locations"]      = plan["locations"][:1]
        system_text = (
            prompts.FETCH_SYSTEM.format(target=min(target, 50))
            + "\n\nSearch plan:\n" + json.dumps(fast_plan)
            + f"\n\nSTOP calling tools as soon as you have fetched {min(target,50)} postings total."
        )
        convo = [HumanMessage(content=system_text)]
        total_fetched = 0
        for _ in range(AGENT_STEPS):
            response = bound.invoke(convo)
            convo.append(response)
            calls = getattr(response, "tool_calls", None) or []
            if not calls:
                new_messages.append(response)
                break
            # Cap how many tool calls we execute per step
            for call, result in _run_tool_calls(calls[:MAX_TOOL_CALLS_PER_STEP]):
                convo.append(ToolMessage(
                    content=result[:4000],
                    tool_call_id=call.get("id", "")
                ))
                payload = json.loads(result)
                if "error" in payload:
                    new_messages.append(AIMessage(content=f"tool error: {payload['error']}"))
                    continue
                batch = payload.get("postings", [])
                incoming.extend(batch)
                raw_fetched += len(batch)
                total_fetched += len(batch)
            # Stop once we have enough — don't wait for the model to decide
            if total_fetched >= min(target, 50):
                break
        new_messages.extend(
            m for m in convo[1:] if isinstance(m, (AIMessage, ToolMessage))
        )

    postings, removed = _accumulate(existing, incoming, plan)

    return {
        "postings":      postings,
        "raw_fetched":   raw_fetched,
        "dedupe_removed": state.get("dedupe_removed", 0) + removed,
        "fetch_rounds":  rounds,
        "messages":      new_messages,
    }


def broaden_node(state: dict) -> dict:
    """Widen the plan: broader location first, then longer lookback window."""
    plan    = dict(state["plan"])
    rounds  = state.get("fetch_rounds", 1)
    country = plan.get("country", "us")

    if rounds == 1:
        broad_map = {"in": "India", "us": "United States", "gb": "UK", "de": "Germany"}
        broad = broad_map.get(country, "")
        if broad:
            plan["locations"] = [broad] + plan["locations"]
        plan["title_variants"] = list(dict.fromkeys(
            plan["title_variants"] + [plan["role_focus"]]
        ))
    else:
        plan["days_back"]       = min(90, plan["days_back"] * 2)
        plan["target_postings"] = min(200, plan["target_postings"] * 2)

    plan["notes"] = f"broadened (round {rounds}): {plan.get('notes','')}"
    return {"plan": plan}
