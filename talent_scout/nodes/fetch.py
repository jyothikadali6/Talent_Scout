"""Fetching via tool calling, dedupe, relevance filtering and the broaden retry."""

import json
import re

from langchain_core.messages import AIMessage, ToolMessage

from .. import prompts
from ..llm import get_llm
from ..tools import search_jobs

MIN_POSTINGS = 12  # below this the search broadens; threshold documented in README
MAX_ROUNDS = 3  # initial fetch + at most 2 broaden retries
AGENT_STEPS = 8  # max model/tool iterations per fetch node run


_GENERIC_TOKENS = {"engineer", "analyst", "developer", "manager", "specialist", "scientist", "consultant", "designer", "technician", "engineers"}


def _relevant(posting: dict, plan: dict) -> bool:
    """Lexical relevance filter so off-target hits don't skew the brief.

    Generic head nouns ("engineer") alone never qualify once the plan carries a
    specific specialism: at least one meaningful token (e.g. "software") must
    appear in the posting title. When the plan itself is generic, title overlap
    on the generic tokens is accepted.
    """
    title_words = set(re.findall(r"[a-z]+", (posting.get("title") or "").lower()))
    variant_words = {
        w.lower()
        for v in plan.get("title_variants", [])
        for w in re.findall(r"[a-z]+", v.lower())
    }
    meaningful = variant_words - _GENERIC_TOKENS - {"and", "the", "of"}
    if not variant_words:
        return True
    if meaningful:
        return bool(title_words & meaningful)
    return bool(title_words & variant_words)


def _dedupe_key(posting: dict) -> tuple:
    title = re.sub(r"[^a-z0-9 ]", "", (posting.get("title") or "").lower()).strip()
    company = re.sub(r"[^a-z0-9 ]", "", (posting.get("company") or "").lower()).strip()
    location = re.sub(r"[^a-z0-9 ]", "", (posting.get("location") or "").lower()).strip()
    # Posting ids differ across Adzuna facets, so title+company+location is the
    # stable identity for duplicate detection.
    return (title, company, location)


def _accumulate(existing: list[dict], incoming: list[dict], plan: dict) -> tuple[list[dict], int, int]:
    seen = {_dedupe_key(p) for p in existing}
    kept, dropped, irrelevant = [], 0, 0
    for posting in incoming:
        key = _dedupe_key(posting)
        if key in seen or not posting.get("title"):
            dropped += 1
            continue
        seen.add(key)
        if not _relevant(posting, plan):
            irrelevant += 1
            continue
        kept.append(posting)
    merged = existing + kept
    return merged, dropped + irrelevant, len(merged)


def _run_tool_calls(calls: list[dict], plan: dict) -> list[tuple[dict, str]]:
    executed = []
    for call in calls:
        args = call.get("args", {})
        result = search_jobs.invoke(args)
        executed.append((call, result))
    return executed


def fetch_node(state: dict) -> dict:
    """Model-driven tool loop against the jobs API, then dedupe and filter."""
    plan = state["plan"]
    rounds = state.get("fetch_rounds", 0) + 1

    llm = get_llm()
    new_messages: list = []
    incoming: list[dict] = []
    raw_fetched = state.get("raw_fetched", 0)

    if llm is None:
        # Offline/deterministic path: emulate the tool plan directly.
        for title in plan["title_variants"]:
            for location in plan["locations"][:2]:
                result = search_jobs.invoke(
                    {
                        "what": title,
                        "where": location,
                        "country": plan["country"],
                        "days_back": plan["days_back"],
                        "max_results": min(plan["target_postings"], 50),
                    }
                )
                payload = json.loads(result)
                postings = payload.get("postings", [])
                incoming.extend(postings)
                raw_fetched += len(postings)
                new_messages.append(
                    AIMessage(content=f"search_jobs(what={title!r}, where={location!r}) -> {len(postings)} postings")
                )
    else:
        bound = llm.bind_tools([search_jobs])
        # Gemini requires the first message to be a HumanMessage, not a
        # SystemMessage. Merge the system prompt into a single human turn.
        from langchain_core.messages import HumanMessage
        system_text = (
            prompts.FETCH_SYSTEM.format(target=plan["target_postings"])
            + "\n\nSearch plan:\n"
            + json.dumps(plan)
        )
        convo = [HumanMessage(content=system_text)]
        for _ in range(AGENT_STEPS):
            response = bound.invoke(convo)
            convo.append(response)
            calls = getattr(response, "tool_calls", None) or []
            if not calls:
                new_messages.append(response)
                break
            for call, result in _run_tool_calls(calls, plan):
                convo.append(
                    ToolMessage(content=result[:4000], tool_call_id=call.get("id", ""))
                )
                payload = json.loads(result)
                if "error" in payload:
                    new_messages.append(AIMessage(content=f"tool error: {payload['error']}"))
                    continue
                postings = payload.get("postings", [])
                incoming.extend(postings)
                raw_fetched += len(postings)
        new_messages.extend(m for m in convo[1:] if isinstance(m, (AIMessage, ToolMessage)))

    postings, removed, total = _accumulate(
        state.get("postings", []), incoming, plan
    )
    return {
        "postings": postings,
        "raw_fetched": raw_fetched,
        "dedupe_removed": state.get("dedupe_removed", 0) + removed,
        "fetch_rounds": rounds,
        "messages": new_messages[1:],
    }


def broaden_node(state: dict) -> dict:
    """Widen the plan deterministically: broader location first, then window."""
    plan = dict(state["plan"])
    rounds = state.get("fetch_rounds", 1)
    country = plan.get("country", "us")
    if rounds == 1:
        broad = {"in": "India", "us": "Texas", "gb": "UK", "de": "Germany"}.get(country, "")
        plan["locations"] = [broad] if broad else plan["locations"]
        plan["title_variants"] = plan["title_variants"] + [plan["role_focus"]]
    else:
        plan["days_back"] = min(90, max(60, plan["days_back"] * 2))
        plan["target_postings"] = min(200, plan["target_postings"] * 2)
    plan["notes"] = f"broadened (round {rounds}): {plan['notes']}"
    return {"plan": plan}
