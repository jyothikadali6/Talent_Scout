"""Search planning plus the optional second pause: plan approval."""

import json

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from .. import prompts
from ..llm import structured_llm
from ..schemas import SearchPlan

_COUNTRY_HINTS = {
    # India
    "india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in",
    "delhi": "in", "hyderabad": "in", "pune": "in", "chennai": "in",
    "kolkata": "in", "noida": "in", "gurugram": "in", "gurgaon": "in",
    "ahmedabad": "in", "jaipur": "in", "kochi": "in",
    # USA
    "usa": "us", "united states": "us", "texas": "us", "austin": "us",
    "new york": "us", "san francisco": "us", "seattle": "us", "chicago": "us",
    "boston": "us", "los angeles": "us", "denver": "us", "atlanta": "us",
    "houston": "us", "dallas": "us", "miami": "us",
    # UK
    "uk": "gb", "united kingdom": "gb", "london": "gb", "england": "gb",
    "manchester": "gb", "birmingham": "gb", "edinburgh": "gb",
    # Europe
    "germany": "de", "berlin": "de", "munich": "de", "hamburg": "de",
    "france": "fr", "paris": "fr",
    "netherlands": "nl", "amsterdam": "nl",
    "spain": "es", "madrid": "es", "barcelona": "es",
    # Others
    "canada": "ca", "toronto": "ca", "vancouver": "ca",
    "australia": "au", "sydney": "au", "melbourne": "au",
    "singapore": "sg", "dubai": "ae", "uae": "ae",
}

# Maps Adzuna country code -> sensible default currency for auto-detect
_COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "de": "EUR", "fr": "EUR",
    "nl": "EUR", "es": "EUR", "ca": "CAD", "au": "AUD", "sg": "SGD",
    "ae": "AED",
}


def _country_for(location: str) -> str:
    lowered = location.lower()
    for hint, code in _COUNTRY_HINTS.items():
        if hint in lowered:
            return code
    import os
    return os.getenv("DEFAULT_COUNTRY", "us")


def _currency_for(location: str, requested: str | None) -> str:
    """Return the right currency: use requested if set, else infer from location."""
    if requested and requested.strip():
        return requested.strip().upper()
    country = _country_for(location)
    return _COUNTRY_CURRENCY.get(country, "USD")


def _fallback_plan(request: dict) -> dict:
    role = request["role"] or "Analyst"
    words = [w for w in role.split() if len(w) > 3 and w.lower() not in ("senior", "junior", "lead")]
    core = " ".join(words[-2:]) or role
    seen_titles = []
    for candidate in [role, f"{core.title()} Specialist"]:
        if candidate not in seen_titles:
            seen_titles.append(candidate)
    return {
        "role_focus": role,
        "title_variants": seen_titles,
        "locations": [request["location"] or "remote"],
        "country": _country_for(request["location"] or ""),
        "days_back": 30,
        "target_postings": 50,
        "notes": "deterministic fallback plan",
    }


def plan_node(state: dict) -> dict:
    """Draft (or redraft after feedback) the search plan."""
    request = dict(state["request"])

    # Auto-detect currency from location when user left it blank
    if not request.get("currency"):
        request["currency"] = _currency_for(request.get("location", ""), None)

    runner = structured_llm(SearchPlan)
    plan = None
    if runner is not None:
        try:
            result = runner.invoke(
                [
                    ("system", prompts.PLAN_SYSTEM),
                    (
                        "human",
                        prompts.PLAN_USER.format(
                            role=request["role"],
                            location=request["location"],
                            seniority=request.get("seniority") or "any",
                            work_mode=request.get("work_mode") or "unspecified",
                            notes=state.get("plan_feedback") or request.get("details") or "",
                        ),
                    ),
                ]
            )
            plan = {
                "role_focus": result.role_focus,
                "title_variants": result.title_variants,
                "locations": result.locations,
                "country": result.country.lower(),
                "days_back": result.days_back,
                "target_postings": result.target_postings,
                "notes": result.notes,
            }
        except Exception:
            plan = None
    if plan is None:
        plan = _fallback_plan(request)
    return {
        "plan": plan,
        "request": request,   # updated with inferred currency
        "plan_approved": False,
        "messages": [HumanMessage(content=f"Search plan: {json.dumps(plan)}")],
    }


def approve_plan_node(state: dict) -> dict:
    """Optional second pause: the user approves or amends the plan before fetching."""
    decision = interrupt(
        {
            "kind": "approve",
            "message": "Here is the search plan. Approve it, or tell me what to change.",
            "plan": state["plan"],
        }
    )
    approved = bool(decision.get("approved"))
    feedback = decision.get("feedback") or ""
    update = {"plan_approved": approved}
    if feedback:
        update["plan_feedback"] = feedback
    return update
