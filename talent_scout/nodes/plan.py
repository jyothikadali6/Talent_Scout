"""Search planning plus the optional second pause: plan approval."""

import json
import os
import re

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from .. import prompts
from ..llm import structured_llm
from ..schemas import SearchPlan

# ── location → Adzuna country code ──────────────────────────────────────────
_COUNTRY_HINTS = {
    "india":"in","bangalore":"in","bengaluru":"in","mumbai":"in","delhi":"in",
    "hyderabad":"in","pune":"in","chennai":"in","kolkata":"in","noida":"in",
    "gurugram":"in","gurgaon":"in","ahmedabad":"in","jaipur":"in","kochi":"in",
    "usa":"us","united states":"us","texas":"us","austin":"us","new york":"us",
    "san francisco":"us","seattle":"us","chicago":"us","boston":"us",
    "los angeles":"us","denver":"us","atlanta":"us","houston":"us",
    "dallas":"us","miami":"us",
    "uk":"gb","united kingdom":"gb","london":"gb","england":"gb",
    "manchester":"gb","birmingham":"gb","edinburgh":"gb",
    "germany":"de","berlin":"de","munich":"de","hamburg":"de",
    "france":"fr","paris":"fr",
    "netherlands":"nl","amsterdam":"nl",
    "spain":"es","madrid":"es","barcelona":"es",
    "canada":"ca","toronto":"ca","vancouver":"ca",
    "australia":"au","sydney":"au","melbourne":"au",
    "singapore":"sg","dubai":"ae","uae":"ae",
}

# ── country code → default currency ─────────────────────────────────────────
_COUNTRY_CURRENCY = {
    "in":"INR","us":"USD","gb":"GBP","de":"EUR","fr":"EUR",
    "nl":"EUR","es":"EUR","ca":"CAD","au":"AUD","sg":"SGD","ae":"AED",
}

# ── seniority → title prefixes ───────────────────────────────────────────────
_SENIORITY_PREFIXES = {
    "junior": ["Junior", "Entry Level", "Associate"],
    "mid":    [""],
    "senior": ["Senior", "Sr."],
    "lead":   ["Lead", "Staff", "Principal"],
}


def _country_for(location: str) -> str:
    lowered = location.lower()
    for hint, code in _COUNTRY_HINTS.items():
        if hint in lowered:
            return code
    return os.getenv("DEFAULT_COUNTRY", "us")


def _currency_for(location: str, requested: str | None) -> str:
    """Return requested currency if set, otherwise infer from location."""
    if requested and requested.strip():
        return requested.strip().upper()
    return _COUNTRY_CURRENCY.get(_country_for(location), "USD")


def _title_variants(role: str, seniority: str | None) -> list[str]:
    """Build title variants incorporating seniority level."""
    base  = role.strip()
    # Strip any seniority words the user already typed
    clean = base
    for word in ("junior","senior","lead","sr","staff","principal","associate","entry"):
        clean = re.sub(rf"(?i)\b{word}\b\.?\s*", "", clean).strip()

    seniority_key = (seniority or "").lower().strip()
    prefixes      = _SENIORITY_PREFIXES.get(seniority_key, [""])

    seen, variants = set(), []
    for prefix in prefixes:
        title = f"{prefix} {clean}".strip() if prefix else clean
        if title.lower() not in seen:
            seen.add(title.lower())
            variants.append(title)

    if base.lower() not in seen:
        variants.append(base)

    return variants[:5]


def _fallback_plan(request: dict) -> dict:
    role      = request.get("role") or "Analyst"
    seniority = request.get("seniority")
    location  = request.get("location") or "remote"
    return {
        "role_focus":      role,
        "title_variants":  _title_variants(role, seniority),
        "locations":       [location],
        "country":         _country_for(location),
        "days_back":       30,
        "target_postings": 50,
        "seniority":       seniority or "any",
        "notes":           "deterministic fallback plan",
    }


def plan_node(state: dict) -> dict:
    """Draft (or redraft after feedback) the search plan."""
    request = dict(state["request"])

    # Re-resolve currency after location may have been updated by clarification
    if not request.get("currency"):
        request["currency"] = _currency_for(request.get("location", ""), None)

    # Use deterministic fallback always — fast, correct, no API call.
    # LLM plan generation removed to keep total run time under 15s.
    plan = _fallback_plan(request)

    return {
        "plan":          plan,
        "request":       request,
        "plan_approved": False,
        "messages":      [HumanMessage(content=f"Search plan: {json.dumps(plan)}")],
    }


def approve_plan_node(state: dict) -> dict:
    """Optional second pause: user approves or amends the plan before fetching."""
    decision = interrupt({
        "kind":    "approve",
        "message": "Here is the search plan. Approve it, or tell me what to change.",
        "plan":    state["plan"],
    })
    update = {"plan_approved": bool(decision.get("approved"))}
    if decision.get("feedback"):
        update["plan_feedback"] = decision["feedback"]
    return update
