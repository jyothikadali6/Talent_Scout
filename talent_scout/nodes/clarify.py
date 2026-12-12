"""Intake and the Step 2 human-in-the-loop pause.

The intake node only classifies the request and records it; routing decides
whether the clarify node runs. The clarify node itself does exactly one thing:
interrupt() with the questions, then merge the resumed answers into the
request. Because a checkpointer backs the graph, the thread resumes here with
all prior state intact.
"""

import json
import re

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from .. import prompts
from ..llm import structured_llm
from ..schemas import ClarifyDecision

# Only a bare single word role triggers clarification.
# "Software Engineer", "Data Analyst", "Backend Developer" are all specific enough.
_AMBIGUOUS_ROLES = {
    "engineer", "developer", "manager", "analyst",
    "consultant", "designer", "technician", "scientist",
}

# Only country-level or US-state-level locations are broad enough to clarify.
# Known cities (Hyderabad, Bangalore, Austin etc.) are NOT in this list.
_BROAD_LOCATIONS = {
    "texas", "california", "florida", "new york", "washington",
    "india", "uk", "united kingdom", "united states", "usa",
    "germany", "australia", "canada", "france", "europe",
}

# Well-known cities — never ask "which city?" for these
_KNOWN_CITIES = {
    "hyderabad", "bangalore", "bengaluru", "mumbai", "delhi", "pune",
    "chennai", "kolkata", "noida", "gurugram", "gurgaon", "ahmedabad",
    "austin", "new york", "san francisco", "seattle", "boston", "chicago",
    "london", "berlin", "toronto", "sydney", "singapore", "dubai",
    "houston", "dallas", "atlanta", "denver", "miami", "los angeles",
}


def _is_broad_location(location: str) -> bool:
    """Return True only if the location is a whole country/state, not a city."""
    loc = location.lower().strip()
    # If it matches a known city, it's specific — don't ask
    for city in _KNOWN_CITIES:
        if city in loc:
            return False
    # If it matches a broad region, ask
    for broad in _BROAD_LOCATIONS:
        if broad in loc:
            return True
    return False


def _is_ambiguous_role(role: str) -> bool:
    """Return True only for a single generic word with no specialism."""
    tokens = [t for t in re.findall(r"[a-z]+", role.lower()) if len(t) > 2]
    # If more than one meaningful word, it's already specific
    if len(tokens) > 1:
        return False
    return bool(tokens) and tokens[0] in _AMBIGUOUS_ROLES


def _heuristic_decision(request: dict) -> ClarifyDecision:
    role     = (request.get("role") or "").strip()
    location = (request.get("location") or "").strip()
    questions: list[dict] = []

    if _is_ambiguous_role(role):
        questions.append({
            "question": (
                f"Which specialism of '{role}' should I scout — "
                "for example Software, Civil, Mechanical, or Data?"
            ),
            "field": "role",
        })

    if _is_broad_location(location):
        questions.append({
            "question": (
                f"'{location}' covers a large area — should I focus on a specific "
                "city or metro, or scout the whole region?"
            ),
            "field": "location",
        })

    questions = questions[:3]
    return ClarifyDecision(
        needs_clarification=bool(questions),
        reason="heuristic ambiguity check",
        questions=questions,
    )


def intake_node(state: dict) -> dict:
    """Classify the request and decide whether to pause for clarification."""
    request = state.get("request") or {}
    request = {
        "role":      request.get("role") or "Unknown role",
        "location":  request.get("location") or "Unspecified location",
        "seniority": request.get("seniority"),
        "work_mode": request.get("work_mode"),
        "currency":  request.get("currency"),
        "details":   request.get("details"),
    }

    runner   = structured_llm(ClarifyDecision)
    used_llm = runner is not None
    decision = None

    if runner is not None:
        try:
            decision = runner.invoke([
                ("system", prompts.CLARIFY_SYSTEM),
                ("human",  prompts.CLARIFY_USER.format(
                    role=request["role"],
                    location=request["location"],
                    seniority=request["seniority"] or "any",
                    work_mode=request["work_mode"] or "unspecified",
                    currency=request["currency"] or "USD",
                    details=request["details"] or "",
                )),
            ])
            # If the LLM says clarification is needed but heuristic says no,
            # trust the heuristic — prevents over-asking on clear requests.
            if decision.needs_clarification and not _heuristic_decision(request).needs_clarification:
                decision = ClarifyDecision(
                    needs_clarification=False,
                    reason="overridden by heuristic: request is specific enough",
                    questions=[],
                )
        except Exception:
            decision = None

    if decision is None:
        decision = _heuristic_decision(request)

    normalised = _normalise_decision(decision, used_llm)

    return {
        "request":          request,
        "clarify_needed":   normalised["needs_clarification"],
        "clarify_questions": normalised["questions"],
        "messages":         [HumanMessage(content=json.dumps(request))],
    }


def _normalise_decision(decision: ClarifyDecision, used_llm: bool) -> dict:
    questions = [
        q if isinstance(q, dict) else q.model_dump() for q in decision.questions
    ]
    return {
        "needs_clarification": bool(decision.needs_clarification and questions),
        "questions":           questions[:3],
        "reason":              decision.reason,
    }


def clarify_node(state: dict) -> dict:
    """Pause for the user, then resume with answers merged into state."""
    request   = dict(state["request"])
    questions = state.get("clarify_questions") or []

    payload = {
        "kind":      "clarify",
        "message":   "A couple of quick questions before I start scouting.",
        "questions": [q["question"] for q in questions],
        "fields":    [q["field"]    for q in questions],
        "request":   request,
    }
    answers = interrupt(payload)

    clarification = list(state.get("clarification") or [])
    for q, answer in zip(questions, answers or []):
        field  = q["field"]
        answer = (answer or "").strip()
        if not answer:
            continue

        if field == "role":
            # Append the specialism to the original role rather than replacing it.
            # "Software engineer" + answer "Backend" -> "Backend Software Engineer"
            original = request["role"]
            # Only update if the answer adds meaningful words not already in role
            answer_words = set(re.findall(r"[a-z]+", answer.lower()))
            orig_words   = set(re.findall(r"[a-z]+", original.lower()))
            new_words    = answer_words - orig_words
            if new_words:
                request["role"] = f"{answer} {original}".strip()
            # else keep original — answer was already contained

        elif field == "location":
            # Only narrow down, never widen.
            # If answer is more specific (longer / different), use it.
            if len(answer) >= 3:
                request["location"] = answer

        else:
            request[field] = answer

        clarification.append({
            "question": q["question"],
            "answer":   answer,
            "field":    field,
        })

    return {
        "request":       request,
        "clarification": clarification,
        "clarify_needed": False,
    }
