"""Intake and the Step 2 human-in-the-loop pause.

The intake node only classifies the request and records it; routing decides
whether the clarify node runs. The clarify node itself does exactly one thing:
interrupt() with the questions, then merge the resumed answers into the
request. Because a checkpointer backs the graph, the thread resumes here with
all prior state intact.
"""

import json

from langchain_core.messages import HumanMessage
from langgraph.types import interrupt

from .. import prompts
from ..llm import structured_llm
from ..schemas import ClarifyDecision

_AMBIGUOUS_ROLES = {
    "engineer",
    "developer",
    "manager",
    "analyst",
    "consultant",
    "designer",
    "technician",
    "scientist",
}

_BROAD_LOCATIONS = {
    "texas",
    "california",
    "florida",
    "india",
    "uk",
    "united kingdom",
    "united states",
    "germany",
    "australia",
}


def _heuristic_decision(request: dict) -> ClarifyDecision:
    role = (request.get("role") or "").strip().lower()
    location = (request.get("location") or "").strip().lower()
    questions: list[dict] = []
    tokens = role.split()
    if len(tokens) == 1 and tokens[0] in _AMBIGUOUS_ROLES:
        questions.append(
            {
                "question": (
                    f"Which kind of '{request.get('role')}' is this — for example "
                    "software, civil, mechanical, or another specialism?"
                ),
                "field": "role",
            }
        )
    if any(word in _BROAD_LOCATIONS for word in location.replace(",", " ").split()):
        questions.append(
            {
                "question": (
                    f"Which part of '{request.get('location')}' should I scout — "
                    "a specific city or metro, or the whole state/country?"
                ),
                "field": "location",
            }
        )
    questions = questions[:3]
    return ClarifyDecision(
        needs_clarification=bool(questions),
        reason="heuristic ambiguity check (offline fallback)",
        questions=questions,
    )


def intake_node(state: dict) -> dict:
    """Classify the request and decide whether to pause for clarification."""
    request = state.get("request") or {}
    request = {
        "role": request.get("role") or "Unknown role",
        "location": request.get("location") or "Unspecified location",
        "seniority": request.get("seniority"),
        "work_mode": request.get("work_mode"),
        "currency": request.get("currency"),
        "details": request.get("details"),
    }

    runner = structured_llm(ClarifyDecision)
    used_llm = runner is not None
    decision = None
    if runner is not None:
        try:
            decision = runner.invoke(
                [
                    ("system", prompts.CLARIFY_SYSTEM),
                    (
                        "human",
                        prompts.CLARIFY_USER.format(
                            role=request["role"],
                            location=request["location"],
                            seniority=request["seniority"] or "any",
                            work_mode=request["work_mode"] or "unspecified",
                            currency=request["currency"] or "USD",
                            details=request["details"] or "",
                        ),
                    ),
                ]
            )
        except Exception:  # malformed structured output -> degrade, do not crash
            decision = None
    if decision is None:
        decision = _heuristic_decision(request)

    normalised = _normalise_decision(decision, used_llm)

    return {
        "request": request,
        "clarify_needed": normalised["needs_clarification"],
        "clarify_questions": normalised["questions"],
        "messages": [HumanMessage(content=json.dumps(request))],
    }


def _normalise_decision(decision: ClarifyDecision, used_llm: bool) -> dict:
    questions = [
        q if isinstance(q, dict) else q.model_dump() for q in decision.questions
    ]
    return {
        "needs_clarification": bool(decision.needs_clarification and questions),
        "questions": questions[:3],
        "reason": decision.reason if used_llm else "heuristic ambiguity check (offline fallback)",
    }


def clarify_node(state: dict) -> dict:
    """Pause for the user, then resume with their answers merged into state."""
    request = dict(state["request"])
    questions = state.get("clarify_questions") or []

    payload = {
        "kind": "clarify",
        "message": "I need a bit more detail before scouting this market.",
        "questions": [q["question"] for q in questions],
        "fields": [q["field"] for q in questions],
        "request": request,
    }
    answers = interrupt(payload)  # resumes with Command(resume=[answer, ...])

    clarification = list(state.get("clarification") or [])
    for q, answer in zip(questions, answers or []):
        field = q["field"]
        if field == "role" and answer:
            # Keep the specialism without losing context words already given.
            request["role"] = answer if len(answer.split()) <= 6 else request["role"]
        elif field == "location" and answer:
            request["location"] = answer
        elif answer:
            request[field] = answer
        clarification.append({"question": q["question"], "answer": answer, "field": field})

    # A vague answer still flows forward; the fetch retry loop covers thin data.
    return {"request": request, "clarification": clarification, "clarify_needed": False}
