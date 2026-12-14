"""Brief generation: LLM narrative over deterministic statistics, with fallback."""

import json

from langchain_core.messages import AIMessage

from .. import analysis, prompts, render
from ..llm import structured_llm
from ..schemas import Brief
from .fetch import _relevant


def _fallback_brief(state: dict) -> dict:
    stats = state["analysis"]
    salary = stats["salary"]
    skills = stats["top_skills"]
    postings = state.get("postings", [])
    request = state["request"]
    total = stats["postings_total"]

    titles = {}
    for p in postings:
        titles[p.get("title", "")] = titles.get(p.get("title", ""), 0) + 1
    job_title = max(titles, key=titles.get) if titles else request["role"]

    band = "not enough disclosed pay to band"
    if salary["median"] is not None:
        band = (
            f"{salary['currency']} {salary['p25']:,.0f} - {salary['p75']:,.0f} per year "
            f"(median {salary['median']:,.0f})"
        )

    outlook, reason = analysis.hiring_outlook_from_stats(stats)

    insights = [
        {
            "text": (
                f"{total} relevant postings for this role in the analysed window; "
                f"{stats['fresh_7d']} posted in the last 7 days."
            ),
            "confidence": _confidence(total),
            "postings_behind": total,
        },
        {
            "text": (
                f"Top hiring employers: "
                + ", ".join(
                    f"{e['employer']} ({e['count']})" for e in stats["top_employers"][:3]
                )
                + "."
            ),
            "confidence": _confidence(total),
            "postings_behind": total,
        },
        {
            "text": (
                f"Pay is disclosed in {salary['disclosed']}/{total} postings "
                f"({salary['share_disclosed']:.0%}); annualised middle 50% spans "
                f"{salary['currency']} {salary['p25']:,.0f} to {salary['p75']:,.0f}."
            )
            if salary["median"] is not None
            else f"Pay is disclosed in only {salary['disclosed']}/{total} postings; salary evidence is thin.",
            "confidence": _confidence(salary["disclosed"]),
            "postings_behind": salary["disclosed"] or total,
        },
    ]
    for s in skills[:3]:
        insights.append(
            {
                "text": f"{s['skill']} appears in {s['count']} postings ({s['share']:.0%}).",
                "confidence": _confidence(s["count"]),
                "postings_behind": s["count"],
            }
        )

    clarification = state.get("clarification") or []
    assumptions = [
        "Salaries normalised to annual figures using 2080 hours/year and 12 months/year.",
        f"Currencies converted with static rates into {salary['currency']}.",
        f"{state.get('dedupe_removed', 0)} duplicate or off-target postings removed.",
        f"{len(state.get('postings', [])) - len(postings)} fetched postings excluded as off-topic for the final role focus.",
    ]
    if state.get("fetch_rounds", 1) >= 3:
        assumptions.append("Search was broadened twice; coverage may still be partial.")

    return {
        "role": request["role"],
        "location": request["location"],
        "summary": (
            f"The market for {request['role']} in {request['location']} shows {total} relevant "
            f"postings in the window, with pay disclosed in {salary['share_disclosed']:.0%} of them. "
            + (
                f"Median annualised pay sits at {salary['currency']} {salary['median']:,.0f}, "
                f"with the middle 50% between {salary['p25']:,.0f} and {salary['p75']:,.0f}."
                if salary["median"] is not None
                else "Disclosed pay is too sparse to quote a reliable median."
            )
        ),
        "insights": insights,
        "recommendations": {
            "job_title": job_title,
            "salary_band": band,
            "top_skills": [s["skill"] for s in skills[:4]],
            "rationale": "Derived directly from posting frequencies and pay percentiles.",
        },
        "hiring_outlook": outlook,
        "outlook_reason": reason,
        "run_notes": {
            "questions_asked": [c["question"] for c in clarification],
            "answers_given": [c["answer"] for c in clarification],
            "postings_analysed": total,
            "assumptions": assumptions,
        },
    }


def _confidence(count: int) -> str:
    if count >= 15:
        return "High"
    if count >= 5:
        return "Medium"
    return "Low"


def brief_node(state: dict) -> dict:
    """Produce the structured brief; retry malformed output, then fall back."""
    stats   = state["analysis"]
    request = state["request"]
    postings = [p for p in state.get("postings", []) if _relevant(p, state.get("plan") or {})]
    total   = stats["postings_total"]

    # Ensure currency is always resolved — never let it default to USD silently
    currency = request.get("currency") or ""
    if not currency:
        from ..nodes.plan import _currency_for
        currency = _currency_for(request.get("location", ""), None)
        # Write it back so fallback brief and run notes use the same currency
        request = dict(request)
        request["currency"] = currency

    brief = None
    runner = structured_llm(Brief)
    if runner is not None:
        titles = "\n".join(
            f"- {p.get('title', '')} @ {p.get('company', '')}"
            for p in postings[:10]  # limit to 10 sample titles for speed
        )
        clarification = state.get("clarification") or []
        clar_text = "; ".join(f"Q: {c['question']} A: {c['answer']}" for c in clarification) or "none"
        try:
            result: Brief = runner.invoke(
                [
                    ("system", prompts.BRIEF_SYSTEM),
                    (
                        "human",
                        prompts.BRIEF_USER.format(
                            role=request["role"],
                            location=request["location"],
                            currency=currency,
                            total=total,
                            stats=json.dumps(stats, indent=2),
                            titles=titles or "none",
                            clarifications=clar_text,
                        ),
                    ),
                ]
            )
            data = result.model_dump()
            # Clamp LLM-claimed evidence counts to reality before trusting them.
            for insight in data["insights"]:
                insight["postings_behind"] = min(insight["postings_behind"], total)
            if total > 0:
                data["run_notes"]["postings_analysed"] = total
            brief = data
        except Exception:
            brief = None

    if brief is None:
        brief = _fallback_brief(state)

    brief.setdefault("role", request["role"])
    brief.setdefault("location", request["location"])
    markdown = render.brief_to_markdown(brief)
    return {
        "brief": brief,
        "brief_md": markdown,
        "messages": [AIMessage(content=brief["summary"])],
    }
