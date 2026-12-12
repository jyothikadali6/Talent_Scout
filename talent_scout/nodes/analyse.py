"""Batched analysis: skill extraction per batch, then deterministic aggregation."""

from langchain_core.messages import AIMessage

from .. import analysis, prompts
from ..llm import structured_llm
from ..schemas import BatchSkills
from .fetch import _relevant


def _extract_batch_llm(batch: list[dict]) -> dict[str, list[str]] | None:
    runner = structured_llm(BatchSkills)
    if runner is None:
        return None
    lines = [
        {"posting_id": p.get("id", str(i)), "title": p.get("title", ""), "description": p.get("description", "")[:600]}
        for i, p in enumerate(batch)
    ]
    try:
        result: BatchSkills = runner.invoke(
            [
                ("system", prompts.SKILLS_SYSTEM),
                ("human", "Postings JSON:\n" + str(lines)),
            ]
        )
        return {p.posting_id: p.skills for p in result.postings}
    except Exception:
        return None


def analyse_node(state: dict) -> dict:
    """Analyse postings across demand, compensation and skills."""
    plan = state.get("plan") or {}
    postings = [p for p in state.get("postings", []) if _relevant(p, plan)]
    batches = analysis.batch_postings(postings, max_batch=50)

    merged: dict[str, list[str]] = {}
    batch_notes = []
    for batch in batches:
        extraction = _extract_batch_llm(batch)
        if extraction is None:
            extraction = {
                p.get("id", str(i)): analysis.offline_skills(p) for i, p in enumerate(batch)
            }
            batch_notes.append("lexicon fallback")
        else:
            batch_notes.append("llm")
        for pid, skills in extraction.items():
            merged.setdefault(pid, []).extend(skills)

    skills_by_posting = analysis.merge_skills([merged])
    stats = analysis.analyse_postings(
        postings, skills_by_posting, currency=state["request"].get("currency")
    )
    stats["batches"] = len(batches)
    stats["batch_modes"] = batch_notes

    return {
        "analysis": stats,
        "messages": [
            AIMessage(
                content=(
                    f"Analysed {len(postings)} postings in {len(batches)} batch(es); "
                    f"{stats['salary']['disclosed']} disclose pay."
                )
            )
        ],
    }
