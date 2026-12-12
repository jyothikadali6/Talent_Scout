"""Markdown rendering of the structured brief."""


def brief_to_markdown(brief: dict) -> str:
    rec = brief["recommendations"]
    notes = brief["run_notes"]
    lines = [
        "# Talent market brief",
        "",
        f"**Role:** {brief.get('role', '')} · **Location:** {brief.get('location', '')}",
        "",
        "## Summary",
        brief["summary"],
        "",
        "## Insights",
    ]
    for insight in brief["insights"]:
        lines.append(
            f"- [{insight['confidence']}] {insight['text']} "
            f"_(behind {insight['postings_behind']} postings)_"
        )
    lines += [
        "",
        "## Recommendations",
        f"- **Suggested job title:** {rec['job_title']}",
        f"- **Salary band:** {rec['salary_band']}",
        f"- **Lead the JD with:** {', '.join(rec['top_skills']) or 'n/a'}",
    ]
    if rec.get("rationale"):
        lines.append(f"- _Rationale:_ {rec['rationale']}")
    lines += [
        "",
        "## Hiring outlook",
        f"**{brief['hiring_outlook']}** — {brief['outlook_reason']}",
        "",
        "## Run notes",
        f"- Postings analysed: {notes['postings_analysed']}",
    ]
    for question in notes.get("questions_asked", []):
        lines.append(f"- Asked: {question}")
    for answer in notes.get("answers_given", []):
        lines.append(f"- Answer: {answer}")
    for assumption in notes.get("assumptions", []):
        lines.append(f"- Assumption: {assumption}")
    lines.append("")
    return "\n".join(lines)
