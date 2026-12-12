"""Generate the two sample runs in samples/ without network or API keys.

Scenario A (clear request) goes straight through with no pause.
Scenario B (ambiguous request) pauses to clarify, resumes with scripted
answers, then pauses again for plan approval (enabled to showcase the second
pause), triggers the broaden-and-refetch retry loop, and finishes.

Run with:  python scripts/make_samples.py
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OFFLINE", "1" if not os.getenv("ADZUNA_APP_KEY") else "")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langgraph.types import Command  # noqa: E402

from talent_scout.graph import build_graph  # noqa: E402
from talent_scout.run import write_outputs  # noqa: E402

SAMPLES = ROOT / "samples"


def run_scenario(name: str, request: dict, scripted: list[dict], outdir: Path) -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": name}}
    state = graph.invoke(request, config)

    queue = list(scripted)
    questions_text = []

    while "__interrupt__" in state:
        payload = state["__interrupt__"][0].value
        nxt = queue.pop(0)
        if payload.get("kind") == "clarify":
            for question in payload.get("questions", []):
                questions_text.append(f"AGENT> {question}")
            for question, answer in zip(payload.get("questions", []), nxt["answers"]):
                questions_text.append(f"USER> {answer}")
            state = graph.invoke(Command(resume=nxt["answers"]), config)
        else:
            questions_text.append("AGENT> Approve this search plan?")
            questions_text.append(
                "PLAN> " + json.dumps(payload.get("plan", {}), indent=2)
            )
            questions_text.append(f"USER> {'approved' if nxt['approved'] else 'revised'}")
            state = graph.invoke(
                Command(resume={"approved": nxt["approved"], "feedback": nxt.get("feedback", "")}),
                config,
            )

    write_outputs(state, outdir)
    if questions_text:
        (outdir / "questions.txt").write_text("\n".join(questions_text), encoding="utf-8")
    print(f"[{name}] postings={len(state.get('postings', []))} rounds={state.get('fetch_rounds')}")


def main() -> None:
    run_scenario(
        "clear-request",
        {"request": {"role": "Data Analyst", "location": "Bangalore", "currency": "INR"}},
        scripted=[],
        outdir=SAMPLES / "clear-request",
    )
    run_scenario(
        "ambiguous-request",
        {
            "request": {"role": "Engineer", "location": "Texas"},
            "approve_plan": True,
        },
        scripted=[
            {"answers": ["Software Engineer", "Austin, TX"]},
            {"approved": True},
        ],
        outdir=SAMPLES / "ambiguous-request",
    )


if __name__ == "__main__":
    main()
