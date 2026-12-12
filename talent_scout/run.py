"""CLI runner with human-in-the-loop resume handling.

Usage:
    python -m talent_scout.run --role "Data Analyst" --location "Bangalore" --thread run1
    python -m talent_scout.run --request "Engineer, Texas" --thread run2

When the graph interrupts (clarify or plan approval) the questions are printed
here and answers are read from stdin, then resumed with Command(resume=...).
Set OFFLINE=1 (or leave API keys blank) for the fixture-backed run.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from .graph import build_graph

load_dotenv()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--request", help='Full request as "Role, Location"')
    parser.add_argument("--role")
    parser.add_argument("--location")
    parser.add_argument("--seniority")
    parser.add_argument("--work-mode", dest="work_mode")
    parser.add_argument("--currency")
    parser.add_argument("--details")
    parser.add_argument("--approve-plan", action="store_true", help="Enable the plan-approval pause")
    parser.add_argument("--thread", default="run-1", help="Checkpointer thread id")
    parser.add_argument("--out", help="Directory to write brief.json / brief.md into")
    return parser.parse_args(argv)


def build_request(args) -> dict:
    if args.request and "," in args.request:
        role, location = [part.strip() for part in args.request.split(",", 1)]
    else:
        role = args.role or args.request or "Unknown role"
        location = args.location or "Unspecified location"
    return {
        "role": role,
        "location": location,
        "seniority": args.seniority,
        "work_mode": args.work_mode,
        "currency": args.currency,
        "details": args.details,
    }


def read_answers(questions: list[str]) -> list[str]:
    answers = []
    for question in questions:
        print(f"\nAGENT> {question}")
        answers.append(input("You> ").strip())
    return answers


def handle_interrupt(payload: dict):
    kind = payload.get("kind")
    if kind == "clarify":
        print(f"\nAGENT> {payload.get('message', '')}")
        return read_answers(payload.get("questions", []))
    if kind == "approve":
        print(f"\nAGENT> {payload.get('message', '')}")
        print(json.dumps(payload.get("plan", {}), indent=2))
        reply = input("Approve this plan? (y/n + feedback text) > ").strip()
        feedback = reply[1:].strip() if len(reply) > 1 else ""
        return {"approved": reply.lower().startswith("y"), "feedback": feedback}
    raise ValueError(f"unknown interrupt payload: {kind}")


def write_outputs(state: dict, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "brief.json").write_text(
        json.dumps(state.get("brief", {}), indent=2), encoding="utf-8"
    )
    (outdir / "brief.md").write_text(state.get("brief_md", ""), encoding="utf-8")
    notes = {
        "questions": state.get("clarify_questions", []),
        "clarification": state.get("clarification", []),
        "postings_used": len(state.get("postings", [])),
        "raw_fetched": state.get("raw_fetched", 0),
        "dedupe_removed": state.get("dedupe_removed", 0),
        "fetch_rounds": state.get("fetch_rounds", 0),
        "analysis": state.get("analysis", {}),
    }
    (outdir / "run_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    graph = build_graph()
    config = {"configurable": {"thread_id": args.thread}}

    state = graph.invoke(
        {"request": build_request(args), "approve_plan": args.approve_plan,
         "user_id": args.thread},   # thread id doubles as user id for Store
        config
    )

    while "__interrupt__" in state:
        payload = state["__interrupt__"][0].value
        resume = handle_interrupt(payload)
        state = graph.invoke(Command(resume=resume), config)

    print("\n" + state.get("brief_md", "(no brief produced)"))
    if args.out:
        write_outputs(state, Path(args.out))
        print(f"\n[written to {args.out}]")


if __name__ == "__main__":
    main()
