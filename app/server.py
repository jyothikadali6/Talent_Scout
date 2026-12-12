"""Flask web server for the Talent Market Scout agent.

Each /scout call creates a fresh graph + MemorySaver so state never bleeds
between sessions. Sessions are stored in _sessions keyed by uuid thread_id.

Endpoints:
  GET  /        -- landing page
  POST /scout   -- start a new run
  POST /resume  -- resume a paused run with clarification answers
  GET  /result  -- poll for current run state
"""

import json
import os
import threading
import uuid
from pathlib import Path

import markdown2
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()

from langgraph.types import Command
from talent_scout.graph import build_graph

# Resolve template folder relative to this file so it works from any cwd
_HERE = Path(__file__).parent
app = Flask(__name__, template_folder=str(_HERE / "templates"))

# session store: thread_id -> { "graph": compiled_graph, "state": state_dict }
_sessions: dict[str, dict] = {}
_lock = threading.Lock()


# ── graph runners ────────────────────────────────────────────────────────────

def _run_graph(thread_id: str, initial_state: dict) -> None:
    with _lock:
        graph = _sessions[thread_id]["graph"]
    config = {"configurable": {"thread_id": thread_id}}
    state  = graph.invoke(initial_state, config)
    with _lock:
        _sessions[thread_id]["state"] = state


def _resume_graph(thread_id: str, answers: list) -> None:
    with _lock:
        graph = _sessions[thread_id]["graph"]
    config = {"configurable": {"thread_id": thread_id}}
    state  = graph.invoke(Command(resume=answers), config)
    with _lock:
        _sessions[thread_id]["state"] = state


# ── routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/scout", methods=["POST"])
def scout():
    data = request.json or {}
    thread_id = str(uuid.uuid4())

    initial_state = {
        "request": {
            "role":      data.get("role", "").strip(),
            "location":  data.get("location", "").strip(),
            "seniority": data.get("seniority", "").strip() or None,
            "work_mode": data.get("work_mode", "").strip() or None,
            "currency":  data.get("currency", "").strip() or None,
            "details":   data.get("details", "").strip() or None,
        },
        "user_id": data.get("user_id", "web-user"),  # Store key
    }

    # Create a brand-new isolated graph + fresh MemorySaver for this session
    with _lock:
        _sessions[thread_id] = {
            "graph": build_graph(),          # fresh MemorySaver inside
            "state": {"status": "running"},
        }

    t = threading.Thread(
        target=_run_graph, args=(thread_id, initial_state), daemon=True
    )
    t.start()
    t.join()   # block until first interrupt or completion

    return jsonify({"thread_id": thread_id, **_build_response(thread_id)})


@app.route("/resume", methods=["POST"])
def resume():
    data      = request.json or {}
    thread_id = data.get("thread_id")
    answers   = data.get("answers", [])

    if not thread_id:
        return jsonify({"error": "missing thread_id"}), 400

    with _lock:
        if thread_id not in _sessions:
            return jsonify({"error": "session not found"}), 400
        _sessions[thread_id]["state"] = {"status": "running"}

    t = threading.Thread(
        target=_resume_graph, args=(thread_id, answers), daemon=True
    )
    t.start()
    t.join()

    return jsonify({"thread_id": thread_id, **_build_response(thread_id)})


@app.route("/result")
def result():
    thread_id = request.args.get("thread_id")
    if not thread_id:
        return jsonify({"error": "missing thread_id"}), 400
    return jsonify(_build_response(thread_id))


# ── response builder ─────────────────────────────────────────────────────────

def _build_response(thread_id: str) -> dict:
    with _lock:
        session = _sessions.get(thread_id)

    if not session:
        return {"status": "not_found"}

    state = session.get("state", {})

    # Still running
    if state.get("status") == "running":
        return {"status": "running"}

    # Paused for clarification
    if "__interrupt__" in state:
        payload = state["__interrupt__"][0].value
        return {
            "status":    "paused",
            "kind":      payload.get("kind", "clarify"),
            "message":   payload.get("message", ""),
            "questions": payload.get("questions", []),
            "fields":    payload.get("fields", []),
        }

    # Completed — read counters DIRECTLY from state, never from the brief text
    postings      = state.get("postings") or []
    fetch_rounds  = state.get("fetch_rounds") or 1
    dedupe_removed = state.get("dedupe_removed") or 0
    raw_fetched   = state.get("raw_fetched") or 0

    # postings_analysed = how many postings the analyse node actually saw
    # (may differ from len(postings) if the relevance filter narrowed it further)
    brief         = state.get("brief") or {}
    run_notes     = brief.get("run_notes") or {}
    analysed      = run_notes.get("postings_analysed") or len(postings)

    brief_md   = state.get("brief_md") or ""
    brief_html = markdown2.markdown(
        brief_md, extras=["tables", "fenced-code-blocks"]
    )

    return {
        "status":            "done",
        "brief_html":        brief_html,
        "brief_json":        json.dumps(brief, indent=2),
        # These three drive the stat boxes — read from real state counters
        "postings_analysed": analysed,
        "fetch_rounds":      fetch_rounds,
        "dedupe_removed":    dedupe_removed,
        "raw_fetched":       raw_fetched,
        "hiring_outlook":    brief.get("hiring_outlook", ""),
        "outlook_reason":    brief.get("outlook_reason", ""),
    }


# ── entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=False, port=5000, threaded=True)
