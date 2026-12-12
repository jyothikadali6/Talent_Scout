"""Flask web server for the Talent Market Scout agent.

Each session gets its own graph + MemorySaver so state never bleeds between
requests. Sessions are stored in _sessions keyed by uuid thread_id.

Endpoints:
  GET  /        -- landing page
  POST /scout   -- start a new run
  POST /resume  -- resume a paused run with clarification answers
  GET  /result  -- poll for current run state
"""

import json
import threading
import uuid

import markdown2
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()

from langgraph.types import Command  # noqa: E402
from talent_scout.graph import build_graph  # noqa: E402

app = Flask(__name__)

# session store: thread_id -> { graph, state }
_sessions: dict[str, dict] = {}
_lock = threading.Lock()


def _get_or_create_session(thread_id: str) -> dict:
    """Return existing session or create a fresh one with its own graph."""
    with _lock:
        if thread_id not in _sessions:
            _sessions[thread_id] = {
                "graph": build_graph(),   # fresh MemorySaver per session
                "state": {"status": "running"},
            }
        return _sessions[thread_id]


def _run_graph(thread_id: str, initial_state: dict) -> None:
    session = _get_or_create_session(thread_id)
    config  = {"configurable": {"thread_id": thread_id}}
    state   = session["graph"].invoke(initial_state, config)
    with _lock:
        session["state"] = state


def _resume_graph(thread_id: str, answers: list[str]) -> None:
    with _lock:
        session = _sessions.get(thread_id)
    if not session:
        return
    config = {"configurable": {"thread_id": thread_id}}
    state  = session["graph"].invoke(Command(resume=answers), config)
    with _lock:
        session["state"] = state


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
        }
    }

    # Create session slot before the thread starts
    with _lock:
        _sessions[thread_id] = {
            "graph": build_graph(),
            "state": {"status": "running"},
        }

    t = threading.Thread(target=_run_graph, args=(thread_id, initial_state), daemon=True)
    t.start()
    t.join()   # block until first interrupt or completion

    return jsonify({"thread_id": thread_id, **_get_status(thread_id)})


@app.route("/resume", methods=["POST"])
def resume():
    data      = request.json or {}
    thread_id = data.get("thread_id")
    answers   = data.get("answers", [])

    if not thread_id or thread_id not in _sessions:
        return jsonify({"error": "session not found"}), 400

    with _lock:
        _sessions[thread_id]["state"] = {"status": "running"}

    t = threading.Thread(target=_resume_graph, args=(thread_id, answers), daemon=True)
    t.start()
    t.join()

    return jsonify({"thread_id": thread_id, **_get_status(thread_id)})


@app.route("/result")
def result():
    thread_id = request.args.get("thread_id")
    if not thread_id:
        return jsonify({"error": "missing thread_id"}), 400
    return jsonify(_get_status(thread_id))


def _get_status(thread_id: str) -> dict:
    with _lock:
        session = _sessions.get(thread_id)

    if not session:
        return {"status": "not_found"}

    state = session.get("state", {})

    if state.get("status") == "running":
        return {"status": "running"}

    # Interrupted — waiting for clarification
    if "__interrupt__" in state:
        payload = state["__interrupt__"][0].value
        return {
            "status":    "paused",
            "kind":      payload.get("kind"),
            "message":   payload.get("message", ""),
            "questions": payload.get("questions", []),
            "fields":    payload.get("fields", []),
        }

    # Completed
    brief     = state.get("brief", {})
    run_notes = brief.get("run_notes", {})
    brief_md  = state.get("brief_md", "")
    brief_html = markdown2.markdown(
        brief_md, extras=["tables", "fenced-code-blocks"]
    )

    return {
        "status":            "done",
        "brief_html":        brief_html,
        "brief_json":        json.dumps(brief, indent=2),
        "postings_analysed": run_notes.get("postings_analysed", 0),
        "fetch_rounds":      state.get("fetch_rounds", 1),
        "dedupe_removed":    state.get("dedupe_removed", 0),
        "hiring_outlook":    brief.get("hiring_outlook", ""),
        "outlook_reason":    brief.get("outlook_reason", ""),
    }


if __name__ == "__main__":
    app.run(debug=False, port=5000, threaded=True)
