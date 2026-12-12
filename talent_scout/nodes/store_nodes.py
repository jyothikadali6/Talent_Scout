"""Nodes that interact with the LangGraph Store.

load_prefs_node  -- called right after intake; merges saved preferences into
                    the request so currency/seniority carry over automatically.
save_prefs_node  -- called right before END; persists any new preferences.
"""

from ..store import get_store, load_preferences, prefs_from_request, save_preferences


def load_prefs_node(state: dict) -> dict:
    """Merge long-term preferences into the current request (stretch goal)."""
    user_id = state.get("user_id") or "default"
    store   = get_store()
    prefs   = load_preferences(store, user_id)

    if not prefs:
        return {"user_id": user_id}

    request = dict(state.get("request") or {})
    # Only apply saved pref when user left the field blank this run
    for field in ("currency", "seniority", "work_mode"):
        if not request.get(field) and prefs.get(field):
            request[field] = prefs[field]

    return {"request": request, "user_id": user_id}


def save_prefs_node(state: dict) -> dict:
    """Persist preferences learned from this run for future runs."""
    user_id = state.get("user_id") or "default"
    store   = get_store()
    request = state.get("request") or {}
    prefs   = prefs_from_request(request)
    if prefs:
        save_preferences(store, user_id, prefs)
    return {}
