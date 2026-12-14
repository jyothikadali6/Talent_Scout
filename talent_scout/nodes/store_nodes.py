"""Nodes that interact with the LangGraph Store.

load_prefs_node  -- called right after intake; merges saved preferences into
                    the request so currency/seniority carry over automatically.
                    Also infers currency from location when not explicitly set.
save_prefs_node  -- called right before END; persists any new preferences.
"""

from ..nodes.plan import _currency_for
from ..store import get_store, load_preferences, prefs_from_request, save_preferences


def _resolve_currency(request: dict) -> dict:
    """Infer currency from location. User explicit selection overrides this."""
    request = dict(request)
    # Always derive from location — Austin=USD, Bangalore=INR, London=GBP.
    # Only keep user's explicit selection (non-empty string from form dropdown).
    if not request.get("currency"):
        request["currency"] = _currency_for(request.get("location", ""), None)
    return request


def load_prefs_node(state: dict) -> dict:
    """Merge long-term preferences and resolve currency from location."""
    user_id = state.get("user_id") or "default"
    store   = get_store()
    prefs   = load_preferences(store, user_id)

    request = dict(state.get("request") or {})

    # Apply saved preferences only when field is blank this run
    for field in ("currency", "seniority", "work_mode"):
        if not request.get(field) and prefs.get(field):
            request[field] = prefs[field]

    # Infer currency from location if still not set
    request = _resolve_currency(request)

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
