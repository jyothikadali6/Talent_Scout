"""LangGraph Store integration for long-term user preferences.

Persists user preferences (currency, default location, seniority) across runs
using LangGraph's InMemoryStore. The store is keyed by user_id so different
users keep separate preferences. On each run:
  - load_preferences  -- reads saved prefs and merges them into the request
  - save_preferences  -- writes updated prefs back after the run completes

This is the stretch-goal feature from the assessment spec.
"""

from langgraph.store.memory import InMemoryStore

# Module-level store instance — shared across all sessions in this process.
# Replace with AsyncPostgresStore / RedisStore for production persistence.
_store = InMemoryStore()

NAMESPACE = ("user_preferences",)


def get_store() -> InMemoryStore:
    return _store


def load_preferences(store: InMemoryStore, user_id: str) -> dict:
    """Return saved preferences for user_id, or empty dict if first run."""
    try:
        item = store.get(NAMESPACE, user_id)
        return item.value if item else {}
    except Exception:
        return {}


def save_preferences(store: InMemoryStore, user_id: str, prefs: dict) -> None:
    """Persist updated preferences for user_id."""
    try:
        existing = load_preferences(store, user_id)
        existing.update({k: v for k, v in prefs.items() if v})
        store.put(NAMESPACE, user_id, existing)
    except Exception:
        pass  # store errors never crash the run


def prefs_from_request(request: dict) -> dict:
    """Extract the preference fields worth persisting from a completed request.
    Currency is NOT saved — it's inferred from location each run, not a stable preference.
    """
    return {
        k: request.get(k)
        for k in ("seniority", "work_mode")   # currency excluded intentionally
        if request.get(k)
    }
