"""The jobs API exposed as a LangChain tool bound to the model.

Only one tool is exposed: search_jobs. It wraps the Adzuna public API with
timeout/retry/backoff and returns a compact JSON payload so the model stays in
context budget. When no credentials are configured the tool serves fixture
postings instead of failing, which keeps demo and sample-generation runs
possible without a key.
"""

import json
import os
import time

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

from . import fixtures

load_dotenv()

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
_TIMEOUT = 15
_ATTEMPTS = 3

# Adzuna omits salary_currency on many results; the endpoint's country is the
# reliable currency signal, so map it here and default compacted postings to it.
_COUNTRY_CURRENCY = {
    "us": "USD", "gb": "GBP", "in": "INR", "de": "EUR", "fr": "EUR",
    "ca": "CAD", "au": "AUD", "nl": "EUR", "es": "EUR", "it": "EUR",
}


def _credentials() -> tuple[str | None, str | None]:
    return os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")


def _adzuna_call(params: dict) -> dict:
    app_id, app_key = _credentials()
    country = params.get("country", "us")
    query = {
        "app_id": app_id,
        "app_key": app_key,
        "what": params["what"],
        "where": params.get("where", ""),
        "max_days_old": params.get("days_back", 30),
        "results_per_page": min(params.get("max_results", 50), 50),
        # NOTE: paging lives in the URL path (/search/<page>), not as a query
        # param -- Adzuna returns HTTP 400 for a stray `page` parameter.
        "sort_by": "relevance",
    }
    last_error = None
    for attempt in range(_ATTEMPTS):
        try:
            resp = requests.get(
                f"{ADZUNA_BASE}/{country}/search/1", params=query, timeout=_TIMEOUT
            )
            if resp.status_code in (429, 500, 502, 503):
                last_error = f"HTTP {resp.status_code}"
            elif resp.status_code == 200:
                return resp.json()
            else:
                # 4xx other than rate limiting will not improve on retry.
                return {"error": f"HTTP {resp.status_code}: {resp.text[:200]}", "results": []}
        except requests.RequestException as exc:  # timeouts, connection resets
            last_error = str(exc)
        time.sleep(2**attempt)  # 1s, 2s, 4s backoff
    return {"error": f"adzuna unavailable after retries: {last_error}", "results": []}


def _compact(result: dict, country: str) -> dict:
    """Project an Adzuna hit to the posting shape the rest of the graph uses."""
    salary_min = result.get("salary_min")
    salary_max = result.get("salary_max")
    return {
        "id": str(result.get("id") or result.get("redirect_url") or ""),
        "title": result.get("title") or "",
        "company": (result.get("company") or {}).get("display_name", "")
        if isinstance(result.get("company"), dict)
        else str(result.get("company") or ""),
        "location": result.get("location", {}).get("display_name", "")
        if isinstance(result.get("location"), dict)
        else str(result.get("location") or ""),
        "created": str(result.get("created", "") or "")[:10],
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": result.get("salary_currency")
        or _COUNTRY_CURRENCY.get(country, "USD"),
        # Adzuna exposes salary_isannual; fall back to inferring from magnitude.
        "salary_period": "annual" if result.get("salary_isannual") else None,
        "description": " ".join(
            str(result.get("description", "") or "").split()
        )[:1500],
    }


@tool
def search_jobs(
    what: str,
    where: str,
    country: str = "us",
    days_back: int = 30,
    max_results: int = 50,
) -> str:
    """Search live job postings for a role title in a location.

    Args:
        what: the job title or keywords to search for.
        where: the location to search in (city, state or country).
        country: Adzuna country code (us, gb, in, ...).
        days_back: only return postings newer than this many days.
        max_results: maximum postings to return (up to 50).

    Returns a JSON string: {"count": n, "postings": [...]} or {"error": "..."}.
    """
    use_fixtures = (
        os.getenv("OFFLINE", "").lower() in ("1", "true", "yes")
        or not all(_credentials())
    )
    country = (country or "us").lower()
    if use_fixtures:
        postings = fixtures.fixture_search(what, where)
        return json.dumps({"count": len(postings), "postings": postings})

    payload = _adzuna_call(
        {
            "what": what,
            "where": where,
            "country": country,
            "days_back": days_back,
            "max_results": max_results,
        }
    )
    if "error" in payload:
        return json.dumps({"error": payload["error"], "count": 0, "postings": []})
    postings = [_compact(r, country) for r in payload.get("results", [])]
    return json.dumps({"count": payload.get("count", len(postings)), "postings": postings})
