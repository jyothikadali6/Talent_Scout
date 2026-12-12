# Talent Market Scout Agent

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring
request into an evidence-backed talent market brief: how many jobs are open, what they pay,
which skills employers want, and how hard the role will be to hire.

## What it does

1. **Intake** the hiring request (role, location, optional seniority / work mode / currency)
   into a typed graph state.
2. **Clarify** — if the request is ambiguous (e.g. "Engineer, Texas"), the graph pauses with
   `interrupt()`, asks 1–3 targeted questions, and resumes with `Command(resume=...)`,
   merging the answers into state. Clear requests skip the pause entirely.
3. **Plan and fetch** — drafts a search plan (title variants, locations, lookback window,
   target volume), then fetches real postings from the Adzuna jobs API through tool calling
   (`search_jobs` is a LangChain `@tool` bound to the model; the model decides which queries
   to run). Postings are deduped and relevance-filtered. If fewer than 12 relevant postings
   come back, the search broadens and refetches, at most twice, then continues with what it
   has and says so in the brief.
4. **Analyse** — postings are batched (50 per batch) so skill extraction fits the context
   window. All quantitative statistics — posting counts, recency, top employers, salary
   median and middle-50%, skill frequencies with variant merging ("Postgres" = "PostgreSQL")
   — are computed deterministically in Python, never by the LLM, so every number traces back
   to real postings.
5. **Brief** — a structured market brief (Pydantic models → JSON and Markdown) with a
   summary, insights carrying confidence tags and evidence counts, recommendations (title,
   salary band, JD-leading skills), exactly one hiring-outlook rating with a one-line reason,
   and run notes (questions asked/answered, postings analysed, assumptions).

An optional second pause lets the user approve or amend the search plan before fetching
(`--approve-plan`).

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -e .
cp .env.example .env   # then fill in your keys
```

Get a free Adzuna key at <https://developer.adzuna.com/>.

**Offline mode:** if you leave the API keys blank (or set `OFFLINE=1`), the agent runs
end-to-end against bundled fixture postings with deterministic fallbacks for every LLM step,
so you can demo the pauses, the retry loop and the brief shape with zero cost or network.

## Run

```bash
# Clear request — goes straight through, no pause
python -m talent_scout.run --role "Data Analyst" --location "Bangalore" --thread run1 \
    --out samples/clear-request

# Ambiguous request — pauses, asks, resumes
python -m talent_scout.run --request "Engineer, Texas" --thread run2 --out samples/ambiguous-request

# With the optional plan-approval pause
python -m talent_scout.run --request "Engineer, Texas" --approve-plan --thread run3
```

When the agent pauses it prints its questions and reads your answers from stdin; answering
resumes the run on the same checkpointer thread. Output is printed and written to
`<out>/brief.json`, `<out>/brief.md` and `<out>/run_notes.json`.

Regenerate the bundled sample runs offline:

```bash
python scripts/make_samples.py
```

Run the tests (offline, no keys needed):

```bash
pytest tests -q
```

## Architecture

```
START → intake → load_prefs → (clarify?) → clarify → plan → (approve?) → fetch
                                          ↘ plan (skip)                    ↓
                                                             route_fetch_or_send
                                                             ↙              ↘
                                                         broaden     Send × N batches
                                                             ↓              ↓
                                                           fetch   [analyse_batch × N]  ← parallel
                                                                          ↓
                                                                   merge_batches → brief → save_prefs → END
```

| Piece | Where | Notes |
| --- | --- | --- |
| Typed state (17 fields) | `talent_scout/state.py` | every field documented |
| Graph + routing | `talent_scout/graph.py` | 4 conditional edges, Send fan-out |
| HITL pause | `nodes/clarify.py`, `nodes/plan.py` | `interrupt()` / `Command(resume=...)` |
| Jobs tool | `talent_scout/tools.py` | Adzuna `@tool`, retry/backoff, fixture fallback |
| Fetch + retries | `nodes/fetch.py` | LLM tool loop, dedupe, relevance filter, broaden |
| Parallel analysis | `nodes/analyse.py` | Send fan-out → `analyse_batch` × N → `merge_batches` |
| Deterministic stats | `talent_scout/analysis.py` | salary percentiles, skill counts, variant merging |
| Structured brief | `schemas.py`, `nodes/brief.py`, `render.py` | Pydantic → JSON + Markdown |
| LLM setup | `talent_scout/llm.py` | Gemini/OpenAI/Anthropic, offline fallback |
| Long-term memory | `talent_scout/store.py`, `nodes/store_nodes.py` | LangGraph `InMemoryStore` |
| Web UI | `app/server.py`, `app/templates/index.html` | Flask, handles pause inline |

Design choices worth knowing:

- **Numbers are computed, not generated.** The LLM writes narrative wording; counts,
  percentiles and skill frequencies come from `analysis.py`. Each insight carries
  `postings_behind` so a reader can audit the evidence.
- **Confidence thresholds** (stated, and applied uniformly): High ≥ 15 postings behind the
  insight, Medium 5–14, Low < 5.
- **Salary normalisation:** hourly × 2080, monthly × 12, daily × 260; currency converted via
  static rates into the requested target currency. Periods missing from the API are inferred
  from magnitude. These assumptions are printed in every brief's run notes.
- **Degradation everywhere:** no key / rate-limited API / malformed structured output each
  fall back to a deterministic path instead of crashing the run.

## Samples

- `samples/clear-request/` — "Data Analyst, Bangalore": no pause, one fetch round, live Adzuna
  postings, brief in INR with pay percentiles and skill frequencies.
- `samples/ambiguous-request/` — "Engineer, Texas": clarifying pause (role + location),
  resumed answers ("Software Engineer", "Austin, TX"), plan-approval pause, live postings,
  brief in USD. With live data Austin already returns enough postings, so the broaden retry
  loop does not fire in this particular run; the tests exercise it against fixtures where a
  city-scoped search is thin.

Both were produced by `scripts/make_samples.py` against the live Adzuna API when credentials are
configured, and against fixtures otherwise; `questions.txt` records the pause transcript and
`run_notes.json` the full fetch/analysis trace.

## Web UI

Start the Flask server:

```bash
python app/server.py
```

Open **http://127.0.0.1:5000**. The form handles role, location, seniority, work mode and
currency. When the agent needs clarification, the questions appear inline and the brief
renders in place once the run completes. A JSON tab shows the raw structured output.

## Known limitations

- Static FX rates and period inference are approximations; salary bands are directional, not
  payroll-grade.
- Lexical relevance filtering can drop adjacent titles (a "DevOps Engineer" posting may not
  count toward a "Software Engineer" brief).
- Salary percentiles treat each posting equally; midpoint-of-range slightly narrows spread.
- The broaden strategy is heuristic (wider location, then longer window), not learned.
- Adzuna caps at 50 results per query; high-volume markets are sampled, not exhaustively counted.
- LangGraph Store is in-memory; preferences are lost on server restart.
- No public deployment; runs locally only.
