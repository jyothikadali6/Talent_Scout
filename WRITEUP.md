# Talent Market Scout Agent — write-up

## Architecture: graph and state

The agent is one LangGraph `StateGraph` with eight nodes and three conditional edges:

```
START -> intake -> (clarify?) -> plan -> (approve?) -> fetch -> (enough?) -> analyse -> brief -> END
```

State is a single typed `GraphState` (`state.py`) holding: the message history (LangChain
reducer), the hiring request, clarification records, the current search plan, accumulated
postings with fetch/dedupe counters, the computed analysis statistics, and the final brief in
both JSON and Markdown. Keeping postings and counters in state, rather than hidden inside a
node, is what makes the retry loop and the pauses resumable: after an interrupt or a broaden
round, every node reads the same auditable picture.

The two examined routing decisions are conditional edges. *Clarify or skip*: the intake node
classifies the request (LLM structured output, with a deterministic heuristic fallback) and
sets a flag; the edge routes to the clarify node or straight to planning. *Enough postings
or fetch again*: after each fetch, postings below a 12-posting threshold (or retries
exhausted at 3 rounds) route to `broaden`, which widens location first and lookback window
second, then returns to `fetch`.

Why this shape: analysis quality depends only on postings, so postings are the graph's
central data structure; everything else (plan, brief) is derived state that can be recomputed
after a pause. Numbers are deliberately *not* LLM output — `analysis.py` computes counts,
recency, salary percentiles and skill frequencies in Python, and the model writes narrative
over those statistics. Every insight carries `postings_behind`, clamped to reality, so each
figure traces to real postings.

## Human-in-the-loop

The clarify node calls `interrupt()` with the questions and their target fields. Because the
graph is compiled with a `MemorySaver` checkpointer and a stable thread id, the CLI can end
the process entirely and later resume with `Command(resume=[answers])`; the run re-enters the
clarify node with all prior state intact, merges each answer into the matching request field,
records the Q/A pair for the brief's run notes, and continues to planning. Clear requests
never pause — the heuristic only fires for single generic role words ("Engineer") or
state/country-level locations. An optional second pause (`--approve-plan`) interrupts with
the drafted plan; disapproval with feedback routes back to the plan node for redrafting.

## Failure modes — honestly

- **Relevance filtering is lexical.** After clarifying "Software Engineer", postings titled
  "DevOps Engineer" or "Data Engineer" are excluded because title tokens don't overlap the
  plan's meaningful tokens. That protects precision at the cost of recall; adjacent-specialism
  demand is undercounted.
- **Salary normalisation is approximate.** Midpoint-of-range narrows spread; period
  inference from magnitude (hourly < 500, INR monthly < 100k) can misclassify unusual
  postings; FX is a static rate table.
- **Confidence tags measure evidence volume, not correctness.** 15+ postings behind an
  insight earns "High" even if the underlying postings are skewed toward one employer or
  source.
- **Hiring outlook is rule-based** when the LLM path is unavailable or malformed: it keys off
  posting volume and pay-disclosure share. It cannot yet distinguish talent scarcity from
  demand-side competition.
- **Broadening is heuristic**, not model-driven: wider location, then longer window. A niche
  role in a small city can exhaust retries and still land below the posting threshold; the
  brief then says so in run notes rather than inventing numbers.
- **Adzuna sampling caps** mean high-volume markets reflect roughly the top-50 most relevant
  results per query, and sample-run fixtures are synthetic (clearly labelled) so the repo is
  runnable without keys.

## What's next with more time

Persist a `MemorySaver`→SQLite/Postgres checkpointer and add a LangGraph `Store` for user
preferences (currency, seniority defaults) across runs; use the `Send` API to analyse batches
in parallel; rank skills by co-occurrence with seniority and pay rather than raw frequency;
validate the outlook label against time-to-fill evidence; and wrap the CLI in a minimal web UI
that surfaces both pauses as proper forms.
