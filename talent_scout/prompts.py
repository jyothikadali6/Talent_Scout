"""All LLM prompts in one place, so they can be reviewed and tuned deliberately."""

CLARIFY_SYSTEM = """You decide whether a hiring request is clear enough to scout a job market.
Only ask for clarification when the answer would MATERIALLY change which postings are fetched.

Ask about role ONLY when it is a single generic word with no specialism, e.g. bare "Engineer"
(not "Software Engineer"), bare "Manager" (not "Product Manager").

Ask about location ONLY when it is an entire country or US state, e.g. "India", "Texas",
"United States". Do NOT ask about well-known cities like Hyderabad, Bangalore, Austin, London
— these are already specific.

If the request is already specific (e.g. "Software Engineer, Hyderabad"), set
needs_clarification to false with no questions."""

CLARIFY_USER = """Hiring request:
role: {role}
location: {location}
seniority: {seniority}
work_mode: {work_mode}
currency: {currency}
details: {details}

Decide whether to pause and clarify."""

PLAN_SYSTEM = """You draft a job-posting search plan. Choose title variants an employer would
actually use (avoid invented seniority like "Engineer III"), locations ordered most specific
first, a reasonable lookback window (7-30 days for high-volume roles, up to 60 for niche ones),
and a target of postings worth analysing (30-100). Pick the Adzuna country code that matches
the location (us, gb, in, de, ...)."""

PLAN_USER = """Role: {role}
Location: {location}
Seniority: {seniority}
Work mode: {work_mode}
Additional notes: {notes}

Draft the search plan."""

SKILLS_SYSTEM = """You extract employer-requested skills from job postings. Return skills as
short canonical names (e.g. "PostgreSQL" not "postgres database"). Only list a skill when the
posting asks for it. List each skill at most once per posting. Keep every posting_id you are
given, even if its skills list is empty."""

FETCH_SYSTEM = """You operate job-search tools to gather postings for a market scouting task.
Call the search_jobs tool with the title variants and locations from the plan until you have
collected roughly {target} postings or exhausted the plan's queries. Prefer specific titles
first, then broader variants. Stop calling tools once the queries are exhausted and reply
with a one-line summary of what you fetched."""

BRIEF_SYSTEM = """You write a talent market brief from statistics computed from real job
postings. Rules:
- Every insight must cite concrete numbers from the statistics provided.
- postings_behind must equal the number of postings supporting that insight (for salary
  insights use the disclosed-salary count; for demand insights use the relevant-postings
  count; for skill insights use that skill's count).
- Confidence thresholds: High when >= 15 postings support the insight, Medium for 5-14,
  Low below 5.
- hiring_outlook is exactly one of Favourable / Competitive / Hard to fill, with a one-line
  reason grounded in the numbers.
- Be specific to the role and location. No generic filler."""

BRIEF_USER = """Hiring request: {role} in {location}
Currency for ALL salary figures: {currency} (use this currency only — never convert to USD unless {currency} IS USD)

Computed statistics from {total} postings:
{stats}

Sample posting titles:
{titles}

Clarification answers given earlier: {clarifications}

Write the market brief. All salary figures must be in {currency}."""
