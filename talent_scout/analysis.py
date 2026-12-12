"""Deterministic market analysis over fetched postings.

Design decision: every number that appears in the brief is computed here in
plain Python, not hallucinated by the LLM. The model writes the narrative and
chooses wording; the counts, percentiles and skill frequencies come from this
module so each figure traces back to real postings. The LLM is used only to
extract skills from free text (batched), after which counting and variant
merging are again deterministic.
"""

import os
import re
from collections import Counter, defaultdict
from datetime import date, datetime

# Static FX rates (per 1 unit of currency, USD basis). Documented as an
# assumption in run notes; good enough for banding, never for payroll.
FX_PER_USD = {
    "USD": 1.0,
    "INR": 83.0,
    "EUR": 0.92,
    "GBP": 0.79,
    "CAD": 1.36,
    "AUD": 1.52,
}

# Canonical skill -> variants that should be counted together.
SKILL_LEXICON: dict[str, list[str]] = {
    "SQL": ["sql", "mysql", "postgresql", "postgres", "tsql", "redshift"],
    "Python": ["python", "pandas"],
    "Excel": ["excel", "spreadsheet"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Looker": ["looker"],
    "AWS": ["aws", "amazon web services", "ec2", "s3"],
    "Azure": ["azure"],
    "GCP": ["gcp", "google cloud"],
    "Spark": ["spark", "pyspark"],
    "Airflow": ["airflow"],
    "Docker": ["docker", "containers"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Java": ["java", "spring"],
    "JavaScript": ["javascript", "js", "react", "node"],
    "TypeScript": ["typescript"],
    "React": ["react"],
    "Go": ["golang", "go lang"],
    "C++": ["c++"],
    "C": ["c language"],
    "Machine Learning": ["machine learning", "ml ", "pytorch", "tensorflow", "scikit"],
    "Statistics": ["statistics", "statistical", "a/b testing", "ab testing"],
    "ETL": ["etl", "elt", "dbt"],
    "Communication": ["communication"],
    "AutoCAD": ["autocad", "cad"],
    "Civil 3D": ["civil 3d"],
    "Revit": ["revit"],
    "SolidWorks": ["solidworks"],
    "Project Management": ["project management", "pmp"],
    "Git": ["git", "github"],
    "Linux": ["linux"],
    "Terraform": ["terraform"],
    "LabVIEW": ["labview"],
    "Lean Manufacturing": ["lean"],
}

_ALIAS_TO_CANONICAL = {
    variant: canonical
    for canonical, variants in SKILL_LEXICON.items()
    for variant in variants
}


def canonicalise_skill(name: str) -> str:
    """Merge spelling/format variants onto one canonical name per skill."""
    key = re.sub(r"[^a-z0-9+# ]", "", name.lower()).strip()
    if key in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[key]
    for alias, canonical in _ALIAS_TO_CANONICAL.items():
        if alias in key:
            return canonical
    return name.strip().title() or name


def offline_skills(posting: dict) -> list[str]:
    """Lexicon scan used when no LLM is configured (or extraction failed)."""
    text = f"{posting.get('title', '')} {posting.get('description', '')}".lower()
    found = set()
    for canonical, variants in SKILL_LEXICON.items():
        for variant in variants:
            if re.search(rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])", text):
                found.add(canonical)
                break
    return sorted(found)


def target_currency(override: str | None = None) -> str:
    return (override or os.getenv("TARGET_CURRENCY") or "USD").upper()


def _infer_period(value: float, stated: str | None, currency: str) -> str:
    if stated:
        return stated
    # Hourly wages and monthly INR figures need scaling to annual.
    if value <= 500 and currency != "INR":
        return "hourly"
    if currency == "INR" and value < 100000:
        return "monthly"
    return "annual"


def annualised_in_currency(posting: dict, target: str) -> float | None:
    """Normalise a posting's salary to annual, in the target currency.

    Returns None when the posting discloses no usable salary.
    """
    smin, smax = posting.get("salary_min"), posting.get("salary_max")
    if smin is None and smax is None:
        return None
    if smin and smax:
        value = (smin + smax) / 2
    else:
        value = smin or smax
    if not value or value <= 0:
        return None
    currency = (posting.get("salary_currency") or "USD").upper()
    period = _infer_period(value, posting.get("salary_period"), currency)
    if period == "hourly":
        value *= 2080
    elif period == "monthly":
        value *= 12
    elif period == "daily":
        value *= 260
    # Convert source -> USD -> target.
    usd = value / FX_PER_USD.get(currency, 1.0)
    return usd * FX_PER_USD.get(target, 1.0)


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return sorted_values[idx]


def _parse_created(created: str) -> date | None:
    try:
        return datetime.strptime((created or "")[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def analyse_postings(
    postings: list[dict],
    skills_by_posting: dict[str, list[str]],
    currency: str | None = None,
) -> dict:
    """Compute all brief statistics from postings plus per-posting skills."""
    target = target_currency(currency)
    total = len(postings)

    created = [d for d in (_parse_created(p.get("created", "")) for p in postings) if d]
    today = max(created) if created else date.today()
    fresh7 = sum(1 for d in created if (today - d).days <= 7)
    fresh30 = sum(1 for d in created if (today - d).days <= 30)

    employers = Counter(p.get("company") or "Unknown" for p in postings)

    salaries = sorted(
        v
        for v in (annualised_in_currency(p, target) for p in postings)
        if v is not None
    )
    disclosed = len(salaries)
    salary_stats = {
        "disclosed": disclosed,
        "share_disclosed": round(disclosed / total, 3) if total else 0.0,
        "median": percentile(salaries, 0.5) if salaries else None,
        "p25": percentile(salaries, 0.25) if salaries else None,
        "p75": percentile(salaries, 0.75) if salaries else None,
        "currency": target,
    }

    skill_counts: Counter[str] = Counter()
    for pid, skills in skills_by_posting.items():
        for skill in skills:
            skill_counts[canonicalise_skill(skill)] += 1
    top_skills = [
        {"skill": s, "count": c, "share": round(c / total, 3)}
        for s, c in skill_counts.most_common(10)
        if total and c >= 2  # ignore one-off noise
    ]

    return {
        "postings_total": total,
        "fresh_7d": fresh7,
        "fresh_30d": fresh30,
        "top_employers": [
            {"employer": e, "count": c} for e, c in employers.most_common(5)
        ],
        "salary": salary_stats,
        "top_skills": top_skills,
    }


def batch_postings(postings: list[dict], max_batch: int = 50) -> list[list[dict]]:
    """Split postings into batches so skill extraction fits the context window."""
    return [postings[i : i + max_batch] for i in range(0, len(postings), max_batch)]


def merge_skills(batches: list[dict[str, list[str]]]) -> dict[str, list[str]]:
    """Merge per-batch extraction results keyed by posting id."""
    merged: dict[str, list[str]] = defaultdict(list)
    for batch in batches:
        for pid, skills in batch.items():
            merged[pid].extend(skills)
    return {pid: sorted(set(skills)) for pid, skills in merged.items()}


def hiring_outlook_from_stats(stats: dict) -> tuple[str, str]:
    """Deterministic outlook fallback (also used to sanity-check the LLM's)."""
    salary = stats["salary"]
    disclosed = salary["disclosed"]
    total = stats["postings_total"]
    if total == 0:
        return "Hard to fill", "No relevant postings found for this market."
    if total < 10:
        return (
            "Hard to fill",
            f"Only {total} relevant postings in the window, indicating thin demand-side "
            "visibility and likely a niche profile.",
        )
    if disclosed and disclosed / total < 0.4:
        return (
            "Competitive",
            f"Employers disclose pay in only {salary['share_disclosed']:.0%} of postings, "
            "common in markets where many employers chase the same profile.",
        )
    return (
        "Competitive",
        f"{total} active postings with a disclosed-pay median of "
        f"{salary['currency']} {salary['median'] or 0:,.0f}; a contested market.",
    )
