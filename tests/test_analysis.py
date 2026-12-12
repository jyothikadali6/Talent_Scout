import os

os.environ.setdefault("OFFLINE", "1")
os.environ.setdefault("TARGET_CURRENCY", "USD")

from talent_scout.analysis import (  # noqa: E402
    annualised_in_currency,
    analyse_postings,
    canonicalise_skill,
    offline_skills,
    percentile,
)


def _posting(**over):
    base = {
        "id": "x",
        "title": "Data Analyst",
        "company": "Acme",
        "location": "Austin, TX",
        "created": "2025-01-10",
        "salary_min": None,
        "salary_max": None,
        "salary_currency": None,
        "salary_period": None,
        "description": "sql python excel",
    }
    base.update(over)
    return base


def test_hourly_and_missing_salary_normalisation():
    hourly = _posting(salary_min=50, salary_max=60, salary_currency="USD", salary_period="hourly")
    assert annualised_in_currency(hourly, "USD") == 114400  # midpoint 55 * 2080
    assert annualised_in_currency(_posting(), "USD") is None


def test_inr_monthly_normalisation():
    monthly = _posting(salary_min=50000, salary_max=None, salary_currency="INR", salary_period=None)
    usd = annualised_in_currency(monthly, "USD")
    assert 6500 < usd < 8000  # 50000*12/83


def test_skill_variant_merging():
    assert canonicalise_skill("Postgres") == canonicalise_skill("PostgreSQL") == "SQL"
    assert canonicalise_skill("power bi") == "Power BI"


def test_offline_skills_counts_once_per_posting():
    skills = offline_skills(_posting(description="python and PYTHON and python"))
    assert skills.count("Python") == 1


def test_percentile_and_stats():
    postings = [
        _posting(id=str(i), salary_min=i * 1000, salary_max=i * 1000,
                 salary_currency="USD", salary_period="annual")
        for i in range(1, 11)
    ]
    skills = {str(i): ["SQL"] for i in range(1, 11)}
    stats = analyse_postings(postings, skills)
    assert stats["postings_total"] == 10
    assert stats["salary"]["disclosed"] == 10
    assert stats["top_skills"][0]["count"] == 10
    assert percentile([10, 20, 30, 40], 0.5) == 30
