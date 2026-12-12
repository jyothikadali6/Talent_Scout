"""Offline fixture postings.

Used when no Adzuna credentials are configured (OFFLINE=1) so the whole graph,
including the pauses and the retry loop, runs end to end without network or
API cost. Fixtures are deliberately messy: hourly wages, missing salaries,
duplicate ids and a foreign currency, so normalisation paths are exercised.
"""

from datetime import date, timedelta

_TODAY = date(2025, 1, 15)


def _d(days_ago: int) -> str:
    return (_TODAY - timedelta(days=days_ago)).isoformat()


def _p(pid, title, company, location, days, smin, smax, currency, period, desc):
    return {
        "id": pid,
        "title": title,
        "company": company,
        "location": location,
        "created": _d(days),
        "salary_min": smin,
        "salary_max": smax,
        "salary_currency": currency,
        "salary_period": period,
        "description": desc,
    }


def analyst_bangalore() -> list[dict]:
    rows = [
        ("a1", "Data Analyst", "Flipkart", "Bangalore", 3, 900000, 1400000, "INR", "annual",
         "Analyst role needing SQL, Python, Excel and dashboards for ecommerce metrics."),
        ("a2", "Data Analyst", "Swiggy", "Bangalore", 5, 950000, 1500000, "INR", "annual",
         "Own delivery dashboards. SQL, Tableau, A/B testing, statistics required."),
        ("a3", "Business Data Analyst", "Zoho", "Chennai", 8, 800000, 1200000, "INR", "annual",
         "Analytics for product funnels: sql, python scripting, power bi."),
        ("a4", "Junior Data Analyst", "Mu Sigma", "Bangalore", 12, None, None, "INR", None,
         "Entry analyst. Excel, sql basics, communication skills."),
        ("a5", "Senior Data Analyst", "PhonePe", "Bangalore", 2, 1800000, 2600000, "INR", "annual",
         "Senior analyst: advanced sql, python, airflow, experimentation."),
        ("a6", "Analytics Specialist", "Razorpay", "Bangalore", 6, 1200000, 1800000, "INR", "annual",
         "Payments analytics. sql, python, tableau, etl pipelines."),
        ("a7", "Data Analyst", "CRED", "Bangalore", 15, 1100000, 1600000, "INR", "annual",
         "Member analytics. sql, python, redshift, statistics."),
        ("a8", "Data Analyst", "Infosys", "Bangalore", 20, 700000, 1100000, "INR", "annual",
         "Client reporting analyst. sql, excel, powerpoint."),
        ("a9", "Product Data Analyst", "Myntra", "Bangalore", 9, 1300000, 1900000, "INR", "annual",
         "Product analytics: sql, python, ab testing, looker dashboards."),
        ("a10", "Data Analyst II", "Accenture", "Bangalore", 25, 850000, 1250000, "INR", "annual",
         "Analyst for retail clients. sql, excel, tableau, etl."),
        ("a11", "Marketing Data Analyst", "Zomato", "Gurugram", 4, 1000000, 1500000, "INR", "annual",
         "Campaign analytics. sql, python, statistics, communication."),
        ("a12", "Data Analyst", "TCS", "Pune", 14, 650000, 1000000, "INR", "annual",
         "MIS analyst. sql, excel, reporting automation."),
        ("a13", "Lead Data Analyst", "Groww", "Bangalore", 1, 2200000, 3200000, "INR", "annual",
         "Lead analytics team. sql, python, spark, airbnb-style dashboards."),
        ("a14", "Data Analyst", "Byju's", "Bangalore", 40, 900000, 1300000, "INR", "annual",
         "Learning analytics. sql, excel, python pandas."),
        ("a15", "BI Data Analyst", "Freshworks", "Chennai", 7, 1000000, 1500000, "INR", "annual",
         "Internal BI. sql, postgresql, tableau, python."),
        ("a16", "Data Analyst", "Ola", "Bangalore", 11, 950000, 1400000, "INR", "annual",
         "Mobility analytics. sql, python, redshift."),
        ("a17", "Data Analyst", "Paytm", "Noida", 18, 800000, 1200000, "INR", "annual",
         "Risk analytics. sql, python, statistics."),
        ("a18", "Associate Data Analyst", "Dream11", "Mumbai", 6, 900000, 1350000, "INR", "annual",
         "Sports analytics. sql, excel, python, communication."),
        ("a19", "Data Analyst", "Airtable India", "Bangalore", 3, None, None, "INR", None,
         "Analyst, platform data. sql, python, dbt, airflow."),
        ("a20", "Data Analyst (Contract)", "Adecco", "Bangalore", 30, 350, 450, "INR", "hourly",
         "Contract analyst role. sql, excel."),
    ]
    return [_p(*r) for r in rows]


def engineer_austin() -> list[dict]:
    """Thin result set: returned for a city-scoped 'Engineer' search so the
    broaden-and-retry path triggers."""
    rows = [
        ("e1", "Field Engineer", "Halliburton", "Austin, TX", 10, 85000, 105000, "USD", "annual",
         "Field service engineer for drilling tools. mechanical aptitude, autocad."),
        ("e2", "Civil Engineer", "Kimley-Horn", "Austin, TX", 14, 78000, 95000, "USD", "annual",
         "Site civil design. autocad, civil 3d, project management."),
        ("e3", "Mechanical Engineer", "Flex", "Austin, TX", 22, 82000, 100000, "USD", "annual",
         "Enclosure design. solidworks, cad, thermal analysis."),
        ("e4", "Test Engineer", "NI (Emerson)", "Austin, TX", 8, 88000, 112000, "USD", "annual",
         "Hardware test engineering. labview, python basics."),
        ("e5", "Manufacturing Engineer", "Tesla", "Austin, TX", 5, 90000, 120000, "USD", "annual",
         "Gigafactory line engineering. lean, root cause, excel."),
        ("e6", "Structural Engineer", "Walter P Moore", "Austin, TX", 26, 84000, 102000, "USD", "annual",
         "Structural analysis. revit, ram, autocad."),
    ]
    return [_p(*r) for r in rows]


def engineer_texas() -> list[dict]:
    rows = [
        ("t1", "Software Engineer", "Oracle", "Austin, TX", 4, 110000, 150000, "USD", "annual",
         "Backend services in java, aws, kubernetes."),
        ("t2", "Software Engineer", "Atlassian", "Austin, TX", 6, 125000, 165000, "USD", "annual",
         "Fullstack: javascript, react, typescript."),
        ("t3", "DevOps Engineer", "Cloudflare", "Austin, TX", 9, 115000, 145000, "USD", "annual",
         "CI/CD and platform work. docker, kubernetes, terraform."),
        ("t4", "Software Engineer, Backend", "Indeed", "Austin, TX", 2, 120000, 160000, "USD", "annual",
         "Job search platform. python, postgres, aws."),
        ("t5", "Machine Learning Engineer", "Tesla", "Austin, TX", 12, 130000, 180000, "USD", "annual",
         "Applied ml. python, pytorch, spark."),
        ("t6", "Software Engineer", "IBM", "Austin, TX", 18, 95000, 130000, "USD", "annual",
         "Enterprise java services. java, git."),
        ("t7", "Platform Engineer", "Dell", "Round Rock, TX", 7, 105000, 135000, "USD", "annual",
         "Internal tooling. golang, docker, kubernetes."),
        ("t8", "Software Engineer", "HPE", "Houston, TX", 15, 100000, 132000, "USD", "annual",
         "Firmware and tooling. c++, python."),
        ("t9", "Site Reliability Engineer", "Charles Schwab", "Westlake, TX", 11, 118000, 150000, "USD", "annual",
         "SRE for trading systems. linux, kubernetes, aws."),
        ("t10", "Software Engineer", "USAA", "San Antonio, TX", 21, 98000, 128000, "USD", "annual",
         "Claims platform. java, spring, sql."),
        ("t11", "Backend Engineer", "Zoom", "Austin, TX", 3, 120000, 155000, "USD", "annual",
         "Realtime systems. c++, python, aws."),
        ("t12", "Data Engineer", "Expedia", "Austin, TX", 16, 112000, 142000, "USD", "annual",
         "Pipelines. python, spark, airflow, postgres."),
        ("t13", "Software Engineer", "Apple", "Austin, TX", 5, 135000, 175000, "USD", "annual",
         "Silicon tooling. python, swift."),
        ("t14", "Full Stack Engineer", "Procore", "Austin, TX", 24, 108000, 138000, "USD", "annual",
         "Rails and react. ruby, javascript, react."),
        ("t15", "Software Engineer", "Google", "Austin, TX", 1, 140000, 190000, "USD", "annual",
         "Search infra. python, c++, distributed systems."),
        ("t16", "QA Automation Engineer", "Audible", "Austin, TX", 19, 92000, 118000, "USD", "annual",
         "Test automation. python, selenium."),
        ("t17", "Embedded Software Engineer", "NXP", "Austin, TX", 13, 105000, 138000, "USD", "annual",
         "Driver development. c, rtos."),
        ("t18", "Software Engineer", "Meta", "Austin, TX", 8, 145000, 185000, "USD", "annual",
         "Feed ranking. python, pytorch."),
        ("t19", "Contract Software Engineer", "Insight Global", "Dallas, TX", 28, 60, 75, "USD", "hourly",
         "Contract role. java, aws."),
        ("t20", "Software Engineer", "Capital One", "Plano, TX", 17, 110000, 140000, "USD", "annual",
         "Card platform. java, aws, sql."),
        ("t21", "Software Engineer", "Amazon", "Austin, TX", 6, 130000, 170000, "USD", "annual",
         "Alexa team. java, python, aws."),
        ("t22", "Software Engineer", "Home Depot Tech", "Dallas, TX", 23, 102000, 132000, "USD", "annual",
         "Supply chain systems. java, gcp."),
    ]
    return [_p(*r) for r in rows]


def fixture_search(what: str, where: str) -> list[dict]:
    """Choose a fixture dataset for the query, with duplicate ids injected so
    the dedupe step has real work to do."""
    w = f"{what} {where}".lower()
    if "analyst" in w and ("bangalore" in w or "bengaluru" in w or "india" in w):
        data = analyst_bangalore()
    elif "engineer" in w and "austin" in w:
        data = engineer_austin()
    elif "engineer" in w and ("texas" in w or "tx" in w):
        data = engineer_texas()
    elif "engineer" in w:
        data = engineer_texas()
    else:
        data = analyst_bangalore()
    # Inject duplicates of two postings so dedupe is exercised.
    dupes = [dict(data[0]), dict(data[1])]
    return data + dupes
