"""Synthetic generator for Indian tech job postings (Jan 2024 - Dec 2025).

Why synthetic?  Job-board data (Naukri, LinkedIn, Indeed) cannot be redistributed
under their terms of service, so this project ships a *calibrated simulation*
instead. The generator is fully documented and seeded, so every number in the
README is reproducible. The analysis code only consumes the raw columns a
scraper would give you (title, city, experience, salary band, free-text
description) so it works unchanged on real scraped data.

What the simulation encodes (see ``ROLE_PROFILES``, ``SKILL_TRENDS``,
``SKILL_PREMIUM``):
* 10 role families with their own skill-mention probabilities
* skill popularity that drifts month by month (GenAI up, Hadoop down, ...)
* salary in LPA driven by role, city, experience, company type and skills
* messy text: aliases ("PowerBI", "sklearn"), title variants, ~28% undisclosed pay
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .skills import SKILL_TAXONOMY

START = pd.Timestamp("2024-01-01")
MONTHS = 24

# role -> (base salary LPA at 0 yrs in Bengaluru, start-share, end-share, {skill: prob})
ROLE_PROFILES: dict[str, dict] = {
    "Data Analyst": dict(
        base=4.6, share=(0.17, 0.14),
        skills={"SQL": 0.85, "Excel": 0.75, "Python": 0.55, "Power BI": 0.55, "Tableau": 0.35,
                "Statistics": 0.40, "Pandas": 0.20, "Communication": 0.55, "Stakeholder Management": 0.25,
                "Looker": 0.08, "A/B Testing": 0.10, "R": 0.12, "Problem Solving": 0.35, "Generative AI": 0.04},
    ),
    "Business Analyst": dict(
        base=5.2, share=(0.11, 0.09),
        skills={"SQL": 0.60, "Excel": 0.80, "Power BI": 0.40, "Tableau": 0.25, "Stakeholder Management": 0.60,
                "Communication": 0.70, "Agile": 0.45, "Problem Solving": 0.40, "Python": 0.20,
                "Statistics": 0.15, "Generative AI": 0.03},
    ),
    "BI Developer": dict(
        base=5.0, share=(0.07, 0.06),
        skills={"Power BI": 0.75, "SQL": 0.90, "Tableau": 0.40, "Data Modeling": 0.50, "ETL": 0.45,
                "Excel": 0.40, "Azure": 0.30, "Snowflake": 0.12, "Looker": 0.12, "Communication": 0.30, "dbt": 0.05},
    ),
    "Data Scientist": dict(
        base=8.5, share=(0.13, 0.12),
        skills={"Python": 0.95, "Machine Learning": 0.85, "SQL": 0.70, "Statistics": 0.65, "scikit-learn": 0.45,
                "Pandas": 0.45, "NumPy": 0.30, "Deep Learning": 0.40, "TensorFlow": 0.25, "PyTorch": 0.25,
                "NLP": 0.30, "A/B Testing": 0.20, "Spark": 0.15, "AWS": 0.20, "Tableau": 0.10, "R": 0.15,
                "Generative AI": 0.15, "LLMs": 0.12, "Communication": 0.35, "Computer Vision": 0.10,
                "Git": 0.20, "Docker": 0.10},
    ),
    "ML Engineer": dict(
        base=9.5, share=(0.08, 0.09),
        skills={"Python": 0.95, "Machine Learning": 0.80, "Deep Learning": 0.60, "PyTorch": 0.45,
                "TensorFlow": 0.40, "MLOps": 0.45, "Docker": 0.55, "Kubernetes": 0.35, "AWS": 0.45,
                "GCP": 0.15, "Azure": 0.15, "SQL": 0.40, "NLP": 0.30, "Computer Vision": 0.25, "LLMs": 0.15,
                "Generative AI": 0.12, "Git": 0.40, "CI/CD": 0.25, "FastAPI": 0.20, "Spark": 0.15,
                "scikit-learn": 0.30, "C++": 0.08},
    ),
    "GenAI Engineer": dict(
        base=11.0, share=(0.02, 0.09),
        skills={"Python": 0.95, "LLMs": 0.90, "Generative AI": 0.85, "LangChain": 0.55, "RAG": 0.60,
                "Prompt Engineering": 0.55, "Vector Databases": 0.50, "NLP": 0.45, "PyTorch": 0.30,
                "FastAPI": 0.40, "Docker": 0.35, "AWS": 0.30, "Azure": 0.35, "GCP": 0.15, "MLOps": 0.20,
                "Deep Learning": 0.35, "REST APIs": 0.30, "Git": 0.30, "Machine Learning": 0.40},
    ),
    "Data Engineer": dict(
        base=8.0, share=(0.13, 0.13),
        skills={"SQL": 0.90, "Python": 0.80, "Spark": 0.70, "ETL": 0.70, "Airflow": 0.45, "Kafka": 0.30,
                "AWS": 0.50, "Azure": 0.35, "GCP": 0.20, "Snowflake": 0.30, "Databricks": 0.30, "dbt": 0.15,
                "Hadoop": 0.30, "Scala": 0.20, "Data Modeling": 0.45, "Docker": 0.20, "Git": 0.30,
                "Kubernetes": 0.08, "Linux": 0.20, "Generative AI": 0.04},
    ),
    "Backend Developer": dict(
        base=7.2, share=(0.12, 0.11),
        skills={"Java": 0.45, "Spring Boot": 0.35, "Python": 0.40, "Node.js": 0.30, "Golang": 0.12,
                "REST APIs": 0.70, "Microservices": 0.50, "SQL": 0.55, "PostgreSQL": 0.35, "MySQL": 0.30,
                "MongoDB": 0.30, "Redis": 0.25, "Docker": 0.45, "Kubernetes": 0.25, "AWS": 0.40,
                "Kafka": 0.20, "Git": 0.50, "Django": 0.15, "FastAPI": 0.12, "Flask": 0.10, "CI/CD": 0.25,
                "Linux": 0.20, "Generative AI": 0.03},
    ),
    "Full Stack Developer": dict(
        base=6.5, share=(0.11, 0.11),
        skills={"JavaScript": 0.80, "React": 0.70, "Node.js": 0.60, "TypeScript": 0.45, "MongoDB": 0.40,
                "REST APIs": 0.55, "SQL": 0.35, "MySQL": 0.25, "PostgreSQL": 0.20, "Git": 0.55, "AWS": 0.30,
                "Docker": 0.25, "Python": 0.25, "Django": 0.12, "Java": 0.15, "Redis": 0.10, "Agile": 0.25,
                "Generative AI": 0.03},
    ),
    "DevOps Engineer": dict(
        base=7.5, share=(0.06, 0.06),
        skills={"AWS": 0.70, "Azure": 0.35, "GCP": 0.20, "Docker": 0.80, "Kubernetes": 0.70,
                "Terraform": 0.50, "CI/CD": 0.80, "Linux": 0.70, "Git": 0.55, "Python": 0.40,
                "Agile": 0.15, "Golang": 0.08, "Kafka": 0.05, "MLOps": 0.05},
    ),
}
ROLES = list(ROLE_PROFILES)

# multiplicative drift in log-odds per year (positive = growing demand)
SKILL_TRENDS: dict[str, float] = {
    "Generative AI": 1.30, "LLMs": 1.20, "LangChain": 1.00, "RAG": 1.10, "Prompt Engineering": 0.60,
    "Vector Databases": 1.00, "Databricks": 0.55, "dbt": 0.60, "Snowflake": 0.40, "MLOps": 0.40,
    "PyTorch": 0.35, "Kubernetes": 0.25, "Terraform": 0.25, "FastAPI": 0.45, "Golang": 0.25,
    "TypeScript": 0.30, "Looker": 0.20, "Azure": 0.15,
    "Hadoop": -0.75, "TensorFlow": -0.30, "Tableau": -0.20, "Excel": -0.15, "Java": -0.10,
    "R": -0.35, "MySQL": -0.15, "Flask": -0.25, "Scala": -0.20,
}

# approximate log-salary premium for mentioning a skill (all else equal)
SKILL_PREMIUM: dict[str, float] = {
    "Generative AI": 0.10, "LLMs": 0.12, "LangChain": 0.06, "RAG": 0.07, "Vector Databases": 0.05,
    "MLOps": 0.08, "Kubernetes": 0.08, "Spark": 0.07, "Databricks": 0.07, "Kafka": 0.06,
    "Snowflake": 0.05, "AWS": 0.05, "GCP": 0.04, "Terraform": 0.05, "Golang": 0.08, "Scala": 0.06,
    "PyTorch": 0.05, "Deep Learning": 0.04, "Microservices": 0.05, "Stakeholder Management": 0.03,
    "Airflow": 0.04, "dbt": 0.04, "Computer Vision": 0.03,
    "Excel": -0.05, "Tableau": -0.01, "MySQL": -0.02, "Hadoop": -0.02, "Communication": -0.01,
}

CITIES = {  # city -> (share of postings, salary multiplier)
    "Bengaluru": (0.29, 1.00), "Hyderabad": (0.15, 0.97), "Pune": (0.12, 0.93),
    "Delhi NCR": (0.15, 0.96), "Mumbai": (0.10, 0.98), "Chennai": (0.09, 0.90),
    "Kolkata": (0.03, 0.80), "Ahmedabad": (0.02, 0.82), "Remote": (0.05, 0.95),
}
COMPANY_TYPES = {  # type -> (share, salary multiplier)
    "IT Services": (0.30, 0.78), "Startup": (0.24, 1.00), "Product": (0.16, 1.18),
    "MNC": (0.17, 1.05), "GCC": (0.13, 1.12),
}
WORK_MODES = {"Onsite": 0.45, "Hybrid": 0.43, "Remote": 0.12}

TITLE_VARIANTS = {
    "Data Analyst": ["Data Analyst", "Junior Data Analyst", "Senior Data Analyst", "Analytics Analyst", "Product Analyst"],
    "Business Analyst": ["Business Analyst", "Senior Business Analyst", "Business Analyst - IT", "Associate Business Analyst"],
    "BI Developer": ["BI Developer", "Power BI Developer", "Business Intelligence Engineer", "Tableau Developer"],
    "Data Scientist": ["Data Scientist", "Senior Data Scientist", "Associate Data Scientist", "Lead Data Scientist", "Data Scientist II"],
    "ML Engineer": ["Machine Learning Engineer", "ML Engineer", "Senior ML Engineer", "AI/ML Engineer", "Computer Vision Engineer"],
    "GenAI Engineer": ["GenAI Engineer", "Generative AI Engineer", "LLM Engineer", "AI Engineer - GenAI", "Applied AI Engineer (LLM)"],
    "Data Engineer": ["Data Engineer", "Senior Data Engineer", "Big Data Engineer", "Azure Data Engineer", "Analytics Engineer"],
    "Backend Developer": ["Backend Developer", "Java Developer", "Python Developer", "Backend Engineer", "SDE II - Backend", "Software Engineer - Backend"],
    "Full Stack Developer": ["Full Stack Developer", "MERN Stack Developer", "Full Stack Engineer", "React + Node Developer"],
    "DevOps Engineer": ["DevOps Engineer", "Site Reliability Engineer", "Cloud Engineer", "Platform Engineer", "SRE"],
}

_OPENERS = [
    "We are hiring a {title} to join our {ctype_l} team in {city}.",
    "Our {ctype_l} client is looking for a {title} ({exp_min}-{exp_max} yrs) for {city}.",
    "Exciting opportunity for a {title} at a fast-growing {ctype_l} company.",
    "Join us as a {title} and help build data-driven products used by millions of customers across India.",
]
_MUST = ["Must have:", "Key skills:", "Required skills:", "What you bring:", "Mandatory:"]
_NICE = ["Good to have:", "Nice to have:", "Bonus points for:", "Preferred:"]
_CLOSERS = [
    "Immediate joiners preferred.",
    "Notice period up to 30 days.",
    "Competitive CTC and ESOPs.",
    "Health insurance, learning budget and flexible hours.",
    "",
]


def _monthly_volume(rng: np.random.Generator, n: int) -> np.ndarray:
    """Distribute n postings over MONTHS with mild growth + Indian hiring seasonality."""
    t = np.arange(MONTHS)
    season = 1 + 0.10 * np.cos(2 * np.pi * (t % 12 - 1) / 12)  # peak Jan-Mar, dip in Jul-Aug
    season[(t % 12) == 11] *= 0.85  # December slowdown
    weights = (1 + 0.012 * t) * season
    return rng.multinomial(n, weights / weights.sum())


def _skill_prob(base: float, skill: str, years: float) -> float:
    """Apply logistic drift of SKILL_TRENDS[skill] per year to a base probability."""
    g = SKILL_TRENDS.get(skill, 0.0)
    logit = np.log(base / (1 - base)) + g * (years - 1.0)  # centred on Jan 2025
    return float(np.clip(1 / (1 + np.exp(-logit)), 0.005, 0.97))


def _alias(rng: np.random.Generator, skill: str) -> str:
    aliases = SKILL_TAXONOMY[skill][1]
    if skill == "R":
        return "R"
    a = aliases[rng.integers(len(aliases))]
    # recruiters capitalise inconsistently
    style = rng.random()
    if style < 0.45:
        return skill if rng.random() < 0.6 else a.title()
    if style < 0.8:
        return a.upper() if len(a) <= 4 else a.title()
    return a


def generate_postings(n: int = 12000, seed: int = 42, include_truth: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    per_month = _monthly_volume(rng, n)
    city_names, city_p = list(CITIES), np.array([v[0] for v in CITIES.values()])
    ctype_names, ctype_p = list(COMPANY_TYPES), np.array([v[0] for v in COMPANY_TYPES.values()])
    mode_names, mode_p = list(WORK_MODES), np.array(list(WORK_MODES.values()))

    rows = []
    job_id = 100000
    for m, count in enumerate(per_month):
        frac = m / (MONTHS - 1)
        role_w = np.array([p["share"][0] + frac * (p["share"][1] - p["share"][0]) for p in ROLE_PROFILES.values()])
        role_w /= role_w.sum()
        month_start = START + pd.DateOffset(months=m)
        days_in_month = month_start.days_in_month
        years = m / 12.0
        for _ in range(count):
            job_id += 1
            role = ROLES[rng.choice(len(ROLES), p=role_w)]
            prof = ROLE_PROFILES[role]
            city = city_names[rng.choice(len(city_names), p=city_p / city_p.sum())]
            ctype = ctype_names[rng.choice(len(ctype_names), p=ctype_p / ctype_p.sum())]
            mode = "Remote" if city == "Remote" else mode_names[rng.choice(3, p=mode_p)]

            title = rng.choice(TITLE_VARIANTS[role])
            senior_bias = 4 if any(k in title for k in ("Senior", "Lead", "II", "SRE")) else 0
            junior = any(k in title for k in ("Junior", "Associate"))
            exp_min = int(np.clip(rng.gamma(2.0, 1.6) + senior_bias - (1.5 if junior else 0), 0, 15))
            exp_max = exp_min + int(rng.choice([2, 3, 3, 4, 5]))

            skills = [s for s, p in prof["skills"].items() if rng.random() < _skill_prob(p, s, years)]
            # ensure at least 3 skills
            if len(skills) < 3:
                top = sorted(prof["skills"], key=prof["skills"].get, reverse=True)
                skills = list(dict.fromkeys(skills + top[:3]))
            rng.shuffle(skills)

            # salary (LPA)
            log_sal = np.log(prof["base"])
            log_sal += 0.135 * exp_min - 0.0035 * exp_min**2
            log_sal += np.log(CITIES[city][1]) + np.log(COMPANY_TYPES[ctype][1])
            log_sal += sum(SKILL_PREMIUM.get(s, 0.0) for s in skills)
            log_sal += 0.03 * years  # mild wage inflation
            log_sal += rng.normal(0, 0.16)
            mid = float(np.exp(log_sal))
            width = rng.uniform(0.15, 0.40)
            disclosed = rng.random() > (0.36 if ctype == "IT Services" else 0.24)
            sal_min = round(mid * (1 - width / 2), 1) if disclosed else np.nan
            sal_max = round(mid * (1 + width / 2), 1) if disclosed else np.nan

            # free-text description
            split = max(2, int(len(skills) * rng.uniform(0.55, 0.85)))
            must, nice = skills[:split], skills[split:]
            fmt = dict(title=title, city=city, ctype_l=ctype.lower() if ctype not in ("MNC", "GCC") else ctype,
                       exp_min=exp_min, exp_max=exp_max)
            parts = [rng.choice(_OPENERS).format(**fmt),
                     f"Experience: {exp_min}-{exp_max} years.",
                     rng.choice(_MUST) + " " + ", ".join(_alias(rng, s) for s in must) + "."]
            if nice:
                parts.append(rng.choice(_NICE) + " " + ", ".join(_alias(rng, s) for s in nice) + ".")
            parts.append(rng.choice(_CLOSERS))
            desc = " ".join(p for p in parts if p)

            row = dict(
                job_id=f"JOB{job_id}",
                posted_date=(month_start + pd.Timedelta(days=int(rng.integers(days_in_month)))).date().isoformat(),
                job_title=title,
                company_type=ctype,
                city=city,
                work_mode=mode,
                exp_min=exp_min,
                exp_max=exp_max,
                salary_min_lpa=sal_min,
                salary_max_lpa=sal_max,
                description=desc,
            )
            if include_truth:
                row["true_role"] = role
                row["true_skills"] = "|".join(sorted(skills))
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic Indian tech job postings")
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/raw/job_postings.csv"))
    args = ap.parse_args()
    df = generate_postings(args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df):,} postings -> {args.out}")


if __name__ == "__main__":
    main()
