"""Clean raw postings: normalise job titles into role families, extract skills,
derive salary midpoints, seniority bands and time columns."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .skills import SKILLS, extract_skills

# Ordered rules: first match wins. Lets messy titles ("SDE II - Backend",
# "MERN Stack Developer", "Applied AI Engineer (LLM)") map to one role family.
TITLE_RULES: list[tuple[str, str]] = [
    (r"gen\s?ai|generative|llm|applied ai", "GenAI Engineer"),
    (r"machine learning|\bml\b|ai/ml|computer vision", "ML Engineer"),
    (r"data scien", "Data Scientist"),
    (r"data engineer|big data|analytics engineer", "Data Engineer"),
    (r"\bbi\b|business intelligence|power bi|tableau", "BI Developer"),
    (r"business analyst", "Business Analyst"),
    (r"analyst", "Data Analyst"),
    (r"devops|sre|site reliability|cloud engineer|platform engineer", "DevOps Engineer"),
    (r"full\s?stack|mern|mean stack|react \+ node", "Full Stack Developer"),
    (r"backend|back-end|java developer|python developer|sde|software engineer", "Backend Developer"),
]
_TITLE_RES = [(re.compile(p, re.I), r) for p, r in TITLE_RULES]

SENIORITY_BINS = [-1, 1, 4, 8, 100]
SENIORITY_LABELS = ["Fresher (0-1)", "Junior (2-4)", "Mid (5-8)", "Senior (9+)"]


def normalize_title(title: str) -> str:
    for pat, role in _TITLE_RES:
        if pat.search(title or ""):
            return role
    return "Other"


def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["posted_date"] = pd.to_datetime(df["posted_date"])
    df["month"] = df["posted_date"].dt.to_period("M").dt.to_timestamp()
    df["quarter"] = df["posted_date"].dt.to_period("Q").astype(str)
    df["role"] = df["job_title"].map(normalize_title)
    df["seniority"] = pd.cut(df["exp_min"], SENIORITY_BINS, labels=SENIORITY_LABELS).astype(str)
    df["salary_mid_lpa"] = (df["salary_min_lpa"] + df["salary_max_lpa"]) / 2
    df["salary_disclosed"] = df["salary_mid_lpa"].notna()
    skill_lists = df["description"].map(extract_skills)
    df["skills"] = skill_lists.map("|".join)
    df["n_skills"] = skill_lists.map(len)
    return df


def skill_matrix(df: pd.DataFrame, skills: list[str] | None = None) -> pd.DataFrame:
    """One-hot (0/1) matrix: rows = postings, columns = skills."""
    skills = skills or SKILLS
    sets = df["skills"].fillna("").str.split("|").map(set)
    data = np.array([[s in row for s in skills] for row in sets], dtype=np.int8)
    return pd.DataFrame(data, columns=skills, index=df.index)
