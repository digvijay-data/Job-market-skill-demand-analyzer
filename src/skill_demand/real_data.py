"""Skill demand in real Indian job postings, January 2023 to June 2025.

Source: the public job-postings tables Luke Barousse collected from Google search
results for his SQL course. They hold the job title, place, date and the
skills found in each posting, but not the full text. The raw files are 390 MB and
are not copied here. This module downloads them, keeps India, and writes small
tables of counts to ``data/real/``.

    python -m skill_demand.real_data --download ~/job_postings

Two things make raw shares misleading, and both are handled here:

* **Reposts.** 27% of rows repeat the same company, title and place. One is kept per month.
* **A changing mix.** Data Scientist fell from 26% to 10% of the postings collected,
  which alone would make every ML skill look as if it were dying. Trends compare each
  role with itself and then average the roles with fixed weights.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://storage.googleapis.com/sql_de/"
FILES = ["job_postings_fact.csv", "skills_job_dim.csv", "skills_dim.csv"]
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "real"

EARLY = ("2023-01", "2023-06")  # the same six months of the year, two years apart
LATE = ("2025-01", "2025-06")

# Different spellings of one skill in the source, and names that are ordinary English words.
SAME_SKILL = {"powerbi": "power bi", "mongo": "mongodb", "sqlserver": "sql server", "no-sql": "nosql",
              "pyspark": "spark", "t-sql": "sql", "huggingface": "hugging face", "react.js": "react",
              "node": "node.js", "golang": "go", "visualbasic": "visual basic", "vue.js": "vue"}
AMBIGUOUS = {"go", "flow", "word", "c", "express", "planner", "terminal", "wire", "arch", "chef", "sheets",
             "unity", "assembly", "crystal", "phoenix", "notion", "zoom", "slack", "windows", "outlook",
             "spreadsheet", "electron", "puppet", "yarn", "swift", "rust", "dart", "ruby", "spring"}
NAMES = {"sql": "SQL", "aws": "AWS", "gcp": "GCP", "power bi": "Power BI", "r": "R", "sas": "SAS", "sap": "SAP",
         "nosql": "NoSQL", "bigquery": "BigQuery", "mongodb": "MongoDB", "mysql": "MySQL", "postgresql": "PostgreSQL",
         "pytorch": "PyTorch", "tensorflow": "TensorFlow", "numpy": "NumPy", "github": "GitHub", "gitlab": "GitLab",
         "scikit-learn": "scikit-learn", "ssis": "SSIS", "ssrs": "SSRS", "javascript": "JavaScript", "html": "HTML",
         "css": "CSS", "vba": "VBA", "dax": "DAX", "node.js": "Node.js", "powerpoint": "PowerPoint", "c++": "C++",
         "c#": "C#", "sql server": "SQL Server", "dynamodb": "DynamoDB", "fastapi": "FastAPI", "db2": "Db2",
         "sharepoint": "SharePoint", "nltk": "NLTK", "opencv": "OpenCV", "spss": "SPSS", "matlab": "MATLAB",
         "typescript": "TypeScript", "graphql": "GraphQL", "linux": "Linux", "unix": "Unix", "php": "PHP"}
CITIES = {"Bengaluru": ["bengaluru", "bangalore"], "Hyderabad": ["hyderabad", "secunderabad"],
          "Pune": ["pune", "pimpri"], "Chennai": ["chennai"], "Mumbai": ["mumbai", "thane"],
          "Delhi NCR": ["delhi", "gurugram", "gurgaon", "noida", "ghaziabad", "faridabad"],
          "Kolkata": ["kolkata"], "Ahmedabad": ["ahmedabad"], "Remote": ["anywhere"]}
GENAI_TITLE = r"gen\s?-?ai\b|generative|\bllms?\b|agentic|prompt engineer"


def _city(place: str) -> str:
    first = str(place).lower().split(",")[0]
    return next((city for city, keys in CITIES.items() if any(k in first for k in keys)), "Other or not stated")


def load_india(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (postings, posting-skill pairs) for India, without monthly reposts."""
    cols = ["job_id", "company_id", "job_title_short", "job_title", "job_location", "job_posted_date",
            "job_country", "salary_year_avg"]
    jobs = pd.read_csv(folder / FILES[0], usecols=cols)
    jobs = jobs[jobs["job_country"] == "India"].copy()
    collected = len(jobs)
    jobs["month"] = jobs["job_posted_date"].str[:7]
    jobs = jobs.sort_values("job_posted_date").drop_duplicates(["company_id", "job_title", "job_location", "month"])
    jobs["role"] = jobs["job_title_short"].str.replace("Senior ", "")
    jobs["city"] = jobs["job_location"].map(_city)
    jobs["genai_title"] = jobs["job_title"].fillna("").str.contains(GENAI_TITLE, case=False, regex=True)

    names = pd.read_csv(folder / FILES[2]).set_index("skill_id")["skills"].astype(str)
    pairs = pd.read_csv(folder / FILES[1])
    pairs = pairs[pairs["job_id"].isin(jobs["job_id"])]
    pairs = pairs.assign(skill=pairs["skill_id"].map(names).replace(SAME_SKILL))[["job_id", "skill"]].drop_duplicates()
    jobs["has_skills"] = jobs["job_id"].isin(pairs["job_id"])
    pairs = pairs[~pairs["skill"].isin(AMBIGUOUS)]
    pairs["skill"] = pairs["skill"].map(lambda s: NAMES.get(s, s.capitalize()))
    jobs.attrs["collected"] = collected
    return jobs, pairs


def _shares(jobs: pd.DataFrame, pairs: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Share of postings asking for each skill, averaged over roles with fixed ``weights``."""
    n = jobs["weight"].groupby(jobs["role"]).sum()
    hits = pairs.groupby(["role", "skill"])["weight"].sum().unstack().fillna(0.0)
    return hits.div(n, axis=0).reindex(weights.index).fillna(0.0).mul(weights, axis=0).sum()


def skill_trends(jobs: pd.DataFrame, pairs: pd.DataFrame, draws: int = 200, min_share: float = 0.02,
                 seed: int = 0) -> pd.DataFrame:
    """Role-adjusted share in Jan-Jun 2023 and Jan-Jun 2025, with a 95% interval on the change.

    The interval resamples whole companies, because one employer posting 300
    similar jobs is not 300 independent opinions.
    """
    jobs = jobs[jobs["has_skills"]]
    weights = jobs["role"].value_counts(normalize=True)
    rng = np.random.default_rng(seed)
    periods = []
    for lo, hi in (EARLY, LATE):
        j = jobs[jobs["month"].between(lo, hi)][["job_id", "company_id", "role"]]
        p = pairs.merge(j, on="job_id")
        periods.append((j, p, j["company_id"].unique()))

    def share(period, resample: bool) -> pd.Series:
        j, p, companies = period
        if resample:
            times = pd.Series(rng.multinomial(len(companies), np.full(len(companies), 1 / len(companies))), companies)
            j, p = j.assign(weight=j["company_id"].map(times)), p.assign(weight=p["company_id"].map(times))
        else:
            j, p = j.assign(weight=1.0), p.assign(weight=1.0)
        return _shares(j, p, weights)

    early, late = share(periods[0], False), share(periods[1], False)
    out = pd.DataFrame({"share_2023": early, "share_2025": late}).fillna(0.0)
    out = out[out.max(axis=1) >= min_share]
    changes = pd.DataFrame([(share(periods[1], True) - share(periods[0], True)).reindex(out.index).fillna(0.0)
                            for _ in range(draws)])
    out["change_pp"] = (out["share_2025"] - out["share_2023"]) * 100
    out["low_pp"], out["high_pp"] = changes.quantile(0.025) * 100, changes.quantile(0.975) * 100
    out["direction"] = np.select([out["low_pp"] > 0, out["high_pp"] < 0], ["Rising", "Falling"], "No clear change")
    return out.rename_axis("skill").sort_values("change_pp", ascending=False)


def build(folder: Path, out: Path = OUT) -> dict:
    jobs, pairs = load_india(folder)
    jobs["quarter"] = pd.PeriodIndex(jobs["month"], freq="M").asfreq("Q").astype(str)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["quarter", "role", "city"]
    base = jobs.groupby(keys).agg(postings=("job_id", "size"), with_skills=("has_skills", "sum")).reset_index()
    base.to_csv(out / "postings_by_group.csv", index=False)
    common = pairs["skill"].value_counts()
    common = common[common >= 200].index
    counts = (pairs[pairs["skill"].isin(common)].merge(jobs[["job_id", *keys]], on="job_id")
              .groupby([*keys, "skill"]).size().rename("postings").reset_index())
    counts.to_csv(out / "skills_by_group.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    trends = skill_trends(jobs, pairs)
    trends.round(4).to_csv(out / "skill_trends.csv")
    genai = jobs.groupby("quarter")["genai_title"].agg(postings="size", genai_titles="sum")
    genai.to_csv(out / "genai_titles.csv")
    paid = jobs[jobs["salary_year_avg"].notna()]
    pay = paid.groupby("role")["salary_year_avg"].describe()[["count", "25%", "50%", "75%"]]
    pay.columns = ["postings", "p25_usd", "median_usd", "p75_usd"]
    pay[pay["postings"] >= 30].round(0).astype(int).sort_values("median_usd").to_csv(out / "salary_usd.csv")
    meta = {"collected": int(jobs.attrs["collected"]), "after_removing_reposts": len(jobs),
            "with_skills": int(jobs["has_skills"].sum()), "companies": int(jobs["company_id"].nunique()),
            "first_date": jobs["job_posted_date"].min()[:10], "last_date": jobs["job_posted_date"].max()[:10],
            "with_yearly_salary": len(paid)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load(folder: Path = OUT) -> dict:
    """Read the shipped count tables."""
    return {"base": pd.read_csv(folder / "postings_by_group.csv"),
            "skills": pd.read_csv(folder / "skills_by_group.csv.gz"),
            "trends": pd.read_csv(folder / "skill_trends.csv", index_col=0),
            "genai": pd.read_csv(folder / "genai_titles.csv", index_col=0),
            "salary": pd.read_csv(folder / "salary_usd.csv", index_col=0),
            "meta": json.loads((folder / "meta.json").read_text())}


def demand(data: dict, roles: list[str] | None = None, cities: list[str] | None = None,
           since: str = "2024Q3") -> tuple[pd.Series, int]:
    """Share of postings asking for each skill since a quarter, and how many postings that rests on."""
    base, skills = data["base"], data["skills"]
    keep = [f["quarter"] >= since for f in (base, skills)]
    for column, wanted in (("role", roles), ("city", cities)):
        if wanted:
            keep = [k & f[column].isin(wanted) for k, f in zip(keep, (base, skills), strict=True)]
    n = int(base.loc[keep[0], "with_skills"].sum())
    share = skills[keep[1]].groupby("skill")["postings"].sum() / max(n, 1)
    return share.sort_values(ascending=False), n


def learn_next(data: dict, known: list[str], role: str, k: int = 8) -> pd.DataFrame:
    """Skills the person lacks, ordered by how often employers ask for them in the role."""
    share, _ = demand(data, roles=[role])
    known_lower = {s.lower() for s in known}
    table = share[[s for s in share.index if s.lower() not in known_lower]].head(k).rename("share_of_postings").to_frame()
    table["trend"] = data["trends"]["direction"].reindex(table.index).fillna("Too rare to tell")
    return table.rename_axis("skill").reset_index()


def coverage(data: dict, known: list[str], role: str, top: int = 12) -> float:
    """0-100: how much of the role's top skills, weighted by demand, the person already has."""
    share = demand(data, roles=[role])[0].head(top)
    known_lower = {s.lower() for s in known}
    return float(100 * share[[s.lower() in known_lower for s in share.index]].sum() / share.sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", type=Path, required=True, help="folder for the raw files (downloaded if missing)")
    folder = ap.parse_args().download
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if not (folder / name).exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(BASE_URL + name, folder / name)
    print(json.dumps(build(folder), indent=2))


if __name__ == "__main__":
    main()
