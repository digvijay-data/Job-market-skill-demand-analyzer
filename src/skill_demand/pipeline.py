"""End-to-end pipeline: raw CSV -> processed data, analysis tables, model, figures.

    python -m skill_demand.pipeline            # uses data/raw/job_postings.csv
    python -m skill_demand.pipeline --regen    # regenerate the synthetic data first
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import analysis, viz
from .generate_data import SKILL_PREMIUM, generate_postings
from .model import SalaryModel
from .preprocess import preprocess, skill_matrix
from .recommender import role_profiles
from .skills import SKILLS

ROOT = Path(__file__).resolve().parents[2]


def run(raw_path: Path, out_dir: Path, fig_dir: Path, regen: bool = False, verbose: bool = True) -> dict:
    if regen or not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        generate_postings().to_csv(raw_path, index=False)
    raw = pd.read_csv(raw_path)
    df = preprocess(raw)
    X = skill_matrix(df)
    X = X.loc[:, X.sum() > 0]
    out_dir.mkdir(parents=True, exist_ok=True)

    demand = analysis.skill_demand(X)
    trends = analysis.skill_trends(df, X)
    prem = analysis.salary_premium(df, X)
    profiles = role_profiles(df, X)
    pairs = analysis.top_pairs(X)
    by_role = analysis.salary_summary(df, "role")
    by_city = analysis.salary_summary(df, "city")
    ms = analysis.monthly_share(df, X)

    df.to_csv(out_dir / "postings_clean.csv", index=False)
    demand.to_csv(out_dir / "skill_demand.csv")
    trends.round(3).to_csv(out_dir / "skill_trends.csv")
    prem.round(3).to_csv(out_dir / "salary_premium.csv")
    profiles.round(4).to_csv(out_dir / "role_profiles.csv")
    pairs.round(4).to_csv(out_dir / "skill_pairs.csv", index=False)
    by_role.round(2).to_csv(out_dir / "salary_by_role.csv")
    by_city.round(2).to_csv(out_dir / "salary_by_city.csv")
    ms.round(4).to_csv(out_dir / "monthly_skill_share.csv")

    model_skills = [s for s in X.columns if X[s].sum() >= 50]
    model = SalaryModel(skills=model_skills)
    metrics = model.fit_evaluate(df, X)
    joblib.dump(model, out_dir / "salary_model.joblib")

    # how well does the regression recover the premiums baked into the simulation?
    truth = pd.Series(SKILL_PREMIUM).reindex(prem.index).fillna(0.0)
    est = np.log1p(prem["premium_pct"] / 100)
    recovery = float(pd.concat([truth, est], axis=1).corr().iloc[0, 1])

    summary = {
        "n_postings": int(len(df)),
        "date_range": [str(df["posted_date"].min().date()), str(df["posted_date"].max().date())],
        "salary_disclosed_pct": round(100 * df["salary_disclosed"].mean(), 1),
        "avg_skills_per_posting": round(float(df["n_skills"].mean()), 2),
        "title_normalisation_other_pct": round(100 * (df["role"] == "Other").mean(), 2),
        "hedonic_r2": round(prem.attrs["r2"], 3),
        "premium_recovery_corr": round(recovery, 3),
        "salary_model": metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))

    viz.top_skills(demand, fig_dir / "top_skills.png")
    viz.trend_lines(ms, ["Generative AI", "LLMs", "RAG", "LangChain"], fig_dir / "genai_trend.png",
                    "The GenAI wave: share of all tech postings asking for GenAI skills")
    viz.trend_lines(ms, ["Databricks", "Snowflake", "dbt", "Hadoop"], fig_dir / "data_stack_trend.png",
                    "Modern data stack is replacing Hadoop")
    viz.premium_bars(prem, fig_dir / "salary_premium.png")
    viz.role_heatmap(profiles, fig_dir / "role_skill_heatmap.png")
    viz.salary_by_group(by_role, fig_dir / "salary_by_role.png", "Salary by role (LPA)")
    viz.salary_by_group(by_city, fig_dir / "salary_by_city.png", "Salary by city (LPA)")
    viz.growth_scatter(trends, fig_dir / "demand_vs_growth.png")

    if verbose:
        print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/job_postings.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--figs", type=Path, default=ROOT / "reports/figures")
    ap.add_argument("--regen", action="store_true")
    a = ap.parse_args()
    run(a.raw, a.out, a.figs, a.regen)


if __name__ == "__main__":
    main()
