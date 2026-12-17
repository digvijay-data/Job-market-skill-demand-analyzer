"""Skill-gap advisor: given a candidate's skills and a target role, score how well
they fit each role and which skills to learn next.

Score for a missing skill s in role r:

    score = 0.60 * demand(s | r) / max_demand(r)        # how often r asks for s
          + 0.25 * clip(growth(s), 0, 200) / 200         # is s getting hotter?
          + 0.15 * clip(premium(s), 0, 20) / 20          # does s pay more?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

W_DEMAND, W_GROWTH, W_PREMIUM = 0.60, 0.25, 0.15


def role_profiles(df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Rows = skills, columns = roles, values = share of that role's postings."""
    return X.groupby(df["role"].values).mean().T


def role_fit(user_skills: list[str], profiles: pd.DataFrame, top_k: int = 12) -> pd.DataFrame:
    """Demand-weighted coverage of each role's top-k skills by the user's skills (0-100)."""
    user = set(user_skills)
    rows = []
    for role in profiles.columns:
        top = profiles[role].sort_values(ascending=False).head(top_k)
        covered = top[top.index.isin(user)]
        rows.append({
            "role": role,
            "fit_score": round(100 * covered.sum() / top.sum(), 1),
            "matched": ", ".join(covered.index),
            "missing_core": ", ".join(top.index[~top.index.isin(user)][:5]),
        })
    return pd.DataFrame(rows).sort_values("fit_score", ascending=False).reset_index(drop=True)


def recommend_skills(user_skills: list[str], role: str, profiles: pd.DataFrame,
                     trends: pd.DataFrame, premiums: pd.DataFrame, k: int = 8,
                     min_demand: float = 0.03) -> pd.DataFrame:
    demand = profiles[role]
    cand = demand[(~demand.index.isin(user_skills)) & (demand >= min_demand)]
    if cand.empty:
        return pd.DataFrame(columns=["skill", "score", "demand_in_role_pct", "growth_pct", "premium_pct", "why"])
    growth = trends["growth_pct"].reindex(cand.index).fillna(0.0)
    prem = premiums["premium_pct"].reindex(cand.index).fillna(0.0)
    score = (W_DEMAND * cand / demand.max()
             + W_GROWTH * np.clip(growth, 0, 200) / 200
             + W_PREMIUM * np.clip(prem, 0, 20) / 20)
    out = pd.DataFrame({
        "skill": cand.index,
        "score": (100 * score).round(1).values,
        "demand_in_role_pct": (100 * cand).round(1).values,
        "growth_pct": growth.round(0).values,
        "premium_pct": prem.round(1).values,
    }).sort_values("score", ascending=False).head(k).reset_index(drop=True)
    out["why"] = out.apply(_reason, axis=1)
    return out


def _reason(r: pd.Series) -> str:
    bits = [f"asked for in {r.demand_in_role_pct:.0f}% of postings"]
    if r.growth_pct >= 25:
        bits.append(f"demand up {r.growth_pct:.0f}% in 2 yrs")
    elif r.growth_pct <= -15:
        bits.append(f"demand down {abs(r.growth_pct):.0f}%")
    if r.premium_pct >= 3:
        bits.append(f"+{r.premium_pct:.0f}% salary premium")
    return "; ".join(bits)
