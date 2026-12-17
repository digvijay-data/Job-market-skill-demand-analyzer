"""Core analytics: demand, trends, salary premiums and skill co-occurrence."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .skills import CATEGORIES


def skill_demand(X: pd.DataFrame, groups: pd.Series | None = None) -> pd.DataFrame | pd.Series:
    """Share of postings mentioning each skill (overall, or per group as columns)."""
    if groups is None:
        return X.mean().sort_values(ascending=False).rename("share")
    return X.groupby(groups.values).mean().T


def monthly_share(df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Rows = month, columns = skill, values = share of that month's postings."""
    return X.groupby(df["month"].values).mean().sort_index()


def skill_trends(df: pd.DataFrame, X: pd.DataFrame, window: int = 6, min_share: float = 0.01) -> pd.DataFrame:
    """Compare the first and last ``window`` months and fit a linear slope.

    Returns a table with early/late share, change in percentage points,
    relative growth, slope (pp per month) and a demand/growth quadrant label.
    """
    ms = monthly_share(df, X)
    early, late = ms.iloc[:window].mean(), ms.iloc[-window:].mean()
    t = np.arange(len(ms))
    slope = pd.Series(np.polyfit(t, ms.values, 1)[0], index=ms.columns) * 100
    out = pd.DataFrame({
        "category": [CATEGORIES.get(s, "Other") for s in ms.columns],
        "overall_share": X.mean(),
        "early_share": early,
        "late_share": late,
        "change_pp": (late - early) * 100,
        "growth_pct": (late / early.replace(0, np.nan) - 1) * 100,
        "slope_pp_per_month": slope,
    })
    out = out[out["overall_share"] >= min_share]
    med_share = out["overall_share"].median()
    def quadrant(r):
        hi_demand = r.overall_share >= med_share
        growing = r.growth_pct > 15
        declining = r.growth_pct < -10
        if growing and hi_demand:
            return "Hot"
        if growing:
            return "Emerging"
        if declining:
            return "Declining"
        return "Established" if hi_demand else "Niche"
    out["segment"] = out.apply(quadrant, axis=1)
    return out.sort_values("growth_pct", ascending=False)


def _design(df: pd.DataFrame, X: pd.DataFrame, skills: list[str]) -> pd.DataFrame:
    controls = pd.get_dummies(df[["role", "city", "company_type"]], drop_first=True, dtype=float)
    controls["exp"] = df["exp_min"].astype(float)
    controls["exp_sq"] = controls["exp"] ** 2
    controls["t_years"] = (df["month"] - df["month"].min()).dt.days / 365.25
    return pd.concat([controls, X[skills].astype(float)], axis=1)


def salary_premium(df: pd.DataFrame, X: pd.DataFrame, min_count: int = 80) -> pd.DataFrame:
    """Hedonic wage regression: log(salary) ~ role + city + company + experience + skills.

    The coefficient on each skill dummy is the salary premium for listing that
    skill *holding role, city, company type and experience constant*. Fitted
    with OLS; returns premium % with a 95% confidence interval.
    """
    mask = df["salary_mid_lpa"].notna()
    d, Xs = df[mask], X[mask]
    skills = [s for s in Xs.columns if Xs[s].sum() >= min_count]
    D = _design(d, Xs, skills)
    A = np.column_stack([np.ones(len(D)), D.values])
    y = np.log(d["salary_mid_lpa"].values)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = len(y) - A.shape[1]
    sigma2 = resid @ resid / dof
    cov = sigma2 * np.linalg.pinv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    names = ["intercept"] + list(D.columns)
    coefs = pd.DataFrame({"coef": beta, "se": se}, index=names).loc[skills]
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    out = pd.DataFrame({
        "category": [CATEGORIES.get(s, "Other") for s in skills],
        "n_postings": Xs[skills].sum().values,
        "premium_pct": (np.exp(coefs["coef"]) - 1) * 100,
        "ci_low_pct": (np.exp(coefs["coef"] - 1.96 * coefs["se"]) - 1) * 100,
        "ci_high_pct": (np.exp(coefs["coef"] + 1.96 * coefs["se"]) - 1) * 100,
    }, index=skills)
    out["significant"] = (out["ci_low_pct"] > 0) | (out["ci_high_pct"] < 0)
    out.attrs["r2"] = float(r2)
    return out.sort_values("premium_pct", ascending=False)


def cooccurrence_lift(X: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Lift = P(a and b) / (P(a) P(b)) for the ``top_n`` most demanded skills.
    Lift > 1 means the two skills are asked for together more than by chance."""
    top = X.mean().sort_values(ascending=False).index[:top_n]
    M = X[top].values.astype(float)
    p = M.mean(axis=0)
    joint = (M.T @ M) / len(M)
    lift = joint / np.outer(p, p)
    np.fill_diagonal(lift, np.nan)
    return pd.DataFrame(lift, index=top, columns=top)


def top_pairs(X: pd.DataFrame, top_n: int = 30, k: int = 15, min_support: float = 0.02) -> pd.DataFrame:
    top = X.mean().sort_values(ascending=False).index[:top_n]
    M = X[top].values.astype(float)
    p = M.mean(axis=0)
    joint = (M.T @ M) / len(M)
    rows = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            if joint[i, j] >= min_support:
                rows.append((top[i], top[j], joint[i, j], joint[i, j] / (p[i] * p[j])))
    return (pd.DataFrame(rows, columns=["skill_a", "skill_b", "support", "lift"])
            .sort_values("lift", ascending=False).head(k).reset_index(drop=True))


def salary_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    d = df[df["salary_mid_lpa"].notna()]
    g = d.groupby(by)["salary_mid_lpa"]
    return pd.DataFrame({
        "postings": df.groupby(by).size(),
        "median_lpa": g.median(),
        "p25_lpa": g.quantile(0.25),
        "p75_lpa": g.quantile(0.75),
    }).sort_values("median_lpa", ascending=False)
