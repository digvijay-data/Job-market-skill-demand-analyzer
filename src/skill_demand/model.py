"""Salary prediction model: predicts the salary midpoint (LPA) of a posting from
role, location, company type, experience and the skills it lists.

Validation is *out-of-time*: train on Jan 2024 - Jun 2025, test on Jul - Dec 2025,
which is how the model would be used in practice (pricing future roles).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

CAT_COLS = ["role", "city", "company_type", "work_mode"]
NUM_COLS = ["exp_min", "t_months"]


def build_features(df: pd.DataFrame, X: pd.DataFrame, skills: list[str]) -> pd.DataFrame:
    feats = df[CAT_COLS + ["exp_min"]].copy()
    feats["t_months"] = ((df["month"].dt.year - 2024) * 12 + df["month"].dt.month - 1).astype(float)
    return pd.concat([feats, X[skills].add_prefix("sk_")], axis=1)


@dataclass
class SalaryModel:
    skills: list[str]
    pipe: Pipeline | None = None
    metrics: dict = field(default_factory=dict)

    def _make_pipe(self, kind: str) -> Pipeline:
        sk_cols = [f"sk_{s}" for s in self.skills]
        if kind == "gbm":
            pre = ColumnTransformer([
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS),
            ], remainder="passthrough", verbose_feature_names_out=False)
            n_cat = len(CAT_COLS)
            reg = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30,
                l2_regularization=1.0, categorical_features=list(range(n_cat)), random_state=0,
            )
            return Pipeline([("pre", pre), ("reg", reg)])
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", "passthrough", NUM_COLS + sk_cols),
        ])
        return Pipeline([("pre", pre), ("reg", Ridge(alpha=1.0))])

    def fit_evaluate(self, df: pd.DataFrame, X: pd.DataFrame, split_date: str = "2025-07-01") -> dict:
        mask = df["salary_mid_lpa"].notna()
        d, Xs = df[mask], X[mask]
        F = build_features(d, Xs, self.skills)
        y = np.log(d["salary_mid_lpa"].values)
        train = (d["month"] < split_date).values
        test = ~train

        results = {}
        # baseline: median salary of the role in the training period
        role_median = d[train].groupby("role")["salary_mid_lpa"].median()
        base_pred = d.loc[test, "role"].map(role_median).values
        results["baseline_role_median"] = _scores(d.loc[test, "salary_mid_lpa"].values, base_pred)

        fitted = {}
        for kind in ("ridge", "gbm"):
            pipe = self._make_pipe(kind)
            pipe.fit(F[train], y[train])
            pred = np.exp(pipe.predict(F[test]))
            results[kind] = _scores(d.loc[test, "salary_mid_lpa"].values, pred)
            fitted[kind] = pipe
        best = min(("ridge", "gbm"), key=lambda k: results[k]["MAE_lpa"])
        results["selected_model"] = best
        pi = permutation_importance(fitted[best], F[test], y[test], n_repeats=5, random_state=0,
                                    scoring="neg_mean_absolute_error")
        imp = pd.Series(pi.importances_mean, index=F.columns).sort_values(ascending=False)
        results["feature_importance"] = imp.head(15).round(4).to_dict()
        results["n_train"], results["n_test"] = int(train.sum()), int(test.sum())
        # refit the selected model on all data for use in the app
        self.pipe = self._make_pipe(best).fit(F, y)
        self.metrics = results
        return results

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """``rows`` needs CAT_COLS, exp_min, t_months and sk_* columns (missing skills = 0)."""
        F = rows.copy()
        for s in self.skills:
            F[f"sk_{s}"] = F.get(f"sk_{s}", 0)
        cols = CAT_COLS + ["exp_min", "t_months"] + [f"sk_{s}" for s in self.skills]
        return np.exp(self.pipe.predict(F[cols]))

    def predict_profile(self, role: str, city: str, company_type: str, exp_years: float,
                        skills: list[str], work_mode: str = "Hybrid", t_months: float = 23) -> float:
        row = {"role": role, "city": city, "company_type": company_type, "work_mode": work_mode,
               "exp_min": exp_years, "t_months": t_months}
        row.update({f"sk_{s}": int(s in skills) for s in self.skills})
        return float(self.predict(pd.DataFrame([row]))[0])


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE_lpa": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "MAPE_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 3),
    }
