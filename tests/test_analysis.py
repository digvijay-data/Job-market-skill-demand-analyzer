import numpy as np

from skill_demand import analysis
from skill_demand.generate_data import SKILL_PREMIUM


def test_demand_is_a_share(sample):
    _, X = sample
    d = analysis.skill_demand(X)
    assert d.between(0, 1).all()
    assert d.index[0] in {"SQL", "Python"}
    assert d.is_monotonic_decreasing


def test_genai_is_rising_hadoop_falling(sample):
    df, X = sample
    t = analysis.skill_trends(df, X)
    assert t.loc["Generative AI", "change_pp"] > 5
    assert t.loc["Hadoop", "growth_pct"] < 0
    assert set(t["segment"]) <= {"Hot", "Emerging", "Established", "Declining", "Niche"}


def test_premium_recovers_simulated_effects(sample):
    df, X = sample
    p = analysis.salary_premium(df, X, min_count=60)
    assert p.attrs["r2"] > 0.8
    truth = np.array([SKILL_PREMIUM.get(s, 0.0) for s in p.index])
    est = np.log1p(p["premium_pct"].values / 100)
    assert np.corrcoef(truth, est)[0, 1] > 0.8
    assert p.loc["Excel", "premium_pct"] < 0 < p.loc["Kubernetes", "premium_pct"]


def test_lift_symmetric(sample):
    _, X = sample
    L = analysis.cooccurrence_lift(X, top_n=10)
    assert np.allclose(L.values, L.values.T, equal_nan=True)
    pairs = analysis.top_pairs(X, k=5)
    assert (pairs["lift"] >= 1).all()
