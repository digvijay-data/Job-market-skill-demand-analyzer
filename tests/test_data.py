import pandas as pd

from skill_demand.generate_data import generate_postings

COLS = ["job_id", "posted_date", "job_title", "company_type", "city", "work_mode",
        "exp_min", "exp_max", "salary_min_lpa", "salary_max_lpa", "description"]


def test_schema_and_determinism():
    a, b = generate_postings(300, seed=1), generate_postings(300, seed=1)
    assert list(a.columns) == COLS
    pd.testing.assert_frame_equal(a, b)
    assert a["job_id"].is_unique


def test_value_ranges():
    df = generate_postings(1000, seed=2)
    assert (df["exp_max"] > df["exp_min"]).all()
    s = df.dropna(subset=["salary_min_lpa"])
    assert (s["salary_max_lpa"] >= s["salary_min_lpa"]).all()
    assert s["salary_min_lpa"].between(1, 150).all()
    assert 0.6 < df["salary_min_lpa"].notna().mean() < 0.85  # some pay is undisclosed


def test_title_normalisation_matches_truth(sample):
    df, _ = sample
    assert (df["role"] == df["true_role"]).mean() > 0.98


def test_extraction_precision_recall(sample):
    df, _ = sample
    tp = fp = fn = 0
    for found, true in zip(df["skills"], df["true_skills"]):
        f, t = set(filter(None, found.split("|"))), set(true.split("|"))
        tp, fp, fn = tp + len(f & t), fp + len(f - t), fn + len(t - f)
    assert tp / (tp + fp) > 0.95
    assert tp / (tp + fn) > 0.97
