from skill_demand import analysis
from skill_demand.model import SalaryModel
from skill_demand.recommender import recommend_skills, role_fit, role_profiles


def test_salary_model_beats_baseline(sample):
    df, X = sample
    skills = [s for s in X.columns if X[s].sum() >= 30]
    m = SalaryModel(skills=skills)
    r = m.fit_evaluate(df, X)
    best = r[r["selected_model"]]
    assert best["R2"] > 0.7
    assert best["MAE_lpa"] < r["baseline_role_median"]["MAE_lpa"]
    junior = m.predict_profile("Data Analyst", "Bengaluru", "Startup", 1, ["SQL", "Excel"])
    senior = m.predict_profile("Data Analyst", "Bengaluru", "Startup", 8, ["SQL", "Excel"])
    assert 2 < junior < senior < 60


def test_role_fit_and_recommendations(sample):
    df, X = sample
    prof = role_profiles(df, X)
    fit = role_fit(["Python", "LLMs", "Generative AI", "RAG", "LangChain"], prof)
    assert fit.iloc[0]["role"] == "GenAI Engineer"
    assert fit["fit_score"].between(0, 100).all()

    trends = analysis.skill_trends(df, X)
    prem = analysis.salary_premium(df, X, min_count=60)
    mine = ["Python", "SQL", "Excel"]
    recs = recommend_skills(mine, "Data Scientist", prof, trends, prem, k=5)
    assert len(recs) == 5
    assert not set(recs["skill"]) & set(mine)
    assert "Machine Learning" in set(recs["skill"])
    assert recs["score"].is_monotonic_decreasing
