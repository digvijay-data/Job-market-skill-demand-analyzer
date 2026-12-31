import pandas as pd
import pytest

from skill_demand import real_data


@pytest.fixture(scope="module")
def data():
    return real_data.load()


def make_market(per_period):
    """(role, asks_for_ml, count) per period, one company per posting."""
    jobs, pairs, job_id = [], [], 0
    for month, groups in per_period.items():
        for role, has_ml, count in groups:
            for _ in range(count):
                job_id += 1
                jobs.append({"job_id": job_id, "company_id": job_id, "role": role, "month": month, "has_skills": True})
                pairs.append({"job_id": job_id, "skill": "Base"})
                if has_ml:
                    pairs.append({"job_id": job_id, "skill": "ML"})
    return pd.DataFrame(jobs), pd.DataFrame(pairs)


def test_a_change_in_role_mix_is_not_a_trend():
    # Every scientist job asks for ML and no engineer job does, in both periods. Only the mix moves.
    jobs, pairs = make_market({"2023-02": [("Scientist", True, 80), ("Engineer", False, 20)],
                               "2025-02": [("Scientist", True, 20), ("Engineer", False, 80)]})
    t = real_data.skill_trends(jobs, pairs, draws=20)
    assert t.loc["ML", "change_pp"] == pytest.approx(0)


def test_a_real_change_is_found():
    jobs, pairs = make_market({"2023-02": [("Engineer", True, 20), ("Engineer", False, 180)],
                               "2025-02": [("Engineer", True, 100), ("Engineer", False, 100)]})
    t = real_data.skill_trends(jobs, pairs, draws=50)
    assert t.loc["ML", "direction"] == "Rising"
    assert t.loc["ML", "change_pp"] == pytest.approx(40)


def test_shares_are_valid_and_filters_work(data):
    everything, n = real_data.demand(data)
    engineers, n_eng = real_data.demand(data, roles=["Data Engineer"])
    assert everything.between(0, 1).all() and 0 < n_eng < n
    assert engineers["Spark"] > everything["Spark"]


def test_advice_skips_known_skills(data):
    advice = real_data.learn_next(data, ["sql", "Python"], "Data Analyst")
    assert not {"SQL", "Python"} & set(advice["skill"])
    assert real_data.coverage(data, ["SQL", "Python"], "Data Analyst") > real_data.coverage(data, [], "Data Analyst")


@pytest.mark.parametrize("place, city", [("Gurugram, Haryana, India", "Delhi NCR"), ("Navi Mumbai, India", "Mumbai"),
                                         ("Anywhere", "Remote"), ("India", "Other or not stated")])
def test_city_names(place, city):
    assert real_data._city(place) == city
