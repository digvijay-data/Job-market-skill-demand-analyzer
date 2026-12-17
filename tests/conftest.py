import pytest

from skill_demand.generate_data import generate_postings
from skill_demand.preprocess import preprocess, skill_matrix


@pytest.fixture(scope="session")
def sample():
    raw = generate_postings(n=2500, seed=123, include_truth=True)
    df = preprocess(raw)
    X = skill_matrix(df)
    return df, X.loc[:, X.sum() > 0]
