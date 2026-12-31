from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120).run()


def test_real_market_page_renders():
    at = _app()
    assert not at.exception
    assert [t.label for t in at.tabs][0] == "In demand now"
    assert at.dataframe[0].value["Learn next"].iloc[0] not in ("Python", "SQL", "Excel")


@pytest.mark.skipif(not (ROOT / "data/processed/salary_model.joblib").exists(),
                    reason="run the pipeline first")
def test_simulated_market_page_renders():
    at = _app()
    at.sidebar.radio[0].set_value("Simulated market").run()
    assert not at.exception
    assert len(at.tabs) == 5
    assert at.metric[0].value  # postings KPI rendered
