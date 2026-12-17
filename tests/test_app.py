from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "data/processed/salary_model.joblib").exists(),
                    reason="run the pipeline first")
def test_dashboard_renders_without_errors():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 5
    assert at.metric[0].value  # postings KPI rendered
