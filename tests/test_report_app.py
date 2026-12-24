import json
import pandas as pd
from conftest import ROOT
from dss.config import DatasetConfig
from dss.pipeline import run_analysis
from dss.report import to_html, to_json
from dss.decision import Issue, rank_lexicographic


def _res():
    df = pd.read_csv(f"{ROOT}/examples/water_treatment_SYNTHETIC.csv")
    return run_analysis(df, DatasetConfig.from_json(f"{ROOT}/configs/water_treatment_example.json"))


def test_html_report_contains_explanations_and_priorities():
    pr = rank_lexicographic([Issue("I1", "Walkway", True, 0, 3, 5, 5, 2), Issue("I2", "Crusher", False, 2, 4, 4, 2, 3)])
    h = to_html(_res(), priorities=pr)
    for s in ["Probable problem", "Required human checks", "Data quality", "Prioritised issues", "data:image/png;base64"]:
        assert s in h


def test_json_export_is_valid():
    assert json.loads(to_json(_res()))["dataset"] == "SYNTHETIC water treatment example"


def test_streamlit_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(f"{ROOT}/app.py", default_timeout=90).run()
    assert not at.exception and not at.error
    labels = {m.label: m.value for m in at.metric}
    assert labels["Probable problem"] == "2"
