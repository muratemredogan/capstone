"""Golden test: the pipeline must reproduce the verified case evidence of the Ludi simulation data exactly."""
import pandas as pd
import pytest
from conftest import find_oksut_file, flagged, ROOT
from dss.config import DatasetConfig
from dss.pipeline import run_analysis

PATH = find_oksut_file()
pytestmark = pytest.mark.skipif(PATH is None, reason="Simulation data file not found (set OKSUT_DATA_DIR)")


@pytest.fixture(scope="module")
def res():
    df = pd.read_excel(PATH, sheet_name="CIL_Tank_Survey")
    return run_analysis(df, DatasetConfig.from_json(f"{ROOT}/configs/oksut_tank_survey.json"))


def test_only_line2_tank5_is_flagged(res):
    assert flagged(res) == [("Hat-2", "4→5")]


def test_flagged_indicators_match_evidence(res):
    f = next(f for f in res["findings"] if f["analysis"] == "profile" and f["status"] == "PROBABLE_PROBLEM")
    ind = f["indicators"]
    assert ind["mean_from"] == pytest.approx(1.0234, abs=1e-4)
    assert ind["mean_to"] == pytest.approx(1.39, abs=1e-4)
    assert ind["paired_runs"] == 105 and ind["share_runs_against_expectation"] == 1.0


def test_spc_reference_limits_match_evidence(res):
    s = next(f for f in res["findings"] if f["analysis"] == "spc")
    assert s["indicators"]["ucl"] == pytest.approx(0.0565, abs=1e-4)
    assert s["indicators"]["lcl"] == pytest.approx(-0.4429, abs=1e-4)
    assert s["indicators"]["share_outside_reference"] == 1.0 and s["indicators"]["imr_points_out"] == 0


def test_four_isolated_outliers_and_no_outlet_difference(res):
    assert sum(f["indicators"]["n_outliers"] for f in res["findings"] if f["analysis"] == "outlier") == 4
    g = next(f for f in res["findings"] if f["analysis"] == "group_comparison")
    assert g["status"] == "NORMAL" and g["indicators"]["p_value"] == pytest.approx(0.806, abs=1e-3)


def test_no_data_quality_issues(res):
    assert not any(f["status"] == "DATA_QUALITY" for f in res["findings"])
