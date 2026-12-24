"""Scenario tests on labelled SYNTHETIC data (they verify software behaviour, not plant performance)."""
import numpy as np
import pandas as pd
import pytest
from conftest import make_synthetic, cfg_for, flagged, ROOT
from dss.config import DatasetConfig
from dss.pipeline import run_analysis
from dss.validation import UnsupportedDataset


def test_t2_other_structure_and_column_names(rng):
    cn = {"date": "Gun", "shift": "Ekip", "line": "Unite", "stage": "Asama", "value": "Konsantrasyon"}
    s = make_synthetic(rng, n_lines=3, n_stages=6, anomaly=(1, 4, 0.45), colnames=cn)
    assert flagged(run_analysis(s, cfg_for(cn))) == [("L2", "3→4")]


def test_t3_missing_values_reported_anomaly_found(rng):
    s = make_synthetic(rng, anomaly=(0, 5, 0.4))
    s.loc[rng.choice(len(s), size=int(0.05 * len(s)), replace=False), "Au_ppm"] = np.nan
    r = run_analysis(s, cfg_for())
    assert flagged(r) == [("L1", "4→5")]
    assert any(i["type"] == "missing" for i in r["validation"]["issues"])


def test_t4_identical_duplicates_no_false_alarm(rng):
    s = make_synthetic(rng); s = pd.concat([s, s.sample(40, random_state=1)], ignore_index=True)
    r = run_analysis(s, cfg_for())
    assert flagged(r) == [] and any(i["type"] == "duplicate_rows" for i in r["validation"]["issues"])


def test_t5_unit_error_is_data_quality_not_process_alarm(rng):
    s = make_synthetic(rng); s.loc[s.sample(15, random_state=2).index, "Au_ppm"] *= 1000
    r = run_analysis(s, cfg_for())
    assert flagged(r) == []
    assert any(f["status"] == "DATA_QUALITY" and f["indicators"]["type"] == "out_of_range" and f["indicators"]["count"] == 15
               for f in r["findings"])


def test_t6_single_spike_is_not_persistent(rng):
    s = make_synthetic(rng); i = s[(s.Line == "L2") & (s.Stage == 3)].index[5]; s.loc[i, "Au_ppm"] += 0.9
    assert flagged(run_analysis(s, cfg_for())) == []


def test_t7_insufficient_sample_no_recommendation(rng):
    s = make_synthetic(rng, n_days=1, shifts=("A",), anomaly=(0, 5, 0.4))
    st = {f["status"] for f in run_analysis(s, cfg_for(min_runs=20))["findings"] if f["analysis"] == "profile"}
    assert st == {"INSUFFICIENT_DATA"}


def test_t8_contradictory_measurements_excluded(rng):
    s = make_synthetic(rng); dup = s.sample(10, random_state=3).copy(); dup["Au_ppm"] += 0.5
    r = run_analysis(pd.concat([s, dup], ignore_index=True), cfg_for())
    assert flagged(r) == []
    assert any(i["type"] == "conflicting_duplicates" and i["count"] == 10 for i in r["validation"]["issues"])


def test_t9_missing_stage_column_controlled_error(rng):
    with pytest.raises(UnsupportedDataset, match="Stage"):
        run_analysis(make_synthetic(rng).drop(columns=["Stage"]), cfg_for())


def test_t10_missing_variable_controlled_error(rng):
    with pytest.raises(UnsupportedDataset, match="Au_ppm"):
        run_analysis(make_synthetic(rng).rename(columns={"Au_ppm": "Cu_ppm"}), cfg_for())


def test_t11_increasing_direction_from_config(rng):
    s = make_synthetic(rng, start=300, step=55, noise=15, anomaly=(0, 6, -150))
    r = run_analysis(s, cfg_for(direction="increasing", valid_range=(0, 5000), unit="g/t"))
    assert flagged(r) == [("L1", "5→6")]


def test_t12_new_domain_water_treatment_csv():
    df = pd.read_csv(f"{ROOT}/examples/water_treatment_SYNTHETIC.csv")
    r = run_analysis(df, DatasetConfig.from_json(f"{ROOT}/configs/water_treatment_example.json"))
    assert flagged(r) == [("C", "3→4")]


def test_t13_weak_stage_is_reported_for_investigation(rng):
    # stage 5 of L2 performs almost no change (step attenuated to ~0) -> weak stage, not a reversal
    s = make_synthetic(rng, n_stages=8, anomaly=None)
    m = (s.Line == "L2") & (s.Stage >= 5)
    s.loc[m, "Au_ppm"] = s.loc[m, "Au_ppm"] + 0.2      # removes the 4->5 drop for L2 only
    r = run_analysis(s, cfg_for())
    weak = [(f["group"], f["location"]) for f in r["findings"] if f["analysis"] == "weak_stage"]
    assert weak == [("L2", "4→5")] and flagged(r) == []


def test_t14_no_run_columns_gives_warning_and_mean_profile(rng):
    s = make_synthetic(rng)
    cfg = cfg_for(); cfg.run_cols = []
    r = run_analysis(s.groupby(["Line", "Stage"], as_index=False)["Au_ppm"].mean(), cfg)
    assert any("No run columns" in w for w in r["validation"]["warnings"])
    assert {f["status"] for f in r["findings"] if f["analysis"] == "profile"} == {"INSUFFICIENT_DATA"}
