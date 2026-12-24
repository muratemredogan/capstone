import os, sys
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dss.config import DatasetConfig  # noqa: E402


def find_oksut_file():
    cands = [os.environ.get("OKSUT_DATA_DIR", ""), os.path.join(ROOT, "..", "..", ".."), os.path.join(ROOT, "..", "..")]
    for c in cands:
        p = os.path.join(c, "Hat_ve_tank_veriler.xlsx")
        if c and os.path.exists(p):
            return p
    return None


def make_synthetic(rng, n_lines=2, n_stages=8, n_days=30, shifts=("A", "B", "C"), start=1.6, step=-0.2, noise=0.06,
                   anomaly=None, colnames=None):
    """SYNTHETIC data: linear stage profile + run-level and measurement noise; anomaly=(line_idx, stage, delta)."""
    c = colnames or {"date": "Date", "shift": "Shift", "line": "Line", "stage": "Stage", "value": "Au_ppm"}
    rows = []
    for day in pd.date_range("2030-01-01", periods=n_days):
        for sh in shifts:
            for li in range(n_lines):
                base = start + rng.normal(0, noise)
                for st in range(1, n_stages + 1):
                    v = base + step * (st - 1) + rng.normal(0, noise)
                    if anomaly and anomaly[0] == li and anomaly[1] == st:
                        v += anomaly[2]
                    rows.append({c["date"]: day, c["shift"]: sh, c["line"]: f"L{li+1}", c["stage"]: st,
                                 c["value"]: round(max(v, 0.005), 4)})
    return pd.DataFrame(rows)


def cfg_for(c=None, direction="decreasing", valid_range=(0, 20), unit="ppm", **settings):
    c = c or {"date": "Date", "shift": "Shift", "line": "Line", "stage": "Stage", "value": "Au_ppm"}
    return DatasetConfig.from_dict({"stage_col": c["stage"], "group_cols": [c["line"]], "run_cols": [c["date"], c["shift"]],
                                    "variables": {c["value"]: {"unit": unit, "expected_direction": direction,
                                                               "valid_range": list(valid_range), "primary": True}},
                                    "settings": settings})


def flagged(res, status="PROBABLE_PROBLEM", analysis="profile"):
    return sorted((f["group"], f["location"]) for f in res["findings"] if f["status"] == status and f["analysis"] == analysis)


@pytest.fixture
def rng():
    return np.random.default_rng(20261126)
