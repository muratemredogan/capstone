import json
import pandas as pd
from conftest import ROOT, make_synthetic, cfg_for
from dss.cli import main
from dss.config import DatasetConfig
from dss.schema import to_long, CANONICAL


def test_cli_writes_reports(tmp_path, capsys):
    h, j = tmp_path / "r.html", tmp_path / "r.json"
    code = main([f"{ROOT}/examples/water_treatment_SYNTHETIC.csv", f"{ROOT}/configs/water_treatment_example.json",
                 "--html", str(h), "--json", str(j)])
    assert code == 0 and h.exists() and json.loads(j.read_text())["findings"]
    assert "PROBABLE_PROBLEM" in capsys.readouterr().out


def test_cli_unsupported_dataset_returns_2(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1, 2, 3]}).to_csv(p, index=False)
    assert main([str(p), f"{ROOT}/configs/water_treatment_example.json"]) == 2


def test_canonical_long_schema(rng):
    s = make_synthetic(rng, n_lines=2, n_stages=3, n_days=2, shifts=("A",))
    long = to_long(s, cfg_for())
    assert list(long.columns) == CANONICAL and len(long) == len(s)
    assert set(long["group"]) == {"L1", "L2"} and long["unit"].iloc[0] == "ppm"
