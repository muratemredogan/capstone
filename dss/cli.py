"""Command-line interface: python -m dss.cli DATA CONFIG [--sheet NAME] [--html OUT] [--json OUT]."""
from __future__ import annotations
import argparse, sys
import pandas as pd
from .config import DatasetConfig
from .pipeline import run_analysis, findings_table
from .validation import UnsupportedDataset
from .report import to_html, to_json


def load_table(path: str, sheet=None) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
    return pd.read_csv(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Configurable, explainable process-monitoring decision support")
    ap.add_argument("data"); ap.add_argument("config")
    ap.add_argument("--sheet", default=None); ap.add_argument("--html", default=None); ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg = DatasetConfig.from_json(a.config)
    try:
        res = run_analysis(load_table(a.data, a.sheet), cfg)
    except UnsupportedDataset as exc:
        print("UNSUPPORTED DATASET:", exc); return 2
    tab = findings_table(res)
    print(tab[tab.status != "NORMAL"].to_string(index=False) if (tab.status != "NORMAL").any() else "No findings need attention.")
    if a.html:
        open(a.html, "w", encoding="utf-8").write(to_html(res)); print("HTML report:", a.html)
    if a.json:
        open(a.json, "w", encoding="utf-8").write(to_json(res)); print("JSON export:", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
