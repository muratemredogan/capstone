"""Canonical long schema: one row per (group, run, stage, variable) measurement."""
from __future__ import annotations
import pandas as pd
from .config import DatasetConfig

CANONICAL = ["group", "run_id", "stage", "variable", "value", "unit"]


def group_label(row_vals) -> str:
    vals = row_vals if isinstance(row_vals, tuple) else (row_vals,)
    return " / ".join(str(v) for v in vals)


def to_long(df: pd.DataFrame, cfg: DatasetConfig) -> pd.DataFrame:
    """Return the dataset in canonical long format. Values are coerced to numbers (invalid -> NaN)."""
    d = df.copy()
    d["group"] = d[cfg.group_cols].astype(str).agg(" / ".join, axis=1) if cfg.group_cols else "ALL"
    d["run_id"] = d[cfg.run_cols].astype(str).agg(" | ".join, axis=1) if cfg.run_cols else "run-1"
    d["stage"] = d[cfg.stage_col]
    var_cols = [v for v in cfg.variables if v in d.columns]
    long = d.melt(id_vars=["group", "run_id", "stage"], value_vars=var_cols, var_name="variable", value_name="value")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long["unit"] = long["variable"].map({k: v.unit for k, v in cfg.variables.items()})
    return long[CANONICAL]


def stage_sequence(stages, cfg: DatasetConfig) -> list:
    if cfg.stage_order:
        return list(cfg.stage_order)
    st = pd.Series(stages).dropna().unique().tolist()
    try:
        return sorted(st, key=lambda x: float(x))
    except (TypeError, ValueError):
        return sorted(st, key=str)
