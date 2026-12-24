"""Data validation and capability detection."""
from __future__ import annotations
import pandas as pd
from .config import DatasetConfig


class UnsupportedDataset(Exception):
    """Raised when the dataset cannot support the requested analysis (controlled error, no guessing)."""


def validate(df: pd.DataFrame, cfg: DatasetConfig) -> dict:
    rep = {"supported": True, "errors": [], "warnings": [], "n_rows": int(len(df)), "issues": [], "capabilities": {}}
    needed = [cfg.stage_col] + list(cfg.group_cols) + list(cfg.run_cols)
    missing = [c for c in needed if c not in df.columns]
    missing_vars = [v for v in cfg.variables if v not in df.columns]
    if missing:
        rep["supported"] = False
        rep["errors"].append(f"Required column(s) missing: {missing}. Check the column mapping in the configuration.")
    if missing_vars:
        rep["errors"].append(f"Configured variable(s) missing: {missing_vars}. Check the column mapping in the configuration.")
        if len(missing_vars) == len(cfg.variables):
            rep["supported"] = False
    if not rep["supported"]:
        return rep
    n_stages = int(df[cfg.stage_col].nunique())
    key = list(cfg.group_cols) + list(cfg.run_cols) + [cfg.stage_col]
    for var, spec in cfg.variables.items():
        if var not in df.columns:
            continue
        vals = pd.to_numeric(df[var], errors="coerce")
        n_nonnum = int(vals.isna().sum() - df[var].isna().sum())
        n_nan = int(df[var].isna().sum())
        if n_nonnum:
            rep["warnings"].append(f"{var}: {n_nonnum} non-numeric value(s) treated as missing.")
            rep["issues"].append({"variable": var, "type": "non_numeric", "count": n_nonnum})
        if n_nan:
            rep["warnings"].append(f"{var}: {n_nan} missing value(s) excluded from analysis (reported, not deleted).")
            rep["issues"].append({"variable": var, "type": "missing", "count": n_nan})
        if spec.valid_range:
            lo, hi = spec.valid_range
            out = int(((vals < lo) | (vals > hi)).sum())
            if out:
                rep["warnings"].append(f"{var}: {out} value(s) outside the plausible range [{lo}, {hi}] {spec.unit} "
                                       f"(possible unit or measurement error).")
                rep["issues"].append({"variable": var, "type": "out_of_range", "count": out})
        dup = df.duplicated(subset=key, keep=False)
        if dup.any():
            sub = df.loc[dup, key].copy(); sub["_v"] = vals[dup]
            conflicts = int((sub.groupby(key)["_v"].nunique() > 1).sum())
            if conflicts:
                rep["warnings"].append(f"{var}: {conflicts} key(s) with contradictory duplicate measurements (excluded).")
                rep["issues"].append({"variable": var, "type": "conflicting_duplicates", "count": conflicts})
    n_dup = int(df.duplicated(subset=key, keep="first").sum())
    if n_dup:
        rep["warnings"].append(f"{n_dup} duplicate key row(s) found (identical duplicates are de-duplicated).")
        rep["issues"].append({"variable": "*", "type": "duplicate_rows", "count": n_dup})
    groups = df.groupby(cfg.group_cols).ngroups if cfg.group_cols else 1
    runs = df.groupby(cfg.run_cols).ngroups if cfg.run_cols else 1
    rep["capabilities"] = {
        "profile_check": n_stages >= 2 and bool(cfg.profile_variables),
        "paired_steps": bool(cfg.run_cols),
        "spc_on_steps": bool(cfg.run_cols) and runs >= cfg.settings.min_runs,
        "group_comparison": groups >= 2 and cfg.primary_variable is not None,
        "outlier_screening": True,
    }
    if n_stages < 2:
        rep["supported"] = False
        rep["errors"].append("At least two stages are required; stage-profile analysis is not supported.")
    if not cfg.run_cols:
        rep["warnings"].append("No run columns configured: paired-step statistics are not available (mean profile only).")
    return rep


def clean_frame(df: pd.DataFrame, cfg: DatasetConfig, var: str) -> pd.DataFrame:
    """Numeric, in-range, conflict-free, de-duplicated rows for one variable."""
    key = list(cfg.group_cols) + list(cfg.run_cols) + [cfg.stage_col]
    d = df[key + [var]].copy()
    d[var] = pd.to_numeric(d[var], errors="coerce")
    spec = cfg.variables[var]
    if spec.valid_range:
        lo, hi = spec.valid_range
        d = d[(d[var] >= lo) & (d[var] <= hi)]
    d = d.dropna(subset=[var])
    conflict = d.groupby(key)[var].transform("nunique") > 1
    return d[~conflict].drop_duplicates(subset=key)
