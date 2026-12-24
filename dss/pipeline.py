"""End-to-end analysis: validate -> data-quality findings -> analyses -> sorted explainable findings."""
from __future__ import annotations
import pandas as pd
from .config import DatasetConfig
from .findings import Finding, SEVERITY
from .validation import validate, UnsupportedDataset, clean_frame
from .schema import stage_sequence
from .analysis.profile import check_profile
from .analysis.spc import spc_on_steps
from .analysis.outliers import screen_outliers
from .analysis.compare import compare_groups


def _dq_findings(rep: dict) -> list:
    out = []
    for iss in rep["issues"]:
        out.append(Finding(
            analysis="validation", variable=iss["variable"], group="all", location="dataset", status="DATA_QUALITY",
            reason=f"{iss['count']} record(s) with issue type '{iss['type']}'.",
            data_used="All rows of the dataset", method="Rule-based validation (types, ranges, duplicates, conflicts)",
            indicators=dict(iss), uncertainty="Deterministic check.",
            conditions="Affected values are excluded from process analyses, not deleted.",
            human_checks=["Correct the source records or confirm the units before re-running."]))
    return out


def profile_means(df: pd.DataFrame, cfg: DatasetConfig, var: str) -> pd.DataFrame:
    d = clean_frame(df, cfg, var)
    seq = stage_sequence(d[cfg.stage_col], cfg)
    grp = cfg.group_cols if cfg.group_cols else None
    m = d.groupby((grp or []) + [cfg.stage_col])[var].mean().reset_index()
    m[cfg.stage_col] = pd.Categorical(m[cfg.stage_col], categories=seq, ordered=True)
    return m.sort_values((grp or []) + [cfg.stage_col])


def run_analysis(df: pd.DataFrame, cfg: DatasetConfig) -> dict:
    rep = validate(df, cfg)
    if not rep["supported"]:
        raise UnsupportedDataset("; ".join(rep["errors"]))
    findings = _dq_findings(rep)
    for var in cfg.profile_variables:
        if var not in df.columns:
            continue
        prof = check_profile(df, cfg, var)
        findings += prof
        if rep["capabilities"].get("spc_on_steps"):
            flagged = {(f.group, f.location) for f in prof if f.status in ("PROBABLE_PROBLEM",) and f.analysis == "profile"}
            findings += spc_on_steps(df, cfg, var, flagged)
    for var in cfg.variables:
        if var in df.columns:
            findings += screen_outliers(df, cfg, var)
    if rep["capabilities"].get("group_comparison") and cfg.primary_variable in df.columns:
        findings += compare_groups(df, cfg, cfg.primary_variable)
    findings.sort(key=lambda f: (SEVERITY.get(f.status, 9), f.analysis, f.variable, f.group, f.location))
    counts = pd.Series([f.status for f in findings]).value_counts().to_dict() if findings else {}
    means = {v: profile_means(df, cfg, v) for v in cfg.profile_variables if v in df.columns}
    return {"dataset": cfg.dataset_name, "validation": rep, "findings": [f.to_dict() for f in findings],
            "counts": counts, "profile_means": means, "config": cfg.to_dict()}


def findings_table(result: dict) -> pd.DataFrame:
    rows = [{"status": f["status"], "analysis": f["analysis"], "variable": f["variable"], "group": f["group"],
             "location": f["location"], "reason": f["reason"]} for f in result["findings"]]
    return pd.DataFrame(rows, columns=["status", "analysis", "variable", "group", "location", "reason"])
