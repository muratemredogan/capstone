"""Robust outlier screening per group and stage (median / MAD z-score). Outliers are listed, never deleted."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..config import DatasetConfig
from ..findings import Finding
from ..validation import clean_frame


def screen_outliers(df: pd.DataFrame, cfg: DatasetConfig, var: str) -> list:
    d = clean_frame(df, cfg, var)
    zthr = cfg.settings.outlier_z
    cells = list(cfg.group_cols) + [cfg.stage_col]
    out = []
    for key, g in d.groupby(cells):
        x = g[var]
        if len(x) < 10:
            continue
        med = float(x.median()); mad = float(np.median(np.abs(x - med)))
        if mad == 0:
            continue
        z = (x - med) / (1.4826 * mad)
        idx = z.index[np.abs(z) > zthr]
        if len(idx) == 0:
            continue
        key = key if isinstance(key, tuple) else (key,)
        loc = " / ".join(str(k) for k in key)
        runs = [" | ".join(str(g.loc[i, c]) for c in cfg.run_cols) if cfg.run_cols else str(i) for i in idx[:10]]
        out.append(Finding(
            analysis="outlier", variable=var, group=" / ".join(str(k) for k in key[:-1]) or "ALL", location=f"stage {key[-1]}",
            status="INVESTIGATE",
            reason=f"{len(idx)} isolated value(s) with |robust z| > {zthr:g}.",
            data_used=f"{len(x)} values of {var} in cell {loc}",
            method="Robust z-score (x − median) / (1.4826·MAD)",
            indicators={"n_outliers": int(len(idx)), "max_abs_z": round(float(np.abs(z).max()), 2), "runs": runs},
            uncertainty="Isolated points; may be measurement or transcription errors.",
            conditions="Values are kept in the data and only listed for verification.",
            human_checks=["Check the lab and logbook entries for the listed runs."]))
    return out
