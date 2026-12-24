"""Statistical process control on paired step series.

Two views are provided for each profile transition:
* reference limits: mean ± k·sigma of steps from a healthy reference (a configured reference group,
  otherwise the pooled steps of all other groups for the same variable);
* an individuals and moving-range (I-MR) chart of the transition's own step series (stability check).
A transition can be stable on its own I-MR chart and still lie outside the reference limits
("stable but wrong"), which indicates a persistent special cause rather than random variation.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..config import DatasetConfig
from ..findings import Finding
from .profile import paired_steps


def imr_limits(x: pd.Series) -> dict:
    x = pd.Series(x).dropna()
    mr = x.diff().abs().dropna()
    center, mrbar = float(x.mean()), float(mr.mean()) if len(mr) else np.nan
    ucl, lcl = center + 2.66 * mrbar, center - 2.66 * mrbar
    return {"center": center, "ucl": ucl, "lcl": lcl, "n_out": int(((x > ucl) | (x < lcl)).sum())}


def spc_on_steps(df: pd.DataFrame, cfg: DatasetConfig, var: str, flagged: set) -> list:
    """Return SPC findings for transitions in `flagged` ((group, transition) pairs)."""
    steps = paired_steps(df, cfg, var)
    k = cfg.settings.k_sigma
    out = []
    for s in steps:
        trans = f"{s['from']}→{s['to']}"
        if (s["group"], trans) not in flagged:
            continue
        if cfg.reference_group:
            ref = [r["diff"] for r in steps if r["group"] == cfg.reference_group and r["group"] != s["group"]]
            ref_label = f"reference group {cfg.reference_group}"
        else:
            ref = [r["diff"] for r in steps if r["group"] != s["group"]]
            ref_label = "steps of the other groups"
        if not ref:
            continue
        pooled = pd.concat(ref)
        mu, sd = float(pooled.mean()), float(pooled.std(ddof=1))
        ucl, lcl = mu + k * sd, mu - k * sd
        x = s["diff"]
        share_out = float(((x > ucl) | (x < lcl)).mean())
        imr = imr_limits(x)
        stable = imr["n_out"] == 0
        status = "PROBABLE_PROBLEM" if share_out >= cfg.settings.persistent_share else ("INVESTIGATE" if share_out > 0.05 else "NORMAL")
        out.append(Finding(
            analysis="spc", variable=var, group=s["group"], location=trans, status=status,
            reason=(f"{share_out*100:.0f}% of the step values lie outside the reference limits "
                    f"[{lcl:.4f}, {ucl:.4f}] derived from {ref_label}; the step series is "
                    f"{'stable' if stable else 'not stable'} on its own I-MR chart."),
            data_used=f"{len(x)} paired steps of {var}; reference n = {len(pooled)}",
            method=f"Reference limits mean ± {k:g}σ; I-MR chart (x̄ ± 2.66·MR̄)",
            indicators={"ref_mean": round(mu, 4), "ref_sd": round(sd, 4), "ucl": round(ucl, 4), "lcl": round(lcl, 4),
                        "share_outside_reference": round(share_out, 3), "imr_center": round(imr["center"], 4),
                        "imr_ucl": round(imr["ucl"], 4), "imr_lcl": round(imr["lcl"], 4), "imr_points_out": imr["n_out"]},
            uncertainty="Depends on the assumption that the reference is healthy.",
            conditions="Interpretive aid; does not replace field verification.",
            human_checks=["Confirm that the reference group operated normally in the same period."]))
    return out
