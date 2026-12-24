"""Stage-profile check on paired within-run steps (direction is configured, never hard-coded)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from ..config import DatasetConfig
from ..findings import Finding, SAFETY_NOTE
from ..schema import stage_sequence, group_label
from ..validation import clean_frame


def paired_steps(df: pd.DataFrame, cfg: DatasetConfig, var: str):
    """Return list of dicts: group, from, to, diff (Series indexed by run), means of both stages."""
    d = clean_frame(df, cfg, var)
    seq = stage_sequence(d[cfg.stage_col], cfg)
    out = []
    groups = d.groupby(cfg.group_cols) if cfg.group_cols else [("ALL", d)]
    for gkey, g in groups:
        gname = group_label(gkey)
        if cfg.run_cols:
            w = g.pivot_table(index=cfg.run_cols, columns=cfg.stage_col, values=var, aggfunc="mean")
        else:
            w = pd.DataFrame([g.groupby(cfg.stage_col)[var].mean()])
        means = g.groupby(cfg.stage_col)[var].mean()
        for a, b in zip(seq[:-1], seq[1:]):
            if a in w.columns and b in w.columns:
                out.append({"group": gname, "from": a, "to": b, "diff": (w[b] - w[a]).dropna(),
                            "mean_a": float(means.get(a, np.nan)), "mean_b": float(means.get(b, np.nan))})
    return out


def robust_noise(steps) -> tuple:
    """Pooled residuals of each transition around its own median -> robust sigma (MAD).
    Anomalous transitions therefore do not inflate the noise reference."""
    resid = [s["diff"] - s["diff"].median() for s in steps if len(s["diff"]) > 1]
    pooled = pd.concat(resid) if resid else pd.Series(dtype=float)
    if len(pooled) <= 5:
        return np.nan, np.nan
    return float(pooled.median()), float(1.4826 * np.median(np.abs(pooled - pooled.median())))


def check_profile(df: pd.DataFrame, cfg: DatasetConfig, var: str) -> list:
    spec, st = cfg.variables[var], cfg.settings
    sign = -1 if spec.expected_direction == "decreasing" else 1
    steps = paired_steps(df, cfg, var)
    _, sd = robust_noise(steps)
    tol = st.k_sigma * sd if not np.isnan(sd) else np.nan
    # typical expected change per group (median of transition medians in the expected direction)
    typical = {}
    for gname in {s["group"] for s in steps}:
        meds = [sign * s["diff"].median() for s in steps if s["group"] == gname and len(s["diff"])]
        meds = [m for m in meds if m > 0]
        typical[gname] = float(np.median(meds)) if meds else np.nan
    findings = []
    for s in steps:
        diff, n = s["diff"], len(s["diff"])
        mean_move = s["mean_b"] - s["mean_a"]
        against = -sign * diff                       # positive = against the expected direction
        viol = against > 0
        share = float(viol.mean()) if n else np.nan
        beyond = float((against > tol).mean()) if n and not np.isnan(tol) else np.nan
        p_sign = float(binomtest(int(viol.sum()), n, 0.5, alternative="greater").pvalue) if n else np.nan
        trans = f"{s['from']}→{s['to']}"
        ind = {"mean_from": round(s["mean_a"], 4), "mean_to": round(s["mean_b"], 4), "mean_change": round(mean_move, 4),
               "paired_runs": int(n), "share_runs_against_expectation": None if np.isnan(share) else round(share, 3),
               "sign_test_p": None if np.isnan(p_sign) else float(f"{p_sign:.3g}"),
               "share_beyond_noise_tolerance": None if np.isnan(beyond) else round(beyond, 3),
               "noise_tolerance": None if np.isnan(tol) else round(tol, 4)}
        common = dict(analysis="profile", variable=var, group=s["group"], location=trans, indicators=ind,
                      data_used=f"{var} [{spec.unit}], stages {trans}, {n} paired runs",
                      method="Mean profile + paired within-run steps + one-sided sign test + robust (MAD) noise tolerance")
        if n < st.min_runs:
            findings.append(Finding(status="INSUFFICIENT_DATA",
                                    reason=f"Only {n} paired runs (minimum {st.min_runs}); no recommendation is made.",
                                    uncertainty="High", conditions="Re-run when more data are available.",
                                    human_checks=["Review the sampling frequency and coverage."], **common))
        elif sign * mean_move < 0 and share >= st.persistent_share and p_sign < st.alpha:
            findings.append(Finding(status="PROBABLE_PROBLEM",
                                    reason=(f"The mean moves against the expected direction ({mean_move:+.4f} {spec.unit}) and "
                                            f"the deviation recurs in {share*100:.0f}% of paired runs (persistent)."),
                                    uncertainty="Low statistical uncertainty; the cause is not verified.",
                                    conditions="Valid once sampling and assay accuracy have been confirmed.",
                                    human_checks=["Verify the sampling point, sample labels and assay records.",
                                                  "Check the equipment condition of the stage with the field team.",
                                                  "Apply permit and energy-isolation requirements before any intervention."],
                                    safety_note=SAFETY_NOTE, **common))
        elif sign * mean_move < 0 or (not np.isnan(beyond) and beyond > 0.05):
            findings.append(Finding(status="INVESTIGATE",
                                    reason=(f"Movement against the expected direction that is not persistent "
                                            f"(share of runs {0 if np.isnan(share) else share*100:.0f}%)."),
                                    uncertainty="Medium; isolated events or measurement noise are possible.",
                                    conditions="Raise the priority if the pattern recurs.",
                                    human_checks=["Inspect the dates and shifts of the affected runs."], **common))
        else:
            typ = typical.get(s["group"], np.nan)
            med_step = sign * float(diff.median()) if n else np.nan
            # weak stage: the median change is below ratio x typical AND significantly more than half of the runs
            # deliver less than half of the typical change (one-sided sign test)
            k_weak = int((sign * diff < 0.5 * typ).sum()) if n and not np.isnan(typ) else 0
            p_weak = float(binomtest(k_weak, n, 0.5, alternative="greater").pvalue) if n and not np.isnan(typ) else 1.0
            if (not np.isnan(typ) and med_step < st.weak_stage_ratio * typ and p_weak < st.alpha):
                ind2 = dict(ind, typical_expected_change=round(typ, 4), median_change_in_expected_direction=round(med_step, 4),
                            weak_sign_test_p=float(f"{p_weak:.3g}"))
                common["indicators"] = ind2
                common["analysis"] = "weak_stage"
                findings.append(Finding(status="INVESTIGATE",
                                        reason=(f"The stage performs much less change than the typical stage "
                                                f"({med_step:.4f} vs {typ:.4f} {spec.unit}); possible weak stage or bottleneck."),
                                        uncertainty="Medium; depends on the assumption that stages should contribute similarly.",
                                        conditions="Valid only if similar contributions per stage are expected by design.",
                                        human_checks=["Compare with design targets for this stage."], **common))
            else:
                findings.append(Finding(status="NORMAL", reason="Change in the expected direction; deviations within noise.",
                                        uncertainty="Low", conditions="Valid for the analysed data window.", **common))
    return findings
