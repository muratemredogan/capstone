"""Group comparison at the final stage (e.g. line outlet) with non-parametric tests."""
from __future__ import annotations
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal
from ..config import DatasetConfig
from ..findings import Finding
from ..schema import stage_sequence, group_label
from ..validation import clean_frame


def compare_groups(df: pd.DataFrame, cfg: DatasetConfig, var: str) -> list:
    if not cfg.group_cols:
        return []
    d = clean_frame(df, cfg, var)
    last = stage_sequence(d[cfg.stage_col], cfg)[-1]
    sub = d[d[cfg.stage_col] == last]
    samples = {group_label(k): g[var].values for k, g in sub.groupby(cfg.group_cols)}
    if len(samples) < 2 or min(len(v) for v in samples.values()) < 5:
        return []
    names = list(samples)
    if len(names) == 2:
        p = float(mannwhitneyu(samples[names[0]], samples[names[1]], alternative="two-sided").pvalue); test = "Mann-Whitney U"
    else:
        p = float(kruskal(*samples.values()).pvalue); test = "Kruskal-Wallis"
    means = {k: round(float(pd.Series(v).mean()), 4) for k, v in samples.items()}
    status = "INVESTIGATE" if p < cfg.settings.alpha else "NORMAL"
    return [Finding(
        analysis="group_comparison", variable=var, group="all groups", location=f"final stage {last}", status=status,
        reason=(f"Final-stage means {means}; {test} p = {p:.3g} "
                f"({'difference between groups' if status != 'NORMAL' else 'no significant difference'})."),
        data_used=f"{sum(len(v) for v in samples.values())} final-stage values of {var}",
        method=f"{test} (two-sided)", indicators={"means": means, "p_value": float(f"{p:.3g}")},
        uncertainty="Association only; differences in inputs must be checked.",
        conditions="Valid for the analysed data window.",
        human_checks=["Compare feed conditions of the groups before drawing conclusions."])]
