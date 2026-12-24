"""RQ1 / RQ3 benchmark on randomly generated, labelled SYNTHETIC datasets.

Compares the configurable rule-based profile check with unsupervised machine-learning baselines
(Isolation Forest, Local Outlier Factor) in two common set-ups:
  * pooled:    within each group, all paired steps are pooled (transition-agnostic outlier detection);
  * reference: novelty detection per transition, trained on the same transition in the other groups.
A transition is flagged by an ML baseline when at least 50% of its runs are outliers.
Synthetic results verify software behaviour under controlled conditions, not real-plant performance.
Usage: python experiments/benchmark.py [--n 250] [--seed 7] [--delay-n 30]   (defaults reproduce the reported results)
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from dss.config import DatasetConfig            # noqa: E402
from dss.analysis.profile import check_profile, paired_steps  # noqa: E402

SCENARIOS = ["null", "reversal", "weak_stage", "sporadic_spikes", "reversal_with_data_errors"]
PERSISTENT = {"reversal", "weak_stage", "reversal_with_data_errors"}


def generate(rng, scenario, n_runs=None):
    """Return (data, config, true anomalous (group, transition) or None, metadata). All data are SYNTHETIC."""
    G = int(rng.integers(2, 5)); S = int(rng.integers(5, 11)); R = int(n_runs or rng.choice([30, 60, 105]))
    direction = "decreasing" if rng.random() < 0.7 else "increasing"
    sgn = -1 if direction == "decreasing" else 1
    B = rng.uniform(1, 10); m = B * rng.uniform(0.06, 0.12)
    m_t = m * rng.uniform(0.8, 1.2, size=S - 1)            # typical contribution of each transition
    ratio = rng.uniform(0.15, 0.6); sig_e = m * ratio; sig_r = 0.05 * B
    start = B if direction == "decreasing" else B * 0.3
    truth, g0, t0 = None, -1, -1
    steps = np.tile(sgn * m_t, (G, 1))                      # expected step per group and transition
    if scenario in PERSISTENT:
        g0, t0 = int(rng.integers(0, G)), int(rng.integers(0, S - 1))
        truth = (f"G{g0+1}", f"{t0+1}→{t0+2}")
        if scenario == "weak_stage":
            steps[g0, t0] = sgn * m_t[t0] * rng.uniform(0.0, 0.1)
        else:
            steps[g0, t0] = -sgn * m * rng.uniform(0.5, 2.0)
    lvl = start + rng.normal(0, sig_r, size=(R, G))                       # run-level shift (shared by the run)
    cum = np.concatenate([np.zeros((G, 1)), np.cumsum(steps, axis=1)], axis=1)  # G x S
    y = lvl[:, :, None] + cum[None, :, :] + rng.normal(0, sig_e, size=(R, G, S))
    rr, gg, ss = np.meshgrid(np.arange(R), np.arange(G), np.arange(S), indexing="ij")
    df = pd.DataFrame({"run": rr.ravel(), "grp": [f"G{g+1}" for g in gg.ravel()], "stage": ss.ravel() + 1, "y": y.ravel()})
    if scenario == "sporadic_spikes":
        idx = rng.choice(len(df), size=max(1, int(0.03 * len(df))), replace=False)
        df.loc[idx, "y"] += rng.choice([-1, 1], size=len(idx)) * rng.uniform(5, 10, size=len(idx)) * sig_e
    lo, hi = float(df["y"].min()), float(df["y"].max())
    if scenario == "reversal_with_data_errors":
        bad = rng.choice(len(df), size=max(1, int(0.01 * len(df))), replace=False)
        df.loc[bad, "y"] = df.loc[bad, "y"] * 1000                     # unit error (e.g. ppb recorded as ppm)
        miss = rng.choice(len(df), size=int(0.03 * len(df)), replace=False)
        df.loc[miss, "y"] = np.nan                                     # missing values
        df = pd.concat([df, df.sample(frac=0.01, random_state=int(rng.integers(1e9)))], ignore_index=True)  # duplicates
    span = hi - lo
    cfg = DatasetConfig.from_dict({"stage_col": "stage", "group_cols": ["grp"], "run_cols": ["run"],
                                   "variables": {"y": {"unit": "u", "expected_direction": direction,
                                                       "valid_range": [lo - 2 * span, hi + 2 * span], "primary": True}},
                                   "settings": {"min_runs": 20}})
    meta = {"G": G, "S": S, "R": R, "direction": direction, "noise_ratio": round(ratio, 3)}
    return df, cfg, truth, meta


def rules_flags(df, cfg):
    f = check_profile(df, cfg, "y")
    alarms = {(x.group, x.location) for x in f if x.status == "PROBABLE_PROBLEM"}
    anyflag = {(x.group, x.location) for x in f if x.status in ("PROBABLE_PROBLEM", "INVESTIGATE")}
    return alarms, anyflag


def _steps_frame(df, cfg):
    rows = []
    for s in paired_steps(df, cfg, "y"):
        for run, val in s["diff"].items():
            rows.append({"group": s["group"], "trans": f"{s['from']}→{s['to']}", "run": run, "step": val})
    return pd.DataFrame(rows)


def ml_pooled(df, cfg, model, seed):
    st = _steps_frame(df, cfg); flags = set()
    for g, d in st.groupby("group"):
        X = d[["step"]].to_numpy()
        if model == "IF":
            pred = IsolationForest(n_estimators=100, contamination="auto", random_state=seed).fit_predict(X)
        else:
            pred = LocalOutlierFactor(n_neighbors=20, contamination="auto").fit_predict(X)
        d = d.assign(out=pred == -1)
        for t, share in d.groupby("trans")["out"].mean().items():
            if share >= 0.5:
                flags.add((g, t))
    return flags


def ml_reference(df, cfg, model, seed):
    st = _steps_frame(df, cfg); flags = set()
    for t, d in st.groupby("trans"):
        for g in d["group"].unique():
            ref = d[d.group != g][["step"]].to_numpy(); test = d[d.group == g][["step"]].to_numpy()
            if len(ref) < 20 or len(test) == 0:
                continue
            if model == "IF":
                pred = IsolationForest(n_estimators=100, contamination="auto", random_state=seed).fit(ref).predict(test)
            else:
                pred = LocalOutlierFactor(n_neighbors=20, novelty=True, contamination="auto").fit(ref).predict(test)
            if (pred == -1).mean() >= 0.5:
                flags.add((g, t))
    return flags


METHODS = {
    "Rules (alarm)": lambda df, cfg, s: rules_flags(df, cfg)[0],
    "Rules (any flag)": lambda df, cfg, s: rules_flags(df, cfg)[1],
    "IF pooled": lambda df, cfg, s: ml_pooled(df, cfg, "IF", s),
    "LOF pooled": lambda df, cfg, s: ml_pooled(df, cfg, "LOF", s),
    "IF reference": lambda df, cfg, s: ml_reference(df, cfg, "IF", s),
    "LOF reference": lambda df, cfg, s: ml_reference(df, cfg, "LOF", s),
}


def run(n, seed):
    rng = np.random.default_rng(seed); recs = []
    for i in range(n):
        sc = SCENARIOS[i % len(SCENARIOS)]
        df, cfg, truth, meta = generate(rng, sc)
        n_trans = meta["G"] * (meta["S"] - 1)
        for name, fn in METHODS.items():
            t0 = time.perf_counter(); fl = fn(df, cfg, seed + i); ms = (time.perf_counter() - t0) * 1000
            tp = int(truth in fl) if truth else 0
            fp = len(fl - ({truth} if truth else set()))
            recs.append({"dataset": i, "scenario": sc, "method": name, "tp": tp, "fp": fp, "any_flag": int(len(fl) > 0),
                         "n_negative_transitions": n_trans - (1 if truth else 0), "ms": ms, **meta})
    return pd.DataFrame(recs)


def summarise(res):
    rows = []
    for (m, sc), d in res.groupby(["method", "scenario"]):
        row = {"method": m, "scenario": sc, "datasets": len(d)}
        if sc in PERSISTENT:
            row["detection_rate"] = d.tp.mean()
        else:
            row["dataset_false_alarm_rate"] = d.any_flag.mean()
        row["fp_per_dataset"] = d.fp.mean(); row["transition_fpr"] = d.fp.sum() / d.n_negative_transitions.sum()
        rows.append(row)
    by_sc = pd.DataFrame(rows)
    tot = []
    for m, d in res.groupby("method"):
        tp = d.tp.sum(); fp = d.fp.sum(); pos = d.scenario.isin(PERSISTENT).sum()
        prec = tp / (tp + fp) if tp + fp else np.nan; rec = tp / pos
        tot.append({"method": m, "recall": rec, "precision": prec, "F1": 2 * prec * rec / (prec + rec) if prec + rec else 0,
                    "transition_fpr": fp / d.n_negative_transitions.sum(), "median_ms": d.ms.median()})
    return by_sc, pd.DataFrame(tot)


def delay_experiment(n, seed, window=20, n_runs=80, onset=40):
    """Sliding-window detection delay for a reversal that starts at run `onset` (rules vs IF pooled).
    Pre-onset windows (ending at runs 20, 25, ..., 40) measure false alarms before the change."""
    rng = np.random.default_rng(seed + 999); out = []
    for i in range(n):
        df, cfg, _, meta = generate(rng, "null", n_runs=n_runs)
        g0, t0 = int(rng.integers(0, meta["G"])), int(rng.integers(0, meta["S"] - 1))
        sgn = -1 if meta["direction"] == "decreasing" else 1
        typical = df[df.grp == f"G{g0+1}"].groupby("stage")["y"].mean().diff().abs().median()
        delta = typical * rng.uniform(1.5, 2.5)
        mask = (df.grp == f"G{g0+1}") & (df.stage >= t0 + 2) & (df.run >= onset)
        df.loc[mask, "y"] += -sgn * delta               # from the onset on, transition t0 reverses
        truth = (f"G{g0+1}", f"{t0+1}→{t0+2}")
        res = {"dataset": i, **meta}
        for name, fn in [("Rules (alarm)", lambda d: rules_flags(d, cfg)[0]), ("IF pooled", lambda d: ml_pooled(d, cfg, "IF", seed))]:
            pre = sum(int(len(fn(df[(df.run >= e - window) & (df.run < e)])) > 0) for e in range(window, onset + 1, 5))
            delay = None
            for e in range(onset + 1, n_runs + 1):
                if truth in fn(df[(df.run >= e - window) & (df.run < e)]):
                    delay = e - onset; break
            res[f"{name} delay (runs)"] = delay; res[f"{name} pre-onset windows with alarm (of 5)"] = pre
        out.append(res)
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=250); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--delay-n", type=int, default=30)
    a = ap.parse_args()
    out = os.path.join(HERE, "results"); os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = run(a.n, a.seed); res.to_csv(os.path.join(out, "benchmark_raw.csv"), index=False)
    by_sc, tot = summarise(res)
    by_sc.to_csv(os.path.join(out, "benchmark_by_scenario.csv"), index=False); tot.to_csv(os.path.join(out, "benchmark_overall.csv"), index=False)
    dl = delay_experiment(a.delay_n, a.seed); dl.to_csv(os.path.join(out, "benchmark_delay.csv"), index=False)
    print(by_sc.round(3).to_string(index=False)); print(tot.round(3).to_string(index=False))
    print(dl.describe().round(2).to_string())
    json.dump({"n": a.n, "seed": a.seed, "delay_n": a.delay_n, "seconds": round(time.time() - t0, 1)},
              open(os.path.join(out, "benchmark_meta.json"), "w"))
