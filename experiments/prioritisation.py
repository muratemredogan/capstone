"""RQ2: safety-constrained (lexicographic) versus compensatory weighted-sum prioritisation.

Random issue sets are generated; each contains at least one unresolved unacceptable safety risk and at least one
operational issue. For random criterion weights, the experiment counts 'safety inversions' (an operational issue
ranked above a safety-critical one) under the weighted-sum baseline for several safety weights. The lexicographic
rule is verified to produce no inversions while keeping the efficiency order of operational issues unchanged.
Also evaluates the Ludi prioritisation case with default and AHP-derived weights.
Usage: python experiments/prioritisation.py [--n 10000] [--seed 11]
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from dss.decision import (Issue, CRITERIA, DEFAULT_WEIGHTS, rank_lexicographic, rank_weighted_sum,  # noqa: E402
                          safety_inversions, weight_stability, score)
from dss.ahp import ahp_weights  # noqa: E402

SAFETY_WEIGHTS = [0.1, 0.2, 0.3, 0.4, 0.5]


def random_issues(rng):
    n = int(rng.integers(3, 11)); ks = int(rng.integers(1, min(3, n - 1) + 1)); out = []
    for i in range(n):
        if i < ks:
            out.append(Issue(f"S{i}", "safety", True, float(rng.integers(0, 15)), int(rng.integers(1, 6)),
                             int(rng.integers(4, 6)), int(rng.integers(4, 6)), int(rng.integers(1, 6))))
        else:
            out.append(Issue(f"O{i}", "operational", False, float(rng.integers(0, 91)), int(rng.integers(1, 6)),
                             int(rng.integers(1, 6)), int(rng.integers(1, 5)), int(rng.integers(1, 6))))
    return out


def run(n, seed):
    rng = np.random.default_rng(seed); recs = []
    for k in range(n):
        issues = random_issues(rng)
        w = dict(zip(CRITERIA, rng.dirichlet(np.ones(len(CRITERIA)))))
        lex = [r["id"] for r in rank_lexicographic(issues, w)]
        lex_inv = safety_inversions(lex, issues)
        ops_lex = [i for i in lex if i.startswith("O")]
        for sw in SAFETY_WEIGHTS:
            ws = rank_weighted_sum(issues, w, sw)
            inv = safety_inversions(ws, issues)
            ops_ws = [i for i in ws if i.startswith("O")]
            tau = kendalltau([ops_lex.index(i) for i in ops_lex], [ops_ws.index(i) for i in ops_lex]).statistic if len(ops_lex) > 1 else 1.0
            recs.append({"scenario": k, "n_issues": len(issues), "n_safety": sum(i.safety_critical for i in issues),
                         "safety_weight": sw, "inversions": inv, "any_inversion": int(inv > 0),
                         "top_is_operational": int(not ws[0].startswith("S")), "lex_inversions": lex_inv,
                         "kendall_tau_operational": tau})
    return pd.DataFrame(recs)


def ludi_case(seed):
    issues = [Issue("I1", "Slippery walkway next to CIL tanks", True, 0, 3, 5, 5, 2, "Stays in Tier 1 until a physical control is in place"),
              Issue("I2", "Primary crusher hydraulic pressure loss", False, 2, 4, 4, 2, 3, "Rises if spare parts are unavailable"),
              Issue("I3", "Cyanide delivery delay (≈1 month safety stock)", False, 30, 3, 4, 2, 2, "Rises if stock-days < delivery time + margin")]
    pair = [[1, 2, 1, 2, 4], [1/2, 1, 1/2, 1, 2], [1, 2, 1, 2, 4], [1/2, 1, 1/2, 1, 2], [1/4, 1/2, 1/4, 1/2, 1]]
    ahp = ahp_weights(pair)
    w_ahp = dict(zip(CRITERIA, ahp["weights"]))
    rng = np.random.default_rng(seed)
    not_first = 0; trials = 5000
    for _ in range(trials):
        w = dict(zip(CRITERIA, rng.dirichlet(np.ones(5)))); sw = rng.uniform(0.05, 0.5)
        not_first += rank_weighted_sum(issues, w, sw)[0] != "I1"
    return {"default_weights": DEFAULT_WEIGHTS, "order_default": rank_lexicographic(issues, DEFAULT_WEIGHTS),
            "ahp": {"weights": {k: round(v, 3) for k, v in w_ahp.items()}, "CR": round(ahp["CR"], 4)},
            "order_ahp": rank_lexicographic(issues, w_ahp),
            "weight_stability_default": weight_stability(issues, DEFAULT_WEIGHTS, n=3000, seed=seed),
            "weighted_sum_walkway_not_first_share": not_first / trials,
            "scores_default": {i.id: round(score(i, DEFAULT_WEIGHTS), 3) for i in issues}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=10000); ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    out = os.path.join(HERE, "results"); os.makedirs(out, exist_ok=True)
    res = run(a.n, a.seed); res.to_csv(os.path.join(out, "prioritisation_raw.csv.gz"), index=False, compression="gzip")
    summ = res.groupby("safety_weight").agg(scenarios=("scenario", "nunique"), share_with_inversion=("any_inversion", "mean"),
                                           mean_inversions=("inversions", "mean"), share_top_operational=("top_is_operational", "mean"),
                                           mean_tau_operational=("kendall_tau_operational", "mean")).reset_index()
    summ["lexicographic_inversions_total"] = int(res.lex_inversions.sum())
    summ.to_csv(os.path.join(out, "prioritisation_summary.csv"), index=False)
    case = ludi_case(a.seed)
    json.dump(case, open(os.path.join(out, "prioritisation_ludi_case.json"), "w"), indent=1, ensure_ascii=False)
    print(summ.round(4).to_string(index=False)); print(json.dumps(case, indent=1, ensure_ascii=False)[:1500])
