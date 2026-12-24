"""Prioritisation of operational issues with safety-critical conditions as a hard constraint.

Lexicographic rule: every unresolved unacceptable risk (credible serious harm with current exposure, or reliance
on weak controls only) is ranked above every efficiency item; within each tier, items are ordered by a weighted
score of urgency, likelihood, impact, irreversibility and ease of the first mitigating step.
A compensatory weighted-sum ranking (safety as one weighted criterion) is provided only as a comparison baseline.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List
import numpy as np

CRITERIA = ["urgency", "likelihood", "impact", "irreversibility", "ease"]
DEFAULT_WEIGHTS = {"urgency": 0.30, "likelihood": 0.20, "impact": 0.25, "irreversibility": 0.15, "ease": 0.10}


@dataclass
class Issue:
    id: str
    title: str
    safety_critical: bool          # unresolved unacceptable risk to people
    time_to_impact_days: float     # how soon the consequence materialises (0 = already present)
    likelihood: int                # 1..5
    impact: int                    # 1..5
    irreversibility: int           # 1..5 (5 = irreversible, e.g. serious injury)
    effort: int                    # 1..5 effort of the first mitigating step (1 = very easy)
    trigger: str = ""              # condition that would change the tier or rank


def criteria_scores(it: Issue) -> Dict[str, float]:
    return {"urgency": 1.0 - min(max(it.time_to_impact_days, 0.0), 90.0) / 90.0,
            "likelihood": (it.likelihood - 1) / 4.0, "impact": (it.impact - 1) / 4.0,
            "irreversibility": (it.irreversibility - 1) / 4.0, "ease": (5 - it.effort) / 4.0}


def _norm(w: Dict[str, float]) -> Dict[str, float]:
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def score(it: Issue, weights: Dict[str, float]) -> float:
    w = _norm({k: weights.get(k, 0.0) for k in CRITERIA})
    c = criteria_scores(it)
    return float(sum(w[k] * c[k] for k in CRITERIA))


def rank_lexicographic(issues: List[Issue], weights: Dict[str, float] = None) -> List[dict]:
    weights = weights or DEFAULT_WEIGHTS
    order = sorted(issues, key=lambda it: (0 if it.safety_critical else 1, -score(it, weights), it.id))
    out = []
    for r, it in enumerate(order, start=1):
        tier = "Tier 1 – unresolved unacceptable risk (non-compensatory)" if it.safety_critical else "Tier 2 – operational"
        out.append({"rank": r, "id": it.id, "title": it.title, "tier": tier, "score": round(score(it, weights), 3),
                    "reason": (("Ranked above all operational items because people are exposed to an unacceptable risk; "
                                "efficiency criteria cannot compensate.") if it.safety_critical else
                               "Ordered within the operational tier by the weighted score."),
                    "trigger": it.trigger})
    return out


def rank_weighted_sum(issues: List[Issue], weights: Dict[str, float], safety_weight: float) -> List[str]:
    """Compensatory baseline: safety is just one weighted criterion (0/1)."""
    w = _norm({k: weights.get(k, 0.0) for k in CRITERIA})
    tot = []
    for it in issues:
        c = criteria_scores(it)
        s = (1 - safety_weight) * sum(w[k] * c[k] for k in CRITERIA) + safety_weight * (1.0 if it.safety_critical else 0.0)
        tot.append((-s, it.id))
    return [i for _, i in sorted(tot)]


def safety_inversions(order_ids: List[str], issues: List[Issue]) -> int:
    """Number of (safety-critical, operational) pairs in which the operational item is ranked higher."""
    pos = {i: k for k, i in enumerate(order_ids)}
    saf = [it.id for it in issues if it.safety_critical]
    ops = [it.id for it in issues if not it.safety_critical]
    return sum(1 for s in saf for o in ops if pos[o] < pos[s])


def weight_stability(issues: List[Issue], weights: Dict[str, float], n: int = 2000, concentration: float = 50.0,
                     seed: int = 0) -> float:
    """Share of random weight vectors (Dirichlet around `weights`) that keep the same lexicographic order."""
    rng = np.random.default_rng(seed)
    base = [r["id"] for r in rank_lexicographic(issues, weights)]
    alpha = np.array([max(weights[k], 1e-3) for k in CRITERIA]) * concentration
    same = 0
    for _ in range(n):
        w = dict(zip(CRITERIA, rng.dirichlet(alpha)))
        same += [r["id"] for r in rank_lexicographic(issues, w)] == base
    return same / n


def issue_dicts(issues: List[Issue]) -> List[dict]:
    return [asdict(i) for i in issues]
