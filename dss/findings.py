"""Explainable finding structure shared by all analyses."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List

CLASSES = ["PROBABLE_PROBLEM", "INVESTIGATE", "DATA_QUALITY", "INSUFFICIENT_DATA", "NORMAL"]
SEVERITY = {c: i for i, c in enumerate(CLASSES)}  # lower = more severe


@dataclass
class Finding:
    analysis: str            # profile | weak_stage | spc | outlier | group_comparison | validation
    variable: str
    group: str
    location: str            # transition, stage or cell
    status: str              # one of CLASSES
    reason: str
    data_used: str
    method: str
    indicators: dict
    uncertainty: str
    conditions: str
    human_checks: List[str] = field(default_factory=list)
    safety_note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


SAFETY_NOTE = ("SAFETY_REVIEW: any field intervention (sampling at height, opening equipment, line work) requires a work "
               "permit, energy isolation (lockout-tagout with zero-energy verification) and suitable PPE. "
               "EXPERT_VALIDATION: the system does not authorise changes to setpoints, reagents or operating mode.")
