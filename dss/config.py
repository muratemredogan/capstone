"""Dataset configuration: maps the columns of any tabular dataset to canonical roles."""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional


@dataclass
class VariableSpec:
    unit: str = ""
    expected_direction: Optional[str] = None      # "decreasing" | "increasing" | None (no profile expectation)
    valid_range: Optional[List[float]] = None     # physically plausible range [min, max]
    primary: bool = False                         # main monitored variable (used for group comparison)


@dataclass
class Settings:
    min_runs: int = 20               # minimum paired runs per transition before any recommendation
    persistent_share: float = 0.80   # share of runs against expectation for a persistent problem
    alpha: float = 0.01              # one-sided sign-test significance level
    k_sigma: float = 3.0             # noise tolerance multiplier (robust sigma of step residuals)
    weak_stage_ratio: float = 0.25   # a transition doing < 25% of the typical expected change is "weak"
    outlier_z: float = 3.5           # robust z threshold for isolated outliers


@dataclass
class DatasetConfig:
    stage_col: str
    group_cols: List[str] = field(default_factory=list)
    run_cols: List[str] = field(default_factory=list)
    variables: Dict[str, VariableSpec] = field(default_factory=dict)
    stage_order: Optional[list] = None
    reference_group: Optional[str] = None     # optional healthy group used for SPC reference limits
    dataset_name: str = "dataset"
    settings: Settings = field(default_factory=Settings)

    @staticmethod
    def from_dict(d: dict) -> "DatasetConfig":
        d = dict(d)
        d["variables"] = {k: VariableSpec(**v) for k, v in d.get("variables", {}).items()}
        d["settings"] = Settings(**d.get("settings", {}))
        return DatasetConfig(**d)

    @staticmethod
    def from_json(path: str) -> "DatasetConfig":
        with open(path, encoding="utf-8") as f:
            return DatasetConfig.from_dict(json.load(f))

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def profile_variables(self) -> List[str]:
        return [k for k, v in self.variables.items() if v.expected_direction in ("decreasing", "increasing")]

    @property
    def primary_variable(self) -> Optional[str]:
        prim = [k for k, v in self.variables.items() if v.primary]
        if prim:
            return prim[0]
        return self.profile_variables[0] if self.profile_variables else None
