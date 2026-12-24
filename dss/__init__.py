"""Configurable, explainable decision support for stage-based industrial process data.

The package maps a tabular dataset to canonical roles through a JSON configuration,
validates data quality, runs transparent analyses (stage-profile check, SPC on step series,
robust outlier screening, group comparison) and turns the results into explainable findings.
Issues are prioritised with safety-critical conditions as a hard (lexicographic) constraint.
The system is a human-in-the-loop decision aid: it never changes setpoints or controls equipment.
"""
__version__ = "1.0.0"
from .config import DatasetConfig, VariableSpec, Settings
from .pipeline import run_analysis
