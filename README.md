# Explainable Process-Monitoring Decision Support System (DSS)

**A Configurable and Explainable Decision Support System for Industrial Process Monitoring under Safety Constraints: A Gold-Processing Simulation Case**

*Capstone Project — İstinye University, Faculty of Engineering and Natural Sciences*
- **Live Interactive Prototype:** [https://capstone-delta-nine.vercel.app](https://capstone-delta-nine.vercel.app)
- **Team:** Murat Emre Doğan (Software Engineering, 220911763) · Emine Dağhan (Industrial Engineering, 220905051)
- **Supervisors:** Assoc. Prof. Dr. Emir Seyyedabbasi · Assoc. Prof. Dr. Saliha Karadayı Usta

> **Decision support only.** This software never changes setpoints, reagents, or operating modes. Case results are based on educational process-simulation data (Ludi platform) and synthetic benchmark datasets—not real plant telemetry.

---

## Overview

Industrial process plants record large volumes of tabular shift and laboratory data, yet engineers still inspect much of it manually. Generic charts lack stage-order semantics, black-box anomaly detectors return opaque scores, and compensatory priority scores can allow production criteria to outweigh unresolved risks to people.

This repository delivers:
1. **Interactive Web Interface Prototype (`web/index.html`)** — A self-contained, five-step clickable web UI demonstrating the complete workflow on the CIL tank-survey simulation case (process view, JSON schema mapping, data-quality gate, explainable findings with SPC charts, safety-constrained prioritisation with AHP & weighted-sum comparison, and HTML/JSON report export).
2. **Configurable `dss` Python Package (`dss/`)** — Separates dataset structure from analytical logic via JSON configuration, validates data quality before analysis, runs transparent statistical checks (paired within-run stage-profile check with one-sided sign test, SPC confirmation on step series, robust MAD outlier screening, and final-stage group comparison), enforces mandatory explanation fields on every finding, and ranks issues with a two-tier lexicographic safety rule.
3. **Streamlit Application & CLI (`app.py`, `dss/cli.py`)** — Local single-user web interface and command-line runner with zero network calls.
4. **Automated Test Suite & Reproducible Benchmarks (`tests/`, `experiments/`)** — 29 automated tests (96% statement coverage across 526 statements), a 250-dataset synthetic benchmark against Isolation Forest and Local Outlier Factor, a 30-dataset detection-delay experiment, and a 50,000-scenario prioritisation experiment.
5. **UML 2.5.1 Architecture & Design Models (`docs/`)** — PlantUML sources and rendered figures (conceptual model, use case, component, class, sequence, and activity diagrams).

---

## Conceptual Model

![Conceptual model of the decision support system](docs/figures/fig_framework_en.png)

Three core principles shape the system:
- **Separation of structure and logic:** No analysis module references a hardcoded column name, line count, or tank count. New domains (such as the included synthetic water-treatment dataset in `examples/water_treatment_SYNTHETIC.csv`) run with only a new JSON configuration.
- **Explanation by construction:** Every `Finding` enforces mandatory fields (`reason`, `data_used`, `method`, `indicators`, `uncertainty`, `conditions`, `human_checks`, and `safety_note`) built directly from the quantities that produced its status.
- **Safety as a hard constraint:** Open issues follow a two-tier lexicographic order—Tier 1 (unresolved unacceptable risks to people) always ranks above Tier 2 (operational issues), regardless of criterion weights.

---

## Architecture

![UML component diagram of the layered architecture](docs/figures/component.png)

```text
capstone/
├── web/                        # Interactive 5-step HTML/CSS/JS UI prototype (deployed on Vercel)
│   ├── index.html
│   └── vercel.json
├── dss/                        # Core Python decision-support package
│   ├── config.py               # DatasetConfig, VariableSpec, Settings
│   ├── schema.py               # Canonical long-format mapping
│   ├── validation.py           # Data-quality gate & capability detection
│   ├── findings.py             # Explainable Finding dataclass & statuses
│   ├── analysis/
│   │   ├── profile.py          # Paired within-run stage-profile check + sign test
│   │   ├── spc.py              # Reference-limit & I-MR SPC confirmation
│   │   ├── outliers.py         # Robust modified z-score (MAD) screening
│   │   └── compare.py          # Mann–Whitney U / Kruskal–Wallis group comparison
│   ├── decision.py             # Two-tier lexicographic prioritisation & weight stability
│   ├── ahp.py                  # Analytic Hierarchy Process (eigenvector + CR <= 0.10 check)
│   ├── pipeline.py             # End-to-end orchestration
│   ├── report.py               # Self-contained HTML & JSON report renderer
│   └── cli.py                  # Command-line interface
├── app.py                      # Streamlit web application
├── configs/                    # JSON dataset mappings (CIL tank survey & water treatment)
├── examples/                   # Synthetic water-treatment dataset (CSV)
├── tests/                      # 29 unit, golden, scenario (T2–T14), and UI/report tests
├── experiments/                # Reproducible benchmark, delay, and prioritisation scripts + results
└── docs/
    ├── diagrams/               # PlantUML sources (.puml)
    └── figures/                # Rendered UML & architecture diagrams
```

---

## Verified Evaluation Highlights

### 1. Simulation Case (CIL Tank Survey — 1,680 rows, 2 lines × 8 tanks × 105 shifts)
- **Main finding:** `Line 2, Tank 4 → 5` mean gold in solution rises from **1.023 ppm → 1.390 ppm (+0.367 ppm)** against the expected decreasing profile in **105/105 shifts** (sign test $p = 2.5 \times 10^{-32}$).
- **SPC confirmation:** All 105 paired steps fall outside the reference limits `[-0.443, 0.057]` ppm (computed from Line 1's 735 steps) while remaining stable on their own I-MR chart.
- **Prioritisation:** Walkway safety hazard (Tier 1, score `0.875`) ranks first above primary crusher pressure loss (Tier 2, `0.718`) and cyanide delivery delay (Tier 2, `0.600`), with **99.97%** weight stability across sampled Dirichlet weight vectors and AHP consistency ratio `CR = 0.00`.

### 2. Synthetic Benchmark (250 labelled datasets, seed 7)

| Method | Reversal Recall | With Data Errors | Null False-Alarm Rate | Overall F1 |
| --- | ---: | ---: | ---: | ---: |
| **Rules · probable-problem alarm** | **100%** (50/50) | **98%** (49/50) | **0%** (0/50) | 0.795 |
| **Rules · any flag** | **100%** (50/50) | **100%** (50/50) | **0%** (0/50) | **0.913** |
| Isolation Forest (pooled) | 94% | 98% | 0% | 0.894 |
| Isolation Forest (reference) | 100% | 100% | 36% | 0.522 |
| Local Outlier Factor (pooled) | 0% | 0% | 0% | — |
| Local Outlier Factor (reference) | 98% | 100% | 0% | 0.772 |

### 3. Safety-Constrained Prioritisation (10,000 random scenarios per safety weight, seed 11)
- A compensatory weighted sum with a 10% safety weight (`ws = 0.1`) ranked an operational issue above an unresolved safety risk in **26.1%** of scenarios.
- The two-tier lexicographic rule produced **0 safety inversions (0%)** across all weight settings while keeping the operational order unchanged (Kendall's $\tau = 1.0$).

---

## Getting Started (Local Python Package)

### Prerequisites
- Python 3.10 or newer (developed and tested on Python 3.13)

### Installation

```bash
git clone https://github.com/muratemredogan/capstone.git
cd capstone
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Streamlit Interface

```bash
streamlit run app.py
```

### Run via CLI

```bash
# Synthetic water-treatment example (included in repository)
python -m dss.cli examples/water_treatment_SYNTHETIC.csv configs/water_treatment_example.json --html water.html

# CIL tank survey (requires local Ludi simulation workbook)
python -m dss.cli /path/to/Hat_ve_tank_veriler.xlsx configs/oksut_tank_survey.json --sheet CIL_Tank_Survey --html report.html --json report.json
```

### Run Automated Tests

```bash
# Runs unit, scenario (T2–T14), and UI/report tests
pytest

# Include golden regression tests by pointing to the local simulation data directory
OKSUT_DATA_DIR=/path/to/data pytest --cov=dss
```

### Reproduce Benchmark & Prioritisation Experiments

```bash
python experiments/benchmark.py          # 250 synthetic datasets + 30-dataset delay study (seed 7)
python experiments/prioritisation.py     # 10,000 random scenarios per safety weight (seed 11)
python experiments/make_figures.py       # Regenerate report figures
```

---

## License

Released under the [MIT License](LICENSE) for academic and open-source use. Note that the original Ludi simulation workbook is excluded from this repository and remains governed by its educational simulation terms.
