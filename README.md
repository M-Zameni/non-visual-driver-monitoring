# Non-Visual Driver Behavior Monitoring (UAH-DriveSet)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A leakage-free machine learning framework for classifying **Normal**, **Drowsy**, and **Aggressive** driving behaviors strictly from non-visual vehicle kinematics (speed and 3-axis inertial signals)—without cameras, facial landmarks, or wearable physiological sensors.

Originally developed by **Team Apex 33** (Mohammad Zameni & Amirhossein Lotfi), this repository features a modular `src/` package, a full suite of robustness, uncertainty, explainability, and temporal post-processing experiments, a publication-grade English technical report ([`docs/technical_report.md`](docs/technical_report.md)), an automated 300 DPI report figure generator (`scripts/11_generate_figures.py`), and a standalone Matplotlib trip-replay prototype.

![Trip Replay Preview](docs/replay_preview.png)

---

## Key Highlights

* **Zero Data Leakage (`Nested 6-Fold LODO`):** Every outer evaluation holds out an entire unseen driver (`D1`–`D6`). Inner 5-driver Leave-One-Driver-Out (LODO) loops exclusively tune Drowsy probability thresholds, uncertainty abstention cutoffs, feature rankings, and temporal post-processing filters.
* **Strictly Causal Temporal Features:** Time-indexed rolling statistics (`5 s`, `10 s`, `20 s`; `mean`, `std`, `min`, `max`) are computed within each `(driver_id, segment_id)` using `closed="right"` prior to exact-tie exclusion (91 features for `Configuration B Temporal`).
* **Comprehensive Stress Testing (`scripts/05_robustness/`):** Evaluates acceleration noise, speed ablation, acceleration axis ablation, signal range shift, training data reduction, symmetric label noise, class imbalance, input feature reduction, weak-label ambiguity, and physically consistent combined disturbances.
* **Scientific Report & Automated Figures:** Read the full English technical report in [`docs/technical_report.md`](docs/technical_report.md). Running `scripts/11_generate_figures.py` exports Figures 1–9 (300 DPI) into `results/figures/`, and `prototype/replay_app.py` renders Figure 10 (chronological held-out trip replay with CPU latency and model-size telemetry).
* **Clear Terminal Reporting:** Every script finishes with a standardized `[SUCCESS]` banner listing all generated files, full paths, and file sizes.

---

## Reference Results Summary (30,909 Usable Samples, 6-Fold Nested LODO)

*See [`docs/technical_report.md`](docs/technical_report.md) for full methodology, ablations, and limitations.*

| Experiment / Model | Setting | Accuracy | Balanced Acc | Macro-F1 | Drowsy Recall |
|---|---|---:|---:|---:|---:|
| **B Temporal (91 features)** | Argmax | 0.7374 | 0.4862 | 0.4831 | 0.0644 |
| **B Temporal (91 features)** | **Nested Threshold** | **0.6816** | **0.5350** | **0.5216** | **0.3180** |
| C Temporal (143 features) | Nested Threshold | 0.6895 | 0.5239 | 0.5201 | 0.3100 |
| Speed Ablation | Without Speed (78 features) | — | 0.4936 | 0.4838 | 0.2782 |
| Axis Ablation | Drop Y / Drop Z (65 features) | — | 0.4979 / 0.4629 | 0.4932 / 0.4601 | 0.1644 / 0.2779 |
| Feature Reduction | Top 40 / Top 20 | — | 0.5260 / 0.5059 | 0.5210 / 0.5054 | 0.2803 / 0.1931 |
| Soft Label Learning | Expected Weighted | 0.7092 | 0.4693 | 0.4845 | 0.2689 |
| Uncertainty Abstention | Predictive Entropy (~68.3% cov) | 0.7115 | **0.5806** | **0.5585** | **0.3357** |
| Nested Post-Processing | Hysteresis / Persistence | 0.6870 | 0.5341 | 0.5231 | 0.3073 |

---

## Repository Structure

```text
non-visual-driver-monitoring/
├── LICENSE
├── README.md
├── run_all.py                             # End-to-end pipeline orchestrator
├── requirements.txt
├── .gitignore
├── src/
│   ├── config.py                          # Canonical paths, feature sets A/B/C, RF hyperparameters
│   ├── data.py                            # Raw CSV loading, deduplication, segment & ratio alignment
│   ├── features.py                        # Causal rolling-window builder (shared across all stages)
│   ├── lodo.py                            # Model factory, vectorized thresholding, nested LODO loops
│   ├── metrics.py                         # Classification, uncertainty, soft-target, & transition metrics
│   ├── postprocessing.py                  # Causal Majority, Persistence, and Hysteresis filters
│   └── reporting.py                       # Standardized terminal completion & output-path reporting
├── scripts/
│   ├── 01_audit_data.py
│   ├── 02_prepare_dataset.py
│   ├── 03_run_lodo_baselines.py
│   ├── 04_run_threshold_calibration.py
│   ├── 05_robustness/
│   │   ├── _common.py
│   │   ├── 05_01_acceleration_noise.py
│   │   ├── 05_02_speed_ablation.py
│   │   ├── 05_03_acceleration_axis_ablation.py
│   │   ├── 05_04_signal_range_shift.py
│   │   ├── 05_05_training_data_reduction.py
│   │   ├── 05_06_label_noise_robustness.py
│   │   ├── 05_07_class_imbalance.py
│   │   ├── 05_08_fewer_inputs.py
│   │   ├── 05_09_ambiguous_labels.py
│   │   └── 05_10_combined_disturbances.py
│   ├── 06_run_soft_label_learning.py
│   ├── 07_run_uncertainty_abstention.py
│   ├── 08_run_explainability.py
│   ├── 09_run_error_analysis.py
│   ├── 10_run_temporal_postprocessing.py
│   └── 11_generate_figures.py             # Generates Figures 1–9 (300 DPI) into results/figures/
├── prototype/
│   └── replay_app.py                      # Matplotlib trip-replay dashboard (PNG / GIF / interactive)
├── docs/
│   ├── technical_report.md                # Full English scientific report with figure placeholders
│   └── replay_preview.png                 # Demo preview image
├── results/
│   └── figures/                           # Generated 300 DPI report figures (GitHub-friendly)
└── tests/
    └── test_pipeline.py                   # Unit, causality, prototype, & figure-generation tests
```

---

## Quickstart

### 1. Install Dependencies & Run Tests

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 2. Instant Prototype Demo (No Dataset Required)

```bash
python prototype/replay_app.py --demo --save-png docs/replay_preview.png
```

### 3. Run the Full Pipeline on UAH-DriveSet

1. Download `D1_merged.csv` – `D6_merged.csv` from [geraldowibowo/Driver_Behavior](https://github.com/geraldowibowo/Driver_Behavior) into `data/raw/`.
2. Execute everything (or run specific stage groups) via `run_all.py`:

```bash
# Run full pipeline + generate all report figures & held-out replay prototype
python run_all.py

# Or run by stage group:
python run_all.py --group core
python run_all.py --group robustness
python run_all.py --group analysis
python run_all.py --group visual
```

All high-resolution report figures are saved into `results/figures/` (`fig01_...png` through `fig10_replay_prototype.png`), matching the figure placeholders inside [`docs/technical_report.md`](docs/technical_report.md).

---

## Limitations & Responsible Interpretation

* **Weak Reference Labels:** Behavioral ratios in UAH-DriveSet are heuristic outputs of the DriveSafe app rather than physiological EEG/EOG ground truth. Reported metrics quantify alignment with reference behavioral ratios, not clinical drowsiness detection.
* **Small Cohort & Distribution Shift:** Only 6 drivers/vehicles are represented, and performance degrades sharply under severe multi-factor disturbances—indicating domain normalization is required before automotive deployment.

---

## Citation

> E. Romera, L. M. Bergasa, and R. Arroyo, *"Need Data for Driver Behaviour Analysis? Presenting the Public UAH-DriveSet,"* in **IEEE International Conference on Intelligent Transportation Systems (ITSC)**, 2016.

Processed merged CSV repository: [https://github.com/geraldowibowo/Driver_Behavior](https://github.com/geraldowibowo/Driver_Behavior)

---

## Authors

**Team Apex 33**
* **Mohammad Zameni** ([@M-Zameni](https://github.com/M-Zameni))
* **Amirhossein Lotfi** ([@AmirLotfiSAI](https://github.com/AmirLotfiSAI))
