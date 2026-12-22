# Non-Visual Driver Behavior Monitoring Using Vehicle Kinematics and Leakage-Free Nested Cross-Driver Validation

**Authors:** Mohammad Zameni, Amirhossein Lotfi (Team Apex 33)  
**Domain:** Machine Learning, Time-Series Analysis, Driver Monitoring Systems (DMS), Robust & Explainable AI  
**Dataset:** Public UAH-DriveSet (Romera et al., IEEE ITSC 2016; processed kinematic CSVs)

---

## Abstract

Commercial Driver Monitoring Systems (DMS) predominantly rely on driver-facing cameras or wearable physiological sensors, raising privacy, ergonomic, and cost barriers. This report presents a non-visual, data-driven machine learning framework that classifies three driving behavior states—**Normal**, **Drowsy**, and **Aggressive**—exclusively from indirect vehicle kinematic telemetry (vehicle speed and 3-axis raw/Kalman-filtered inertial acceleration) on the UAH-DriveSet benchmark.

The methodology spans non-destructive data auditing, deduplication, timestamp-reset segment reconstruction, strictly causal time-indexed rolling feature extraction (`5 s`, `10 s`, and `20 s`), class-weighted Random Forest modeling, and strict **nested 6-fold Leave-One-Driver-Out (LODO)** cross-validation. Beyond baseline classification, we systematically evaluate unseen-driver generalization, signal and axis ablations, sensor noise, median-centered range shifts, training scarcity, symmetric label noise, extreme class imbalance, feature reduction, weak-label ambiguity, physically consistent multi-factor disturbances, soft-label learning, selective prediction (uncertainty abstention), outer-LODO permutation explainability, error-episode structure, and causal temporal post-processing.

On 30,909 audited samples from six drivers, combining causal temporal features (`Configuration B Temporal`, 91 features) with nested inner-LODO Drowsy threshold calibration raises pooled out-of-fold **Macro-F1** from `0.4831` to `0.5216`, **Balanced Accuracy** from `0.4862` to `0.5350`, and **Drowsy Recall** from `0.0644` to `0.3180` compared to standard argmax inference. Predictive-entropy abstention at ~70% target coverage improves accepted-subset Macro-F1 to `0.5585` and Balanced Accuracy to `0.5806`, while nested causal Hysteresis/Persistence post-processing reduces prediction switch jitter by ~52% (`0.0679` to `0.0327`). Nevertheless, Drowsy misclassification remains high (`67.79%`), reference labels are heuristic estimates rather than physiological ground truth, and severe multi-factor disturbances degrade performance sharply. Accordingly, this work delivers a transparent, reproducible modeling and stress-testing framework rather than a deployment-ready automotive safety product.

---

## 1. Introduction & Technical Problem Formulation

### 1.1 System Objective
The objective is to estimate driver behavioral state exclusively from vehicle motion telemetry—without cameras, facial landmarks, eye-tracking features, or wearable biometric devices—across three target classes:

| Class ID | Label | Behavioral Description |
|---:|---|---|
| 0 | `Normal` | Typical attentive driving behavior |
| 1 | `Drowsy` | Driving behavior associated with simulated sleepiness / sporadic unawareness |
| 2 | `Aggressive` | Driving behavior characterized by brusque maneuvers, tailgating, and overspeeding |

### 1.2 Core Modeling Challenges
1. **Indirect Observability:** Kinematic shifts (deceleration, lateral acceleration, speed variance) do not map one-to-one onto driver state; traffic density, road geometry, vehicle dynamics (e.g., compact electric car vs. SUV), and deliberate maneuvers produce overlapping kinematic signatures.
2. **Weak Reference Labels:** The three target ratios (`Ratio normal`, `Ratio drowsy`, `Ratio aggressive`) in UAH-DriveSet are heuristic semantic outputs produced by the DriveSafe mobile application rather than physiological EEG/EOG measurements. All evaluation metrics therefore quantify alignment with these weak behavioral reference labels rather than clinical drowsiness detection.
3. **Cross-Driver Domain Shift:** With only six drivers and six distinct vehicles, random row-level train/test splits suffer severe temporal and identity leakage. Generalization must be measured strictly at the unseen-driver level.

### 1.3 Methodological Pillars
1. **Auditable Data Preparation:** Non-destructive auditing, deduplication, timestamp-reset segment reconstruction, and explicit feature allowlisting.
2. **Strictly Causal Temporal Representation:** Time-indexed rolling statistics over `5 s`, `10 s`, and `20 s` horizons computed strictly from current and past observations (`closed="right"`).
3. **Leakage-Free Nested LODO Validation:** Every decision hyperparameter (Drowsy threshold, entropy abstention cutoff, top-k feature subset, temporal filter) is selected inside an inner 5-driver LODO loop isolated from the held-out test driver.
4. **Multi-Dimensional Reliability Evaluation:** Robustness stress testing, soft-label comparison, uncertainty abstention, permutation explainability, error analysis, temporal stability, and an end-to-end replay prototype.

---

## 2. Data Audit, Cleaning & Preparation

### 2.1 UAH-DriveSet Cohort & Audit Findings
The UAH-DriveSet records over 500 minutes of naturalistic driving across 6 drivers/vehicles (`D1`–`D6`) performing Normal, Drowsy, and Aggressive trips on motorway (~120 km/h) and secondary (~90 km/h) roads near Madrid, Spain.

Auditing the six processed merged CSVs (`scripts/01_audit_data.py`, `scripts/02_prepare_dataset.py`) established the following verified properties without modifying any raw source file:
* **Duplicate Removal:** Exactly `9` duplicate rows were identified in `D6_merged.csv` (ignoring exported index columns such as `Unnamed: 0`) and removed from the modeling dataset.
* **Segment Reconstruction:** Independent driving trips were reconstructed from negative timestamp resets (`diff < -1.5 s`), yielding **7 segments** each for `D1`–`D5` and **5 segments** for `D6` (which omitted two secondary-road trips due to electric-vehicle range limits).
* **Hard Labels & Ambiguous Ties:** Hard labels were derived via `argmax` over the three behavioral ratios. Rows with exact top-2 ratio ties (`|r_(1) - r_(2)| <= 1e-12`) were logged to `data/processed/excluded_label_ties.csv` and excluded from modeling **after** causal rolling-window calculation so temporal window continuity remained intact.
* **Ratio-Sum Anomalies:** Exactly `390` rows exhibited `|sum(ratios) - 1.0| > 0.01`. These rows were retained for hard-label evaluation (matching the reference dataset) and excluded from soft-target regression training (`scripts/06_run_soft_label_learning.py`).
* **Embedded Ratio Metadata:** In the unified pipeline, the three raw ratio columns are preserved strictly as non-feature metadata (enforced by an explicit feature allowlist) so ambiguity analysis and soft-label learning operate on a single verified dataset without redundant raw-file re-alignment.

| Driver | Vehicle (Fuel) | Segments | Usable Modeling Rows |
|---|---|---:|---:|
| `D1` | Audi Q5 (Diesel) | 7 | 4,797 |
| `D2` | Mercedes B180 (Diesel) | 7 | 5,265 |
| `D3` | Citroën C4 (Diesel) | 7 | 5,398 |
| `D4` | Kia Picanto (Gasoline) | 7 | 5,648 |
| `D5` | Opel Astra (Gasoline) | 7 | 5,287 |
| `D6` | Citroën C-Zero (Electric) | 5 | 4,514 |
| **Total** | **6 Vehicles** | **40** | **30,909** |

![Figure 1: Dataset Distribution](figures/fig01_dataset_class_distribution.png)

**Figure 1:** *(a) Stacked usable sample counts per driver (`D1`–`D6`) across `Normal`, `Drowsy`, and `Aggressive`; (b) overall class imbalance (`Normal` 74.2%, `Aggressive` 16.5%, `Drowsy` 9.4%).*

---

## 3. Feature Engineering & Causal Temporal Representation

### 3.1 Input Signal Configurations (`A`, `B`, `C`)
Three nested kinematic sensor configurations are evaluated to measure the accuracy–complexity trade-off:

| Configuration | Included Base Signals | Base Count | Temporal Count (`+ 5s, 10s, 20s`) | Purpose |
|---|---|---:|---:|---|
| **A (`Speed`)** | `Speed (km/h)` | 1 | 13 | Minimal single-signal baseline |
| **B (`Speed + Accel`)** | `Speed` + raw `(X, Y, Z)` + KF-filtered `(X, Y, Z)` acceleration | 7 | **91** | Core inertial + kinematic representation |
| **C (`All Signals`)** | Config B + `Roll`, `Pitch`, `Yaw`, `Course Variation` | 11 | 143 | Full orientation & heading telemetry |

> **Transparency Note on Raw Acceleration Z:** Configuration B retains raw `Acceleration in Z (Gs)` alongside Kalman-filtered Z acceleration. Both axis ablation (Section 5.3) and outer-LODO permutation importance (Section 8) demonstrate that longitudinal Z acceleration carries strong discriminative signal for separating aggressive/brusque maneuvers and drowsy deceleration drift.

### 3.2 Strictly Causal Rolling Windows
Instantaneous kinematic snapshots cannot capture sustained lane-weaving, gradual speed drift, or repeated harsh braking bursts. For each base signal $s$ and each elapsed-time horizon $w \in \{5\,\text{s}, 10\,\text{s}, 20\,\text{s}\}$, four summary statistics—**mean**, **population standard deviation** ($\text{ddof}=0$), **minimum**, and **maximum**—are computed strictly within each `(driver_id, segment_id)` using time-indexed pandas rolling windows (`closed="right"`, `min_periods=1`). No future sample ever enters a feature vector at timestamp $t$.

For Configuration B, this yields:
$$N_{\text{features}} = 7 \times (1 + 3 \times 4) = 91$$

Features are ordered canonically (`signal -> window -> stat`) in `src/features.py` across every experiment, eliminating subtle Random Forest feature-subsampling drift observed when loop order varies across scripts.

---

## 4. Baseline Modeling, Nested LODO Validation & Threshold Calibration

### 4.1 Model Architecture & Class Weighting
The core classifier is a `RandomForestClassifier` chosen for non-linear tabular interaction modeling, interpretability, and fast CPU inference:
* `n_estimators = 300`, `min_samples_leaf = 2`, `random_state = 42`
* `class_weight = {"Normal": 1, "Drowsy": 15, "Aggressive": 6}` (prioritizing recall of the minority `Drowsy` class alongside `Aggressive` driving).

### 4.2 Nested Leave-One-Driver-Out (LODO) Protocol
For each outer fold $k \in \{1, \dots, 6\}$, all samples from driver $D_k$ are held out as the unseen test set while the remaining five drivers form the outer training set:
$$\mathcal{D}_{\text{train}}^{(k)} = \{D_1, \dots, D_6\} \setminus \{D_k\}$$

Inside $\mathcal{D}_{\text{train}}^{(k)}$, an inner 5-fold LODO loop generates out-of-fold probability estimates to calibrate the Drowsy probability decision threshold $\tau \in [0.05, 0.95]$ (step `0.01`):
* If $P(\text{Drowsy}) \ge \tau$, predict `Drowsy`.
* Otherwise, predict `Aggressive` if $P(\text{Aggressive}) > P(\text{Normal})$, else `Normal`.

All refactored scripts standardize on maximizing **equal-weighted mean inner-driver Macro-F1** with a deterministic tie-break closest to $\tau = 0.50$ (`src/lodo.py`).

### 4.3 Baseline & Calibration Results
Table 4.1 summarizes reference pooled outer-LODO results (note: re-running the unified `run_all.py` pipeline produces a single consistent `CLEAN` baseline across every downstream experiment; update values below from `reports/04_threshold_calibration/05_nested_threshold_pooled_summary.csv` if re-run):

| Configuration | Decision Rule | Accuracy | Balanced Accuracy | Macro-F1 | Drowsy Recall |
|---|---|---:|---:|---:|---:|
| `A Temporal` (13 features) | Argmax / Nested Threshold | *(populate from `04`)* | *(populate from `04`)* | *(populate from `04`)* | *(populate from `04`)* |
| **`B Temporal` (91 features)** | Argmax | 0.7374 | 0.4862 | 0.4831 | 0.0644 |
| **`B Temporal` (91 features)** | **Nested Threshold** | **0.6816** | **0.5350** | **0.5216** | **0.3180** |
| `C Temporal` (143 features) | Argmax | 0.7550 | 0.4709 | 0.4681 | 0.0263 |
| `C Temporal` (143 features) | Nested Threshold | 0.6895 | 0.5239 | 0.5201 | 0.3100 |

**Key Findings:**
1. Under standard argmax inference, `Drowsy Recall` collapses to `0.0644` (`B Temporal`) and `0.0263` (`C Temporal`) despite high headline accuracy (`0.7374`–`0.7550`).
2. Nested threshold calibration increases `B Temporal` Drowsy Recall nearly **5×** (`0.0644 -> 0.3180`) and lifts Macro-F1 by `+0.0385` (`0.4831 -> 0.5216`), trading `-0.0558` in overall accuracy.
3. Adding orientation and heading signals (`C Temporal`, 143 features) does not improve Macro-F1 over `B Temporal` (`0.5201` vs. `0.5216`), establishing **`B Temporal` (91 features)** as the reference architecture for all subsequent analyses.

![Figure 2: Baseline & Threshold Calibration](figures/fig02_baseline_and_threshold_comparison.png)

**Figure 2:** *(a) Pooled OOF Macro-F1 and Drowsy Recall across Configurations A, B, and C (Base vs. Temporal; Argmax vs. Nested Threshold); (b) Inner-LODO threshold calibration curves across all 6 outer folds for `B Temporal`.*

---

## 5. Robustness Stress Testing & Signal Ablations

All stress tests evaluate the reference `B Temporal` nested-LODO pipeline under controlled perturbations (`scripts/05_robustness/`).

### 5.1 Signal & Axis Ablations (`speed_ablation`, `acceleration_axis_ablation`, `fewer_inputs`)

| Experiment | Setting | Features | Balanced Accuracy | Macro-F1 | Drowsy Recall |
|---|---|---:|---:|---:|---:|
| Reference | `B_TEMPORAL` (Full) | 91 | 0.5350 | 0.5216 | 0.3180 |
| Speed Ablation | `NO_SPEED` | 78 | 0.4936 | 0.4838 | 0.2782 |
| Axis Ablation | `NO_AXIS_X` | 65 | 0.5320 | 0.5195 | 0.2903 |
| Axis Ablation | `NO_AXIS_Y` (Lateral) | 65 | 0.4979 | 0.4932 | **0.1644** |
| Axis Ablation | `NO_AXIS_Z` (Longitudinal) | 65 | **0.4629** | **0.4601** | 0.2779 |
| Feature Reduction | `TOP_40` | 40 | 0.5260 | 0.5210 | 0.2803 |
| Feature Reduction | `TOP_20` | 20 | 0.5059 | 0.5054 | 0.1931 |
| Feature Reduction | `TOP_10` | 10 | 0.5121 | 0.5002 | 0.2294 |

* **Speed is indispensable:** Dropping vehicle speed degrades Macro-F1 by `-0.0378` and Balanced Accuracy by `-0.0414`.
* **Complementary role of inertial axes:** Removing lateral acceleration (`Y`) halves Drowsy Recall (`0.3180 -> 0.1644`), consistent with lane-drifting/weaving signatures of sleepiness. Removing longitudinal acceleration (`Z`) causes the steepest drop in overall Macro-F1 (`-0.0615`), reflecting braking and acceleration dynamics.
* **Feature efficiency:** Pruning from 91 to 40 training-ranked features largely preserves Macro-F1 (`~0.521`) with moderate Drowsy Recall loss, while aggressive pruning to 10–20 features noticeably degrades detection quality.

![Figure 3: Ablations & Feature Efficiency](figures/fig03_ablation_and_feature_efficiency.png)

**Figure 3:** *(a) Speed and X/Y/Z axis ablation impact on Macro-F1, Balanced Accuracy, and Drowsy Recall; (b) feature-efficiency curve from 91 down to 10 features.*

### 5.2 Sensor Noise, Range Shift, Scarcity, Label Noise, Imbalance & Combined Disturbances

* **Acceleration Noise (`05_01_acceleration_noise.py`):** Injecting Gaussian noise (`5%`, `10%`, `20%` of training std) into base signals followed by causal temporal rebuild produces modest Macro-F1 drops (`~0.0056–0.0057` at 10%–20% combined/raw noise), with Kalman-filtered channels offering partial attenuation.
* **Signal Range Shift (`05_04_signal_range_shift.py`):** Median-centered scaling (`0.80×`, `1.20×`, `1.50×`) reveals substantial sensitivity to cross-vehicle/sensor gain shifts—at `1.50×`, Macro-F1 falls to `0.4574` and Drowsy Recall drops to `0.1651` (from `0.3336`), highlighting the need for domain normalization.
* **Training Data Reduction (`05_05_training_data_reduction.py`):** Stratified subsampling down to `25%` leaves Macro-F1 relatively stable (`0.5213 -> 0.5149`), but Drowsy Recall declines monotonically (`0.3336 -> 0.2567`).
* **Symmetric Label Noise (`05_06_label_noise_robustness.py`):** While `5%` training label noise has minor Macro-F1 impact (`0.5230`), `20%` label corruption drops Macro-F1 sharply to `0.4682` and Drowsy Recall to `0.2495`.
* **Class Imbalance (`05_07_class_imbalance.py`):** Downsampling training `Drowsy` examples (`75%`, `50%`, `25%`) confirms that manipulating class ratios alone does not reliably improve unseen-driver Drowsy separation.
* **Combined Multi-Factor Disturbances (`05_10_combined_disturbances.py`):** Simultaneously degrading training volume, Drowsy retention, label cleanliness, sensor noise, and signal scale causes rapid performance collapse under `MODERATE` and `SEVERE` regimes. *(Note: the refactored `05_10_combined_disturbances.py` applies test noise and median-centered scaling to the 7 base signals before recomputing causal rolling windows—update Table 5.2 after running `run_all.py` to replace the legacy direct-perturbation numbers and populate exact `Drowsy F1` values.)*

| Regime | Accuracy | Balanced Accuracy | Macro-F1 | Drowsy Precision | Drowsy Recall | Drowsy F1 |
|---|---:|---:|---:|---:|---:|---:|
| `CLEAN` | 0.6816 | 0.5350 | 0.5216 | 0.2350 | 0.3180 | 0.2703 |
| `COMBINED_MILD` | 0.6921 | 0.4607 | 0.4745 | 0.1522 | 0.1595 | 0.1558* |
| `COMBINED_MODERATE` | 0.4483 | 0.4646 | 0.3532 | 0.1740 | 0.1142 | 0.1379* |
| `COMBINED_SEVERE` | 0.1525 | 0.3304 | 0.1465 | 0.0928 | 0.2983 | 0.1416* |

*\*Harmonic mean computed from reported precision/recall; refresh from `reports/05_robustness/combined_disturbances_pooled_summary.csv` after running the refactored causal-rebuild script.*

![Figure 4: Robustness Stress Tests](figures/fig04_robustness_stress_tests.png)

**Figure 4:** *2×2 stress-test summary: (a) acceleration noise; (b) median-centered signal range scaling; (c) training data scarcity vs. symmetric label noise; (d) multi-factor combined disturbances.*

---

## 6. Weak-Label Ambiguity & Soft-Label Learning

### 6.1 Ambiguity Stratification (`05_09_ambiguous_labels.py`)
Stratifying outer-LODO test samples by the margin between the top two reference ratios ($m = r_{(1)} - r_{(2)}$) demonstrates that samples with clearer behavioral labels (`m > 0.10`, $n = 29,229$, Macro-F1 `0.5205`) are substantially easier to classify than `AMBIGUOUS` (`0.01 < m <= 0.05`, $n = 656$, Macro-F1 `0.4439`) and `VERY_AMBIGUOUS` (`m <= 0.01`, $n = 165$, Macro-F1 `0.4740`) rows.

### 6.2 Hard vs. Soft Label Learning (`06_run_soft_label_learning.py`)
To test whether training directly on continuous normalized behavioral ratios mitigates weak-label noise, multi-output `RandomForestRegressor` models (unweighted and expected-class-weighted) were compared against hard-label `RandomForestClassifier` (excluding the 390 ratio-sum anomaly rows from soft training):

| Model | Accuracy | Balanced Accuracy | Macro-F1 | Drowsy Precision | Drowsy Recall | Drowsy F1 |
|---|---:|---:|---:|---:|---:|---:|
| `HARD_RF` | 0.6816 | **0.5350** | **0.5216** | 0.2350 | **0.3180** | 0.2703 |
| `SOFT_RF_UNWEIGHTED` | 0.7018 | 0.4563 | 0.4695 | 0.2508 | 0.2606 | 0.2556 |
| `SOFT_RF_EXPECTED_WEIGHTED` | **0.7092** | 0.4693 | 0.4845 | **0.2719** | 0.2689 | **0.2704** |

Soft-label models improve overall accuracy and continuous probability calibration (lower soft-target MSE), but underperform `HARD_RF` on cross-driver Macro-F1 and Balanced Accuracy. Hard-label training with nested threshold calibration therefore remains the preferred classification backbone.

![Figure 5: Ambiguity & Soft Labels](figures/fig05_ambiguity_and_soft_labels.png)

**Figure 5:** *(a) Outer-LODO performance across weak-label ambiguity bins; (b) Hard RF vs. Soft RF (Unweighted and Expected-Weighted) classification metrics and soft-target MSE.*

---

## 7. Uncertainty Estimation & Selective Prediction

In safety-adjacent monitoring, flagging low-confidence windows as `Uncertain` can prevent misleading alerts. Three uncertainty estimators—**Max Probability** ($1 - \max_c p_c$), **Probability Margin** ($1 - (p_{(1)} - p_{(2)})$), and **Normalized Predictive Entropy** ($-\sum_c p_c \log p_c / \log 3$)—were calibrated via inner-LODO quantiles at target coverages of `90%`, `80%`, `70%`, `60%`, and `50%` (`scripts/07_run_uncertainty_abstention.py`).

At ~70% target coverage:

| Uncertainty Estimator | Actual Coverage | Accuracy | Balanced Accuracy | Macro-F1 | Drowsy Recall | Drowsy F1 |
|---|---:|---:|---:|---:|---:|---:|
| `NO_ABSTENTION` (Baseline) | 1.0000 | 0.6816 | 0.5350 | 0.5216 | 0.3180 | 0.2703 |
| `MAX_PROBABILITY` | 0.6906 | 0.7530 | 0.5314 | 0.5335 | 0.1823 | 0.2027 |
| `PROBABILITY_MARGIN` | 0.6922 | **0.7628** | 0.5141 | 0.5216 | 0.1460 | 0.1746 |
| **`PREDICTIVE_ENTROPY`** | 0.6825 | 0.7115 | **0.5806** | **0.5585** | **0.3357** | **0.2930** |

**Key Insight:** While Max Probability and Margin maximize raw accuracy primarily by rejecting uncertain minority-class (`Drowsy`) predictions (collapsing Drowsy Recall to `0.1460`–`0.1823`), **Predictive Entropy** simultaneously improves Balanced Accuracy (`+0.0456`), Macro-F1 (`+0.0369`), Drowsy Recall (`+0.0177`), and Drowsy F1 (`+0.0227`) on the accepted `68.25%` subset.

![Figure 6: Uncertainty Abstention Curves](figures/fig06_uncertainty_abstention_curves.png)

**Figure 6:** *Risk–coverage curves comparing Predictive Entropy, Max Probability, and Probability Margin from 100% down to ~50% coverage on (a) Macro-F1 and (b) Drowsy Recall.*

---

## 8. Explainability & Permutation Importance

Outer-LODO permutation importance (`scripts/08_run_explainability.py`, 5 repeats per fold) measures performance drops when individual features or complete base-signal groups (signal + all 12 rolling stats) are randomly shuffled on the unseen test driver:

| Rank | Base Signal Group | Mean Macro-F1 Drop | Mean Balanced Acc Drop | Mean Drowsy Recall Drop |
|---:|---|---:|---:|---:|
| 1 | `Speed (km/h)` | 0.0696 | 0.0826 | 0.0876 |
| 2 | `KF Acceleration Z (Gs)` | 0.0690 | 0.0937 | 0.0902 |
| 3 | `Raw Acceleration Z (Gs)` | 0.0319 | 0.0615 | **0.1109** |
| 4 | `KF Acceleration Y (Gs)` | 0.0147 | 0.0213 | 0.0710 |
| 5 | `KF Acceleration X (Gs)` | 0.0082 | 0.0145 | *(negative/near-zero; refresh from CSV)* |
| 6 | `Raw Acceleration X (Gs)` | 0.0029 | 0.0081 | *(negative/near-zero; refresh from CSV)* |
| 7 | `Raw Acceleration Y (Gs)` | 0.0020 | 0.0085 | *(negative/near-zero; refresh from CSV)* |

The model relies on physically meaningful, complementary kinematic cues—primarily **speed**, **longitudinal acceleration (`Z`, both KF and raw)**, and **Kalman-filtered lateral acceleration (`Y`)**—rather than spurious single-channel artifacts.

![Figure 7: Permutation Importance](figures/fig07_permutation_importance.png)

**Figure 7:** *(a) Base signal-group permutation drops (Macro-F1 ± std and Drowsy Recall); (b) Top 15 individual temporal/base features ranked by Macro-F1 drop.*

---

## 9. Classification Error Analysis

Evaluating pooled outer-LODO predictions (`scripts/09_run_error_analysis.py`) exposes where residual errors concentrate:

| Reference Class | Total Samples | Correct | Incorrect | Class Error Rate |
|---|---:|---:|---:|---:|
| `Normal` | 22,929 | 17,370 | 5,559 | 24.24% |
| `Drowsy` | 2,890 | 931 | 1,959 | **67.79%** |
| `Aggressive` | 5,090 | 2,710 | 2,380 | 46.76% |

Crucially, the mean maximum predicted probability on misclassified `Drowsy` samples is `0.6993`. Many errors are therefore **confident misclassifications** rather than borderline low-confidence decisions, driven by cross-driver style overlap and kinematic ambiguity between calm normal cruising and mild drowsiness.

![Figure 8: Error Analysis & Confusion Matrix](figures/fig08_error_analysis_and_confusion.png)

**Figure 8:** *(a) Row-normalized outer-LODO confusion matrix with raw sample counts; (b) per-class error rate juxtaposed with mean max probability on misclassified samples.*

---

## 10. Temporal Consistency & Nested Causal Post-Processing

Across `30,857` valid adjacent temporal pairs (`time_gap <= 1.5 s`), raw frame-by-frame threshold predictions produce `2,113` state transitions versus only `230` true reference transitions (~9.2× excess switching jitter).

To suppress chattering without test leakage, `scripts/10_run_temporal_postprocessing.py` selects among causal **Majority** (`w ∈ {3, 5, 7}`), **Minimum Persistence** (`k ∈ {2, 3, 5}`), and **Drowsy Hysteresis** (`Δ ∈ {0.02, 0.05, 0.10}`) filters inside the inner LODO loop:

| Metric | Nested Baseline | Nested Selected Post-Processing | Effect |
|---|---:|---:|---|
| Accuracy | 0.6808 | **0.6870** | `+0.0062` |
| Balanced Accuracy | 0.5349 | 0.5341 | `-0.0008` |
| Macro-F1 | 0.5212 | **0.5231** | `+0.0019` |
| Drowsy Precision | 0.2337 | **0.2434** | `+0.0097` |
| Drowsy Recall | **0.3190** | 0.3073 | `-0.0117` |
| Drowsy F1 | 0.2697 | **0.2716** | `+0.0019` |
| Drowsy False Alarm Rate | 0.1079 | **0.0985** | `-0.0094` |
| Predicted Transitions | 2,096 | **1,008** | **-51.9%** |
| False Switches | 2,074 | **994** | **-52.1%** |
| Prediction Switch Rate | 0.0679 | **0.0327** | **-51.8%** |

Causal post-processing halves false switches and lowers the Drowsy false alarm rate while preserving Macro-F1, at the cost of a small Drowsy Recall reduction (`-0.0117`) and slightly delayed transition onset. Optimal filter choices vary across folds (Hysteresis vs. Persistence), reflecting driver-specific temporal dynamics.

![Figure 9: Temporal Post-Processing](figures/fig09_temporal_postprocessing.png)

**Figure 9:** *(a) Pooled OOF accuracy–stability trade-off before vs. after nested post-processing; (b) per-driver switch-rate reduction annotated with each outer fold's nested-selected filter.*

---

## 11. Software Replay Prototype & Runtime Telemetry

To demonstrate end-to-end chronological inference on unseen drivers, `prototype/replay_app.py` trains (and caches via `joblib`) a leakage-free outer-LODO `B Temporal` model bundle and replays any held-out segment across five synchronized panels:
1. Vehicle kinematics (`Speed` + 3-axis KF acceleration)
2. Class probability trajectories (`Normal`, `Drowsy`, `Aggressive`) + calibrated Drowsy threshold
3. Reference vs. raw threshold vs. causal post-processed state timeline + confirmed Drowsy warnings
4. Predictive entropy trajectory + inner-OOF abstention band (`Uncertain`)
5. Outer-fold signal-group importance + live CPU inference latency (`ms/sample`) and compressed model footprint (`MB`)

![Figure 10: Trip Replay Prototype](figures/fig10_replay_prototype.png)

**Figure 10:** *Chronological trip-replay dashboard for held-out driver `D1`, segment `5` (generated by `python prototype/replay_app.py --driver D1 --segment 5 --save-png results/figures/fig10_replay_prototype.png`).*

---

## 12. Limitations, Reproducibility & Conclusion

### 12.1 Key Limitations
1. **Weak Reference Labels:** DriveSafe ratios are heuristic proxies rather than physiological ground truth.
2. **Small Driver Cohort ($N = 6$):** Nested LODO validates unseen-driver generalization within the six-driver cohort, not broad population-level deployment.
3. **High Drowsy Error Rate:** `Drowsy` remains the hardest class (`67.79%` error rate), with confident misclassifications under overlapping kinematic conditions.
4. **Distribution Shift Sensitivity:** Performance drops sharply under `1.50×` signal scaling and severe multi-factor disturbances, pointing to domain-adaptive normalization as a key next step.
5. **Independent Component Evaluation:** Threshold calibration, entropy abstention, and temporal post-processing were evaluated as distinct modules; joint end-to-end calibration of all three simultaneously remains future work.

### 12.2 Reproducibility & Refactored Pipeline Guarantees
All experiments are orchestrated via `python run_all.py` with a single shared `src/` package guaranteeing canonical feature ordering, unified inner-LODO threshold selection, strictly causal rolling features, and physically consistent combined disturbances.

### 12.3 Conclusion
Non-visual vehicle kinematics—specifically speed combined with causal temporal statistics of 3-axis raw and Kalman-filtered acceleration—contain substantial signal for distinguishing driving behavioral states across unseen drivers. Combining nested threshold calibration, predictive-entropy abstention, and causal temporal post-processing yields measurable gains in Drowsy sensitivity, accepted-subset reliability, and temporal stability. However, persistent Drowsy misclassification and vulnerability to severe distribution shifts confirm that non-visual kinematic models should currently be treated as auditable research baselines or complementary signals rather than standalone automotive drowsiness safety systems.

---

## References

1. E. Romera, L. M. Bergasa, and R. Arroyo, *"Need Data for Driver Behaviour Analysis? Presenting the Public UAH-DriveSet,"* in **Proc. IEEE International Conference on Intelligent Transportation Systems (ITSC)**, 2016.
2. Processed merged UAH-DriveSet CSV repository: [https://github.com/geraldowibowo/Driver_Behavior](https://github.com/geraldowibowo/Driver_Behavior)
