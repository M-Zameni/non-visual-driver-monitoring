"""Generate publication-grade scientific report figures from experiment CSVs.

Saves high-resolution (300 DPI) PNG figures into `results/figures/` so they can
be embedded directly into `docs/technical_report.md` and GitHub `README.md`.
Gracefully skips any figure whose upstream report CSV has not been generated yet.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CLASSES, DRIVER_COL, DRIVERS, FIGURES_DIR, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.reporting import print_completion_report

# Consistent publication palette
PALETTE = {
    "Normal": "#2E7D32",
    "Drowsy": "#D84315",
    "Aggressive": "#1565C0",
    "macro_f1": "#0F172A",
    "balanced_accuracy": "#0284C7",
    "drowsy_recall": "#EA580C",
    "drowsy_precision": "#7C3AED",
    "drowsy_f1": "#DB2777",
    "accuracy": "#059669",
}

SIGNAL_SHORT_NAMES = {
    "Speed (km/h)": "Speed",
    "Acceleration in X (Gs)": "Raw Acc X",
    "Acceleration in Y (Gs)": "Raw Acc Y",
    "Acceleration in Z (Gs)": "Raw Acc Z",
    "Acceleration in X filtered by KF (Gs)": "KF Acc X",
    "Acceleration in Y filtered by KF (Gs)": "KF Acc Y",
    "Acceleration in Z filtered by KF (Gs)": "KF Acc Z",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "legend.framealpha": 0.9,
})


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [GENERATED] {out_path.name}")
    return out_path


def fig01_dataset_distribution(data_path: Path, out_dir: Path) -> Optional[Path]:
    if not data_path.exists():
        print(f"  [SKIP] fig01: missing {data_path}")
        return None
    df = pd.read_csv(data_path, usecols=[DRIVER_COL, TARGET_COL])
    ct = pd.crosstab(df[DRIVER_COL], df[TARGET_COL]).reindex(index=DRIVERS, columns=CLASSES, fill_value=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.8, 1.0]})

    bottom = np.zeros(len(DRIVERS))
    x = np.arange(len(DRIVERS))
    for cls in CLASSES:
        vals = ct[cls].to_numpy()
        ax1.bar(x, vals, bottom=bottom, label=cls, color=PALETTE[cls], alpha=0.88, width=0.62)
        bottom += vals
    for i, total in enumerate(bottom):
        ax1.text(i, total + 80, f"{int(total):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(DRIVERS)
    ax1.set_ylabel("Usable Samples")
    ax1.set_title("(a) Class Distribution per Driver")
    ax1.legend(loc="upper right")
    ax1.set_ylim(0, bottom.max() * 1.15)

    totals = ct.sum(axis=0)
    pcts = 100.0 * totals / totals.sum()
    bars = ax2.bar(CLASSES, totals.to_numpy(), color=[PALETTE[c] for c in CLASSES], alpha=0.88, width=0.55)
    for bar, cnt, pct in zip(bars, totals.to_numpy(), pcts.to_numpy()):
        ax2.text(bar.get_x() + bar.get_width() / 2, cnt + totals.max() * 0.02, f"{int(cnt):,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Total Samples")
    ax2.set_title(f"(b) Overall Class Balance (N = {int(totals.sum()):,})")
    ax2.set_ylim(0, totals.max() * 1.22)

    fig.suptitle("Figure 1: Processed UAH-DriveSet Class & Driver Distribution", fontsize=12, fontweight="bold", y=1.02)
    return _save_fig(fig, out_dir / "fig01_dataset_class_distribution.png")


def fig02_baseline_and_threshold(reports_dir: Path, out_dir: Path) -> Optional[Path]:
    pooled_p = reports_dir / "04_threshold_calibration" / "05_nested_threshold_pooled_summary.csv"
    curves_p = reports_dir / "04_threshold_calibration" / "03_nested_threshold_curves.csv"
    if not pooled_p.exists() or not curves_p.exists():
        print("  [SKIP] fig02: run 04_run_threshold_calibration.py first.")
        return None

    pooled = pd.read_csv(pooled_p)
    curves = pd.read_csv(curves_p)

    order = [
        ("A_Speed_BASE", "A Base"),
        ("A_Speed_TEMPORAL", "A Temp"),
        ("B_Speed_Raw_Filtered_Accel_BASE", "B Base"),
        ("B_Speed_Raw_Filtered_Accel_TEMPORAL", "B Temp"),
        ("C_All_Signals_BASE", "C Base"),
        ("C_All_Signals_TEMPORAL", "C Temp"),
    ]
    present = [(k, lbl) for k, lbl in order if k in set(pooled["feature_set"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(present))
    w = 0.20
    arg = pooled[pooled["decision"] == "argmax"].set_index("feature_set")
    cal = pooled[pooled["decision"] == "nested_threshold"].set_index("feature_set")

    ax1.bar(x - 1.5 * w, [arg.loc[k, "macro_f1"] for k, _ in present], w, label="Macro-F1 (Argmax)", color="#94A3B8")
    ax1.bar(x - 0.5 * w, [cal.loc[k, "macro_f1"] for k, _ in present], w, label="Macro-F1 (Nested Th)", color=PALETTE["macro_f1"])
    ax1.bar(x + 0.5 * w, [arg.loc[k, "drowsy_recall"] for k, _ in present], w, label="Drowsy Recall (Argmax)", color="#FDBA74")
    ax1.bar(x + 1.5 * w, [cal.loc[k, "drowsy_recall"] for k, _ in present], w, label="Drowsy Recall (Nested Th)", color=PALETTE["drowsy_recall"])

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in present])
    ax1.set_ylabel("Pooled OOF Score")
    ax1.set_ylim(0, 0.75)
    ax1.set_title("(a) Configurations A/B/C: Argmax vs. Nested Threshold")
    ax1.legend(loc="upper left", fontsize=8, ncol=2)

    b_curves = curves[curves["feature_set"] == "B_Speed_Raw_Filtered_Accel_TEMPORAL"]
    cmap = plt.cm.tab10(np.linspace(0, 0.6, len(DRIVERS)))
    for drv, color in zip(DRIVERS, cmap):
        sub = b_curves[b_curves["test_driver"] == drv].sort_values("threshold")
        if sub.empty:
            continue
        ax2.plot(sub["threshold"], sub["mean_inner_macro_f1"], lw=1.4, color=color, alpha=0.85, label=f"Held-out {drv}")
        best_row = sub.loc[sub["selection_score"].idxmax()]
        ax2.scatter([best_row["threshold"]], [best_row["mean_inner_macro_f1"]], color=color, s=30, zorder=5)

    ax2.set_xlabel("Drowsy Probability Threshold")
    ax2.set_ylabel("Mean Inner-LODO Macro-F1")
    ax2.set_title("(b) Inner-LODO Calibration Curves (B Temporal)")
    ax2.legend(loc="lower right", fontsize=8, ncol=2)

    fig.suptitle("Figure 2: Feature Configuration Comparison & Nested Threshold Calibration", fontsize=12, fontweight="bold", y=1.02)
    return _save_fig(fig, out_dir / "fig02_baseline_and_threshold_comparison.png")


def fig03_ablation_and_feature_efficiency(reports_dir: Path, out_dir: Path) -> Optional[Path]:
    spd_p = reports_dir / "05_robustness" / "speed_ablation_pooled_summary.csv"
    axis_p = reports_dir / "05_robustness" / "acceleration_axis_ablation_pooled_summary.csv"
    few_p = reports_dir / "05_robustness" / "fewer_inputs_pooled_summary.csv"
    if not (spd_p.exists() and axis_p.exists() and few_p.exists()):
        print("  [SKIP] fig03: run speed_ablation, acceleration_axis_ablation, and fewer_inputs first.")
        return None

    spd = pd.read_csv(spd_p).set_index("configuration")
    axis = pd.read_csv(axis_p).set_index("configuration")
    few = pd.read_csv(few_p).set_index("scenario")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    ablation_rows = [
        ("Full B\n(91)", axis.loc["B_TEMPORAL"]),
        ("No Speed\n(78)", spd.loc["B_TEMPORAL_NO_SPEED"]),
        ("No Axis X\n(65)", axis.loc["B_TEMPORAL_NO_AXIS_X"]),
        ("No Axis Y\n(65)", axis.loc["B_TEMPORAL_NO_AXIS_Y"]),
        ("No Axis Z\n(65)", axis.loc["B_TEMPORAL_NO_AXIS_Z"]),
    ]
    x = np.arange(len(ablation_rows))
    w = 0.25
    ax1.bar(x - w, [r["macro_f1"] for _, r in ablation_rows], w, label="Macro-F1", color=PALETTE["macro_f1"])
    ax1.bar(x, [r["balanced_accuracy"] for _, r in ablation_rows], w, label="Balanced Acc", color=PALETTE["balanced_accuracy"])
    ax1.bar(x + w, [r["drowsy_recall"] for _, r in ablation_rows], w, label="Drowsy Recall", color=PALETTE["drowsy_recall"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in ablation_rows])
    ax1.set_ylabel("Pooled OOF Score")
    ax1.set_ylim(0, 0.70)
    ax1.set_title("(a) Speed & Acceleration Axis Ablations")
    ax1.legend(loc="upper right", fontsize=8)

    few_order = [("FULL_91", 91), ("TOP_40", 40), ("TOP_20", 20), ("TOP_10", 10)]
    xs = [k for _, k in few_order]
    ax2.plot(xs, [few.loc[s, "macro_f1"] for s, _ in few_order], "o-", lw=2, color=PALETTE["macro_f1"], label="Macro-F1")
    ax2.plot(xs, [few.loc[s, "balanced_accuracy"] for s, _ in few_order], "s-", lw=2, color=PALETTE["balanced_accuracy"], label="Balanced Acc")
    ax2.plot(xs, [few.loc[s, "drowsy_recall"] for s, _ in few_order], "^-", lw=2, color=PALETTE["drowsy_recall"], label="Drowsy Recall")
    ax2.invert_xaxis()
    ax2.set_xticks(xs)
    ax2.set_xlabel("Number of Retained Features (Descending)")
    ax2.set_ylabel("Pooled OOF Score")
    ax2.set_ylim(0, 0.70)
    ax2.set_title("(b) Feature Efficiency via Training-Only RF Ranking")
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.suptitle("Figure 3: Signal Dependency Ablations & Input Feature Reduction", fontsize=12, fontweight="bold", y=1.02)
    return _save_fig(fig, out_dir / "fig03_ablation_and_feature_efficiency.png")


def fig04_robustness_stress_tests(reports_dir: Path, out_dir: Path) -> Optional[Path]:
    rob = reports_dir / "05_robustness"
    req = [
        rob / "acceleration_noise_pooled_summary.csv",
        rob / "signal_range_shift_pooled_summary.csv",
        rob / "training_data_reduction_pooled_summary.csv",
        rob / "label_noise_pooled_summary.csv",
        rob / "combined_disturbances_pooled_summary.csv",
    ]
    if not all(p.exists() for p in req):
        print("  [SKIP] fig04: run acceleration_noise, signal_range_shift, training_data_reduction, label_noise, and combined_disturbances first.")
        return None

    noise = pd.read_csv(req[0]).set_index("condition")
    scale = pd.read_csv(req[1]).set_index("scenario")
    dred = pd.read_csv(req[2]).set_index("scenario")
    lnoise = pd.read_csv(req[3]).set_index("scenario")
    comb = pd.read_csv(req[4]).set_index("scenario")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    # (a) Acceleration noise
    ax = axes[0, 0]
    levels = [0, 5, 10, 20]
    clean_f1 = noise.loc["CLEAN", "macro_f1"]
    for scen, lbl, col in [("RAW_ONLY", "Raw Accel Noise", "#D84315"), ("KF_ONLY", "KF Accel Noise", "#0284C7"), ("RAW_KF", "Combined Raw+KF", "#0F172A")]:
        ys = [clean_f1] + [noise.loc[f"{scen}_{lvl}", "macro_f1"] for lvl in [5, 10, 20]]
        ax.plot(levels, ys, "o-", lw=1.8, color=col, label=lbl)
    ax.set_xticks(levels)
    ax.set_xticklabels(["0%", "5%", "10%", "20%"])
    ax.set_xlabel("Gaussian Noise Intensity (% of Train Std)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("(a) Acceleration Sensor Noise")
    ax.legend(fontsize=8)

    # (b) Signal range shift
    ax = axes[0, 1]
    sc_order = [("SCALE_080", "0.80x"), ("CLEAN", "1.00x"), ("SCALE_120", "1.20x"), ("SCALE_150", "1.50x")]
    xs = np.arange(len(sc_order))
    ax.plot(xs, [scale.loc[k, "macro_f1"] for k, _ in sc_order], "o-", lw=2, color=PALETTE["macro_f1"], label="Macro-F1")
    ax.plot(xs, [scale.loc[k, "balanced_accuracy"] for k, _ in sc_order], "s-", lw=2, color=PALETTE["balanced_accuracy"], label="Balanced Acc")
    ax.plot(xs, [scale.loc[k, "drowsy_recall"] for k, _ in sc_order], "^-", lw=2, color=PALETTE["drowsy_recall"], label="Drowsy Recall")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in sc_order])
    ax.set_xlabel("Median-Centered Signal Scale Factor")
    ax.set_ylabel("Pooled OOF Score")
    ax.set_title("(b) Signal Range Distribution Shift")
    ax.legend(fontsize=8)

    # (c) Data reduction & Label noise
    ax = axes[1, 0]
    dr_order = [("DATA_100", "100%"), ("DATA_075", "75%"), ("DATA_050", "50%"), ("DATA_025", "25%")]
    ln_order = [("CLEAN", "0%"), ("NOISE_05", "5%"), ("NOISE_10", "10%"), ("NOISE_20", "20%")]
    xs = np.arange(4)
    ax.plot(xs, [dred.loc[k, "macro_f1"] for k, _ in dr_order], "o-", lw=1.8, color="#0284C7", label="Data Reduction (Macro-F1)")
    ax.plot(xs, [dred.loc[k, "drowsy_recall"] for k, _ in dr_order], "o--", lw=1.4, color="#38BDF8", label="Data Reduction (Drowsy Recall)")
    ax.plot(xs, [lnoise.loc[k, "macro_f1"] for k, _ in ln_order], "s-", lw=1.8, color="#D84315", label="Label Noise (Macro-F1)")
    ax.plot(xs, [lnoise.loc[k, "drowsy_recall"] for k, _ in ln_order], "s--", lw=1.4, color="#FB923C", label="Label Noise (Drowsy Recall)")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Clean / 100%", "5% / 75%", "10% / 50%", "20% / 25%"])
    ax.set_xlabel("Severity (Label Noise Rate / Retained Train Data)")
    ax.set_ylabel("Pooled OOF Score")
    ax.set_title("(c) Training Data Scarcity vs. Label Noise")
    ax.legend(fontsize=7.5, loc="lower left")

    # (d) Combined disturbances
    ax = axes[1, 1]
    c_order = [("CLEAN", "Clean"), ("COMBINED_MILD", "Mild"), ("COMBINED_MODERATE", "Moderate"), ("COMBINED_SEVERE", "Severe")]
    xs = np.arange(len(c_order))
    for metric, lbl in [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced Acc"), ("macro_f1", "Macro-F1"), ("drowsy_precision", "Drowsy Prec"), ("drowsy_recall", "Drowsy Recall")]:
        ax.plot(xs, [comb.loc[k, metric] for k, _ in c_order], "o-", lw=1.8, color=PALETTE[metric], label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in c_order])
    ax.set_xlabel("Combined Disturbance Regime")
    ax.set_ylabel("Pooled OOF Score")
    ax.set_ylim(0, 0.80)
    ax.set_title("(d) Multi-Factor Combined Disturbances")
    ax.legend(fontsize=7.8, ncol=2)

    fig.suptitle("Figure 4: Robustness Stress Tests Under Noise, Shift, Scarcity & Combined Disturbances", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir / "fig04_robustness_stress_tests.png")


def fig05_ambiguity_and_soft_labels(reports_dir: Path, out_dir: Path) -> Optional[Path]:
    amb_p = reports_dir / "05_robustness" / "ambiguous_labels_pooled_summary.csv"
    soft_p = reports_dir / "06_soft_label_learning" / "05_soft_label_pooled_summary.csv"
    if not (amb_p.exists() and soft_p.exists()):
        print("  [SKIP] fig05: run ambiguous_labels and 06_run_soft_label_learning.py first.")
        return None

    amb = pd.read_csv(amb_p).set_index("scenario")
    soft = pd.read_csv(soft_p).set_index("model")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    bins = ["VERY_AMBIGUOUS", "AMBIGUOUS", "MODERATE", "CLEARER"]
    present_bins = [b for b in bins if b in amb.index]
    x = np.arange(len(present_bins))
    w = 0.25
    ax1.bar(x - w, [amb.loc[b, "macro_f1"] for b in present_bins], w, label="Macro-F1", color=PALETTE["macro_f1"])
    ax1.bar(x, [amb.loc[b, "balanced_accuracy"] for b in present_bins], w, label="Balanced Acc", color=PALETTE["balanced_accuracy"])
    ax1.bar(x + w, [amb.loc[b, "drowsy_recall"] for b in present_bins], w, label="Drowsy Recall", color=PALETTE["drowsy_recall"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{b.replace('_', ' ').title()}\n(n={int(amb.loc[b, 'n_samples']):,})" for b in present_bins], fontsize=8)
    ax1.set_ylabel("Pooled OOF Score")
    ax1.set_ylim(0, 0.72)
    ax1.set_title("(a) Performance by Weak-Label Ambiguity Margin")
    ax1.legend(fontsize=8)

    models = [("HARD_RF", "Hard RF"), ("SOFT_RF_UNWEIGHTED", "Soft RF\n(Unweighted)"), ("SOFT_RF_EXPECTED_WEIGHTED", "Soft RF\n(Expected W.)")]
    x2 = np.arange(len(models))
    w2 = 0.20
    ax2.bar(x2 - 1.5 * w2, [soft.loc[m, "accuracy"] for m, _ in models], w2, label="Accuracy", color=PALETTE["accuracy"])
    ax2.bar(x2 - 0.5 * w2, [soft.loc[m, "balanced_accuracy"] for m, _ in models], w2, label="Balanced Acc", color=PALETTE["balanced_accuracy"])
    ax2.bar(x2 + 0.5 * w2, [soft.loc[m, "macro_f1"] for m, _ in models], w2, label="Macro-F1", color=PALETTE["macro_f1"])
    ax2.bar(x2 + 1.5 * w2, [soft.loc[m, "drowsy_f1"] for m, _ in models], w2, label="Drowsy F1", color=PALETTE["drowsy_f1"])
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{lbl}\n(MSE={soft.loc[m, 'soft_target_mse']:.4f})" for m, lbl in models], fontsize=8)
    ax2.set_ylabel("Pooled OOF Score")
    ax2.set_ylim(0, 0.85)
    ax2.set_title("(b) Hard-Label vs. Soft-Label Learning")
    ax2.legend(fontsize=8, ncol=2)

    fig.suptitle("Figure 5: Weak-Label Ambiguity & Hard vs. Soft Label Learning", fontsize=12, fontweight="bold", y=1.02)
    return _save_fig(fig, out_dir / "fig05_ambiguity_and_soft_labels.png")


def fig06_uncertainty_abstention(reports_dir: Path, out_dir: Path) -> Optional[Path]:
    unc_p = reports_dir / "07_uncertainty_abstention" / "05_uncertainty_pooled_summary.csv"
    if not unc_p.exists():
        print("  [SKIP] fig06: run 07_run_uncertainty_abstention.py first.")
        return None

    df = pd.read_csv(unc_p)
    base = df[df["method"] == "NO_ABSTENTION"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    method_styles = [
        ("PREDICTIVE_ENTROPY", "Predictive Entropy", "#6D28D9", "o-"),
        ("MAX_PROBABILITY", "Max Probability", "#0284C7", "s-"),
        ("PROBABILITY_MARGIN", "Probability Margin", "#EA580C", "^-"),
    ]

    for method, lbl, col, fmt in method_styles:
        sub = df[df["method"] == method].sort_values("actual_coverage", ascending=False)
        covs = sub["actual_coverage"].to_numpy() * 100.0
        f1s = sub["macro_f1"].to_numpy()
        drec = sub["drowsy_recall"].to_numpy()
        if not base.empty:
            covs = np.concatenate([[100.0], covs])
            f1s = np.concatenate([[base["macro_f1"].iloc[0]], f1s])
            drec = np.concatenate([[base["drowsy_recall"].iloc[0]], drec])
        ax1.plot(covs, f1s, fmt, lw=2, color=col, label=lbl)
        ax2.plot(covs, drec, fmt, lw=2, color=col, label=lbl)

    for ax in (ax1, ax2):
        ax.invert_xaxis()
        ax.set_xlabel("Actual Coverage (% Accepted Samples)")
        ax.legend(fontsize=8.5)
    ax1.set_ylabel("Macro-F1 on Accepted Subset")
    ax1.set_title("(a) Selective Macro-F1 vs. Coverage")
    ax2.set_ylabel("Drowsy Recall on Accepted Subset")
    ax2.set_title("(b) Selective Drowsy Recall vs. Coverage")

    fig.suptitle("Figure 6: Uncertainty Estimation & Selective Prediction (Risk–Coverage Curves)", fontsize=12, fontweight="bold", y=1.02)
    return _save_fig(fig, out_dir / "fig06_uncertainty_abstention_curves.png")


def fig07_permutation_importance(reports_dir: Path, out_dir: Path) -> Optional[Path]:
    grp_p = reports_dir / "08_explainability" / "05_signal_group_importance_summary.csv"
    ind_p = reports_dir / "08_explainability" / "04_individual_feature_importance_summary.csv"
    if not (grp_p.exists() and ind_p.exists()):
        print("  [SKIP] fig07: run 08_run_explainability.py first.")
        return None

    grp = pd.read_csv(grp_p).sort_values("mean_macro_f1_drop", ascending=True)
    ind = pd.read_csv(ind_p).head(15).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    y1 = np.arange(len(grp))
    h = 0.35
    ax1.barh(y1 + h / 2, grp["mean_macro_f1_drop"], h, xerr=grp["std_macro_f1_drop"].fillna(0), color=PALETTE["macro_f1"], label="Macro-F1 Drop", alpha=0.9, capsize=2.5)
    ax1.barh(y1 - h / 2, grp["mean_drowsy_recall_drop"], h, color=PALETTE["drowsy_recall"], label="Drowsy Recall Drop", alpha=0.85)
    ax1.axvline(0.0, color="#64748B", lw=1.0)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([SIGNAL_SHORT_NAMES.get(s, s) for s in grp["feature_or_group"]])
    ax1.set_xlabel("Mean Performance Drop After Permutation")
    ax1.set_title("(a) Base Signal Group Importance")
    ax1.legend(loc="lower right", fontsize=8)

    short_ind = []
    for f in ind["feature_or_group"]:
        s = str(f)
        for full_k, short_k in SIGNAL_SHORT_NAMES.items():
            if s.startswith(full_k):
                s = s.replace(full_k, short_k, 1)
                break
        short_ind.append(s.replace("__", " "))

    ax2.barh(np.arange(len(ind)), ind["mean_macro_f1_drop"], color="#334155", alpha=0.88)
    ax2.axvline(0.0, color="#64748B", lw=1.0)
    ax2.set_yticks(np.arange(len(ind)))
    ax2.set_yticklabels(short_ind, fontsize=8)
    ax2.set_xlabel("Mean Macro-F1 Drop After Permutation")
    ax2.set_title("(b) Top 15 Individual Features")

    fig.suptitle("Figure 7: Outer-LODO Permutation Feature & Signal-Group Importance", fontsize=12, fontweight="bold", y=1.02)
    return _save_fig(fig, out_dir / "fig07_permutation_importance.png")


def fig08_error_analysis(reports_dir: Path, out_dir: Path) -> Optional[Path]:
    cm_p = reports_dir / "09_error_analysis" / "05_error_confusion_matrix.csv"
    cls_p = reports_dir / "09_error_analysis" / "03_error_class_summary.csv"
    if not (cm_p.exists() and cls_p.exists()):
        print("  [SKIP] fig08: run 09_run_error_analysis.py first.")
        return None

    cm_df = pd.read_csv(cm_p, index_col=0)
    cls_df = pd.read_csv(cls_p).set_index("true_class").reindex(CLASSES)

    cm_vals = cm_df.to_numpy(dtype=float)
    row_sums = np.maximum(cm_vals.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm_vals / row_sums

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.1, 1.0]})

    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(len(CLASSES)))
    ax1.set_yticks(range(len(CLASSES)))
    ax1.set_xticklabels(CLASSES)
    ax1.set_yticklabels(CLASSES)
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("Reference Class")
    ax1.set_title("(a) Outer-LODO Confusion Matrix (Row-Normalized)")
    ax1.grid(False)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            txt_col = "white" if cm_norm[i, j] > 0.55 else "#0F172A"
            ax1.text(j, i, f"{cm_norm[i, j] * 100:.1f}%\n({int(cm_vals[i, j]):,})", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    x = np.arange(len(CLASSES))
    w = 0.34
    ax2.bar(x - w / 2, cls_df["class_error_rate"], w, color="#DC2626", alpha=0.85, label="Class Error Rate")
    ax2.bar(x + w / 2, cls_df["mean_max_probability_on_errors"], w, color="#475569", alpha=0.85, label="Mean Max Prob on Errors")
    for i, cls in enumerate(CLASSES):
        ax2.text(i - w / 2, cls_df.loc[cls, "class_error_rate"] + 0.02, f"{cls_df.loc[cls, 'class_error_rate']:.1%}", ha="center", fontsize=8.2)
        ax2.text(i + w / 2, cls_df.loc[cls, "mean_max_probability_on_errors"] + 0.02, f"{cls_df.loc[cls, 'mean_max_probability_on_errors']:.2f}", ha="center", fontsize=8.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASSES)
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("Rate / Probability")
    ax2.set_title("(b) Error Rate & Overconfidence per Class")
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle("Figure 8: Classification Confusion Matrix & Error Confidence Analysis", fontsize=12, fontweight="bold", y=1.02)
    return _save_fig(fig, out_dir / "fig08_error_analysis_and_confusion.png")


def fig09_temporal_postprocessing(reports_dir: Path, out_dir: Path) -> Optional[Path]:
    pool_p = reports_dir / "10_temporal_postprocessing" / "03_nested_postprocessing_pooled_summary.csv"
    fold_p = reports_dir / "10_temporal_postprocessing" / "01_nested_postprocessing_fold_results.csv"
    if not (pool_p.exists() and fold_p.exists()):
        print("  [SKIP] fig09: run 10_run_temporal_postprocessing.py first.")
        return None

    pool = pd.read_csv(pool_p).set_index("variant")
    fold = pd.read_csv(fold_p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5))

    metrics = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Bal. Acc"),
        ("macro_f1", "Macro-F1"),
        ("drowsy_precision", "Drowsy\nPrec"),
        ("drowsy_recall", "Drowsy\nRecall"),
        ("drowsy_false_alarm_rate", "Drowsy\nFAR"),
        ("prediction_switch_rate", "Switch\nRate"),
    ]
    x = np.arange(len(metrics))
    w = 0.35
    ax1.bar(x - w / 2, [pool.loc["NESTED_BASELINE", m] for m, _ in metrics], w, label="Before (Baseline)", color="#94A3B8")
    ax1.bar(x + w / 2, [pool.loc["NESTED_SELECTED", m] for m, _ in metrics], w, label="After (Nested Selected)", color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics], fontsize=8.3)
    ax1.set_ylabel("Pooled OOF Value")
    ax1.set_ylim(0, 0.85)
    ax1.set_title("(a) Accuracy–Stability Trade-off (Pooled OOF)")
    ax1.legend(fontsize=8.5)

    base_f = fold[fold["variant"] == "NESTED_BASELINE"].set_index("test_driver").reindex(DRIVERS)
    sel_f = fold[fold["variant"] == "NESTED_SELECTED"].set_index("test_driver").reindex(DRIVERS)
    x2 = np.arange(len(DRIVERS))
    ax2.bar(x2 - w / 2, base_f["prediction_switch_rate"] * 100.0, w, label="Baseline Switch Rate (%)", color="#CBD5E1")
    ax2.bar(x2 + w / 2, sel_f["prediction_switch_rate"] * 100.0, w, label="Post-Processed Switch Rate (%)", color="#0284C7")
    for i, drv in enumerate(DRIVERS):
        m_lbl = f"{sel_f.loc[drv, 'method'][:4]}({sel_f.loc[drv, 'parameter']:g})"
        y_top = max(base_f.loc[drv, "prediction_switch_rate"], sel_f.loc[drv, "prediction_switch_rate"]) * 100.0
        ax2.text(i, y_top + 0.3, m_lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(DRIVERS)
    ax2.set_ylabel("Prediction Switch Rate (%)")
    ax2.set_title("(b) Per-Driver Jitter Reduction & Nested-Selected Filter")
    ax2.set_ylim(0, max(base_f["prediction_switch_rate"].max(), 0.05) * 125.0)
    ax2.legend(fontsize=8)

    fig.suptitle("Figure 9: Nested Causal Temporal Post-Processing Results", fontsize=12, fontweight="bold", y=1.02)
    return _save_fig(fig, out_dir / "fig09_temporal_postprocessing.png")


def generate_all_figures(
    data_path: Path = TEMPORAL_FEATURES_PATH,
    reports_dir: Path = REPORTS_DIR,
    out_dir: Path = FIGURES_DIR,
) -> List[Path]:
    print("=" * 76)
    print("11 - GENERATING SCIENTIFIC REPORT FIGURES")
    print("=" * 76)
    out_dir.mkdir(parents=True, exist_ok=True)

    generators = [
        lambda: fig01_dataset_distribution(data_path, out_dir),
        lambda: fig02_baseline_and_threshold(reports_dir, out_dir),
        lambda: fig03_ablation_and_feature_efficiency(reports_dir, out_dir),
        lambda: fig04_robustness_stress_tests(reports_dir, out_dir),
        lambda: fig05_ambiguity_and_soft_labels(reports_dir, out_dir),
        lambda: fig06_uncertainty_abstention(reports_dir, out_dir),
        lambda: fig07_permutation_importance(reports_dir, out_dir),
        lambda: fig08_error_analysis(reports_dir, out_dir),
        lambda: fig09_temporal_postprocessing(reports_dir, out_dir),
    ]

    saved: List[Path] = []
    for gen in generators:
        result = gen()
        if result is not None:
            saved.append(result)

    print_completion_report(
        "11 - Report Figure Generation",
        saved,
        notes=[
            "Figures are saved at 300 DPI for direct inclusion in docs/technical_report.md.",
            "Generate Figure 10 (Trip Replay Prototype) via: python prototype/replay_app.py --driver D1 --segment 5 --save-png results/figures/fig10_replay_prototype.png",
        ],
    )
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate scientific report figures into results/figures/.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    generate_all_figures(data_path=args.data, reports_dir=args.reports_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
