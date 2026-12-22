"""Uncertainty estimation and selective prediction (abstention) under nested LODO."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src.config import DRIVER_COL, DRIVERS, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics, calculate_uncertainty_scores
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "07_uncertainty_abstention"
TARGET_COVERAGES = [0.90, 0.80, 0.70, 0.60, 0.50]
UNCERTAINTY_METHODS = ["MAX_PROBABILITY", "PROBABILITY_MARGIN", "PREDICTIVE_ENTROPY"]


def run_uncertainty_abstention(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1, objective: str = "mean_driver") -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)

    print("=" * 76)
    print(f"07 - UNCERTAINTY ESTIMATION & ABSTENTION (objective={objective})")
    print("=" * 76)

    fold_rows, pred_frames, threshold_rows = [], [], []
    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        outer_train, outer_test = df[df[DRIVER_COL] != test_driver], df[df[DRIVER_COL] == test_driver]
        inner_res, inner_oof = run_inner_lodo_oof(outer_train, B_TEMPORAL_FEATURES, n_jobs=n_jobs)
        drowsy_th, inner_f1, _ = select_threshold_from_inner_oof(inner_res, objective=objective)

        inner_unc = calculate_uncertainty_scores(inner_oof[["p_normal", "p_drowsy", "p_aggressive"]].to_numpy(dtype=float))
        cutoffs = {m: {cov: float(np.quantile(inner_unc[m], cov)) for cov in TARGET_COVERAGES} for m in UNCERTAINTY_METHODS}
        for m in UNCERTAINTY_METHODS:
            for cov in TARGET_COVERAGES:
                threshold_rows.append({"fold": fold_idx, "test_driver": test_driver, "method": m, "target_coverage": cov, "uncertainty_cutoff": cutoffs[m][cov], "drowsy_threshold": drowsy_th})

        model = make_rf_classifier(n_jobs=n_jobs)
        model.fit(outer_train[B_TEMPORAL_FEATURES], outer_train[TARGET_COL])
        outer_probs = get_aligned_probabilities(model, outer_test[B_TEMPORAL_FEATURES])
        outer_labels = outer_test[TARGET_COL].to_numpy()
        base_preds = predict_with_threshold(outer_probs, drowsy_th)
        outer_unc = calculate_uncertainty_scores(outer_probs)

        base_m = calculate_classification_metrics(outer_labels, base_preds)
        fold_rows.append({"fold": fold_idx, "test_driver": test_driver, "method": "NO_ABSTENTION", "target_coverage": 1.0, "actual_coverage": 1.0, "abstention_rate": 0.0, "uncertainty_cutoff": np.nan, "drowsy_threshold": drowsy_th, "inner_macro_f1": inner_f1, "accepted_rows": len(outer_test), "total_rows": len(outer_test), **base_m})

        pred_frame = pd.DataFrame({"fold": fold_idx, "test_driver": test_driver, "row_index": outer_test.index.to_numpy(), "true_label": outer_labels, "predicted_label": base_preds, "p_normal": outer_probs[:, 0], "p_drowsy": outer_probs[:, 1], "p_aggressive": outer_probs[:, 2], "drowsy_threshold": drowsy_th})
        for m in UNCERTAINTY_METHODS:
            pred_frame[f"uncertainty_{m.lower()}"] = outer_unc[m]
            for cov in TARGET_COVERAGES:
                cutoff = cutoffs[m][cov]
                accepted = outer_unc[m] <= cutoff
                pred_frame[f"accept_{m.lower()}_{int(cov * 100)}"] = accepted
                n_acc = int(accepted.sum())
                cov_act = n_acc / len(outer_test)
                m_vals = calculate_classification_metrics(outer_labels[accepted], base_preds[accepted]) if n_acc > 0 else {k: np.nan for k in base_m}
                fold_rows.append({"fold": fold_idx, "test_driver": test_driver, "method": m, "target_coverage": cov, "actual_coverage": cov_act, "abstention_rate": 1.0 - cov_act, "uncertainty_cutoff": cutoff, "drowsy_threshold": drowsy_th, "inner_macro_f1": inner_f1, "accepted_rows": n_acc, "total_rows": len(outer_test), **m_vals})
        pred_frames.append(pred_frame)
        print(f"  Fold {fold_idx}/6 ({test_driver}) completed | th={drowsy_th:.2f}")

    fold_df, pred_df = pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True)
    metric_cols = ["actual_coverage", "abstention_rate", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_precision", "drowsy_recall", "drowsy_f1"]
    mean_summary = fold_df.groupby(["method", "target_coverage"], as_index=False)[metric_cols].mean()

    pooled_rows = [{"method": "NO_ABSTENTION", "target_coverage": 1.0, "actual_coverage": 1.0, "abstention_rate": 0.0, "accepted_rows": len(pred_df), "total_rows": len(pred_df), **calculate_classification_metrics(pred_df["true_label"].to_numpy(), pred_df["predicted_label"].to_numpy())}]
    for m in UNCERTAINTY_METHODS:
        for cov in TARGET_COVERAGES:
            sel = pred_df[pred_df[f"accept_{m.lower()}_{int(cov * 100)}"]]
            n_acc = len(sel)
            m_vals = calculate_classification_metrics(sel["true_label"].to_numpy(), sel["predicted_label"].to_numpy()) if n_acc > 0 else {}
            pooled_rows.append({"method": m, "target_coverage": cov, "actual_coverage": n_acc / len(pred_df), "abstention_rate": 1.0 - n_acc / len(pred_df), "accepted_rows": n_acc, "total_rows": len(pred_df), **m_vals})
    pooled_df = pd.DataFrame(pooled_rows)

    paths = [
        report_dir / "01_uncertainty_fold_results.csv",
        report_dir / "02_uncertainty_predictions.csv",
        report_dir / "03_uncertainty_thresholds.csv",
        report_dir / "04_uncertainty_mean_fold_summary.csv",
        report_dir / "05_uncertainty_pooled_summary.csv",
    ]
    for p, table in zip(paths, [fold_df, pred_df, pd.DataFrame(threshold_rows), mean_summary, pooled_df]):
        table.to_csv(p, index=False)

    print("\nPOOLED OOF SUMMARY (70% coverage + NO_ABSTENTION):")
    show = pooled_df[pooled_df["target_coverage"].isin([1.0, 0.70])]
    print(show[["method", "actual_coverage", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_recall", "drowsy_f1"]].round(4).to_string(index=False))
    print_completion_report("07 - Uncertainty Estimation & Abstention", paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run uncertainty estimation and abstention analysis.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--objective", choices=["mean_driver", "pooled"], default="mean_driver")
    args = parser.parse_args()
    run_uncertainty_abstention(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs, objective=args.objective)


if __name__ == "__main__":
    main()
