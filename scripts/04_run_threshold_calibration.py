"""Nested LODO Drowsy threshold calibration and local sensitivity analysis."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd

from src.config import DRIVER_COL, DRIVERS, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import load_temporal_dataset
from src.features import get_official_feature_sets
from src.lodo import (
    get_aligned_probabilities, make_rf_classifier, predict_argmax,
    predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof,
)
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "04_threshold_calibration"
SENSITIVITY_DELTAS = [-0.03, -0.02, 0.02, 0.03]


def compute_local_sensitivity(curves_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for (feat_set, driver), group in curves_df.groupby(["feature_set", "test_driver"], sort=False):
        ordered = group.sort_values("threshold").reset_index(drop=True)
        best_idx = int(ordered["selection_score"].idxmax())
        best_th, best_score = float(ordered.loc[best_idx, "threshold"]), float(ordered.loc[best_idx, "selection_score"])
        row = {"feature_set": feat_set, "test_driver": driver, "best_threshold": best_th, "best_inner_macro_f1": best_score}
        for delta in SENSITIVITY_DELTAS:
            nearest = int((ordered["threshold"] - round(best_th + delta, 2)).abs().idxmin())
            suffix = f"{delta:+.2f}"
            row[f"threshold_at_{suffix}"] = float(ordered.loc[nearest, "threshold"])
            row[f"macro_f1_at_{suffix}"] = float(ordered.loc[nearest, "selection_score"])
            row[f"score_change_at_{suffix}"] = float(ordered.loc[nearest, "selection_score"]) - best_score
        rows.append(row)
    detail = pd.DataFrame(rows)
    summary_rows = []
    for feat_set, grp in detail.groupby("feature_set", sort=False):
        s_row = {"feature_set": feat_set, "mean_best_macro_f1": float(grp["best_inner_macro_f1"].mean())}
        for delta in SENSITIVITY_DELTAS:
            suffix = f"{delta:+.2f}"
            s_row[f"mean_change_{suffix}"] = float(grp[f"score_change_at_{suffix}"].mean())
            s_row[f"worst_change_{suffix}"] = float(grp[f"score_change_at_{suffix}"].min())
        summary_rows.append(s_row)
    return detail, pd.DataFrame(summary_rows)


def run_threshold_calibration(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1, objective: str = "mean_driver") -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    feature_sets = get_official_feature_sets()
    all_req = sorted({col for cols in feature_sets.values() for col in cols})
    df = load_temporal_dataset(data_path, required_features=all_req)

    print("=" * 76)
    print(f"04 - NESTED LODO THRESHOLD CALIBRATION (objective={objective})")
    print("=" * 76)

    fold_rows, pred_frames, curve_frames = [], [], []
    for set_name, feat_cols in feature_sets.items():
        print(f"\nFeature set: {set_name} ({len(feat_cols)} features)")
        for test_driver in DRIVERS:
            outer_train, outer_test = df[df[DRIVER_COL] != test_driver], df[df[DRIVER_COL] == test_driver]
            inner_results, _ = run_inner_lodo_oof(outer_train, feat_cols, n_jobs=n_jobs)
            best_th, inner_score, curve = select_threshold_from_inner_oof(inner_results, objective=objective)
            curve.insert(0, "test_driver", test_driver)
            curve.insert(0, "feature_set", set_name)
            curve_frames.append(curve)

            model = make_rf_classifier(n_jobs=n_jobs)
            model.fit(outer_train[feat_cols], outer_train[TARGET_COL])
            probs = get_aligned_probabilities(model, outer_test[feat_cols])
            y_true = outer_test[TARGET_COL].to_numpy()
            y_argmax, y_thresh = predict_argmax(probs), predict_with_threshold(probs, best_th)

            for dec_name, y_pred in [("argmax", y_argmax), ("nested_threshold", y_thresh)]:
                fold_rows.append({"feature_set": set_name, "test_driver": test_driver, "decision": dec_name, "selected_threshold": best_th, "inner_best_macro_f1": inner_score, "train_rows": len(outer_train), "test_rows": len(outer_test), **calculate_classification_metrics(y_true, y_pred)})
            pred_frames.append(pd.DataFrame({"feature_set": set_name, "test_driver": test_driver, "row_index": outer_test.index.to_numpy(), "actual": y_true, "predicted_argmax": y_argmax, "predicted_threshold": y_thresh, "selected_threshold": best_th, "probability_normal": probs[:, 0], "probability_drowsy": probs[:, 1], "probability_aggressive": probs[:, 2]}))
            cal_m = fold_rows[-1]
            print(f"  {test_driver}: th={best_th:.2f} | Macro-F1={cal_m['macro_f1']:.4f} | Drowsy Recall={cal_m['drowsy_recall']:.4f}")

    fold_df, pred_df, curves_df = pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True), pd.concat(curve_frames, ignore_index=True)
    metric_cols = ["accuracy", "balanced_accuracy", "macro_f1", "drowsy_precision", "drowsy_recall", "drowsy_f1", "predicted_drowsy_share"]
    mean_fold = fold_df.groupby(["feature_set", "decision"])[metric_cols].mean().reset_index()

    pooled_rows = []
    for set_name, group in pred_df.groupby("feature_set", sort=False):
        y_t = group["actual"].to_numpy()
        for dec, col in [("argmax", "predicted_argmax"), ("nested_threshold", "predicted_threshold")]:
            pooled_rows.append({"feature_set": set_name, "decision": dec, **calculate_classification_metrics(y_t, group[col].to_numpy())})
    pooled_df = pd.DataFrame(pooled_rows)
    sens_detail, sens_summary = compute_local_sensitivity(curves_df)

    paths = [
        report_dir / "01_nested_threshold_fold_results.csv",
        report_dir / "02_nested_threshold_predictions.csv",
        report_dir / "03_nested_threshold_curves.csv",
        report_dir / "04_nested_threshold_mean_fold_summary.csv",
        report_dir / "05_nested_threshold_pooled_summary.csv",
        report_dir / "06_local_threshold_sensitivity.csv",
        report_dir / "07_local_threshold_sensitivity_summary.csv",
    ]
    for p, table in zip(paths, [fold_df, pred_df, curves_df, mean_fold, pooled_df, sens_detail, sens_summary]):
        table.to_csv(p, index=False)

    print("\nPOOLED OOF SUMMARY:")
    print(pooled_df[["feature_set", "decision", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_recall"]].round(4).to_string(index=False))

    print_completion_report("04 - Nested Threshold Calibration", paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run nested LODO threshold calibration.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--objective", choices=["mean_driver", "pooled"], default="mean_driver")
    args = parser.parse_args()
    run_threshold_calibration(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs, objective=args.objective)


if __name__ == "__main__":
    main()
