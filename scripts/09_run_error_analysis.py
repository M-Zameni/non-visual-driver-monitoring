"""Detailed outer-LODO error analysis: class breakdown, error confidence, and consecutive error episodes."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.config import CLASSES, DRIVER_COL, DRIVERS, REPORTS_DIR, SEGMENT_COL, TARGET_COL, TEMPORAL_FEATURES_PATH, TIMESTAMP_COL
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics, calculate_uncertainty_scores
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "09_error_analysis"


def build_error_episodes(pred_df: pd.DataFrame) -> pd.DataFrame:
    ordered = pred_df.sort_values(["test_driver", SEGMENT_COL, TIMESTAMP_COL, "original_row_index"], kind="mergesort")
    records = []
    for (driver, segment), group in ordered.groupby(["test_driver", SEGMENT_COL], sort=False):
        grp = group.reset_index(drop=True)
        err_pos = np.flatnonzero(grp["is_error"].to_numpy() == 1)
        if len(err_pos) == 0:
            continue
        for run in np.split(err_pos, np.where(np.diff(err_pos) > 1)[0] + 1):
            ep = grp.iloc[run[0] : run[-1] + 1]
            records.append({
                "test_driver": driver, SEGMENT_COL: segment,
                "episode_start_position": int(run[0]), "episode_end_position": int(run[-1]),
                "episode_length_rows": len(run),
                "start_timestamp": float(ep[TIMESTAMP_COL].iloc[0]), "end_timestamp": float(ep[TIMESTAMP_COL].iloc[-1]),
                "true_classes": "|".join(sorted(ep[TARGET_COL].unique())), "error_pairs": "|".join(sorted(ep["error_type"].unique())),
            })
    return pd.DataFrame(records)


def run_error_analysis(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1, objective: str = "mean_driver") -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)

    print("=" * 76)
    print(f"09 - CLASSIFICATION ERROR ANALYSIS (objective={objective})")
    print("=" * 76)

    fold_rows, pred_frames = [], []
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}

    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        outer_train, outer_test = df[df[DRIVER_COL] != test_driver], df[df[DRIVER_COL] == test_driver]
        inner_res, _ = run_inner_lodo_oof(outer_train, B_TEMPORAL_FEATURES, n_jobs=n_jobs)
        threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res, objective=objective)
        model = make_rf_classifier(n_jobs=n_jobs)
        model.fit(outer_train[B_TEMPORAL_FEATURES], outer_train[TARGET_COL])

        probs = get_aligned_probabilities(model, outer_test[B_TEMPORAL_FEATURES])
        preds = predict_with_threshold(probs, threshold)
        y_true = outer_test[TARGET_COL].to_numpy()
        unc = calculate_uncertainty_scores(probs)
        fold_rows.append({"fold": fold_idx, "test_driver": test_driver, "drowsy_threshold": threshold, "inner_macro_f1": inner_f1, **calculate_classification_metrics(y_true, preds, include_per_class=True)})

        dec_idx = np.array([class_to_idx[p] for p in preds])
        is_err = (y_true != preds).astype(int)
        part = outer_test[[DRIVER_COL, SEGMENT_COL, TIMESTAMP_COL, TARGET_COL]].copy().reset_index(drop=True)
        part.insert(0, "original_row_index", outer_test.index.to_numpy())
        part["fold"], part["test_driver"], part["drowsy_threshold"], part["predicted_label"] = fold_idx, test_driver, threshold, preds
        part["probability_normal"], part["probability_drowsy"], part["probability_aggressive"] = probs[:, 0], probs[:, 1], probs[:, 2]
        part["max_probability"], part["decision_probability"] = probs.max(axis=1), probs[np.arange(len(preds)), dec_idx]
        part["predictive_entropy"], part["is_error"] = unc["PREDICTIVE_ENTROPY"], is_err
        part["error_type"] = np.where(is_err == 1, pd.Series(y_true).astype(str) + " -> " + pd.Series(preds).astype(str), "CORRECT")
        pred_frames.append(part)
        print(f"  Fold {fold_idx}/6 ({test_driver}) | errors={int(is_err.sum())}/{len(part)} ({is_err.mean():.2%})")

    pred_df, fold_df = pd.concat(pred_frames, ignore_index=True), pd.DataFrame(fold_rows)
    class_rows = []
    for cls_name in CLASSES:
        sub = pred_df[pred_df[TARGET_COL] == cls_name]
        errs = sub[sub["is_error"] == 1]
        class_rows.append({"true_class": cls_name, "total_samples": len(sub), "correct_predictions": int((sub["is_error"] == 0).sum()), "incorrect_predictions": len(errs), "class_error_rate": float(sub["is_error"].mean()), "mean_entropy": float(sub["predictive_entropy"].mean()), "mean_max_probability": float(sub["max_probability"].mean()), "mean_max_probability_on_errors": float(errs["max_probability"].mean()) if len(errs) else np.nan})
    class_summary = pd.DataFrame(class_rows)

    confidence_summary = pred_df.groupby("is_error", as_index=False).agg(samples=("is_error", "size"), mean_max_probability=("max_probability", "mean"), mean_decision_probability=("decision_probability", "mean"), mean_entropy=("predictive_entropy", "mean"))
    confidence_summary["sample_type"] = confidence_summary["is_error"].map({0: "CORRECT", 1: "INCORRECT"})
    cm_df = pd.DataFrame(confusion_matrix(pred_df[TARGET_COL], pred_df["predicted_label"], labels=CLASSES), index=[f"Actual_{c}" for c in CLASSES], columns=[f"Predicted_{c}" for c in CLASSES])
    episodes_df = build_error_episodes(pred_df)

    p_pred = report_dir / "01_error_predictions.csv"
    p_fold = report_dir / "02_error_fold_metrics.csv"
    p_cls = report_dir / "03_error_class_summary.csv"
    p_conf = report_dir / "04_error_confidence_summary.csv"
    p_cm = report_dir / "05_error_confusion_matrix.csv"
    p_ep = report_dir / "06_error_episodes.csv"

    pred_df.to_csv(p_pred, index=False)
    fold_df.to_csv(p_fold, index=False)
    class_summary.to_csv(p_cls, index=False)
    confidence_summary.to_csv(p_conf, index=False)
    cm_df.to_csv(p_cm)
    episodes_df.to_csv(p_ep, index=False)

    print("\nCLASS ERROR SUMMARY:")
    print(class_summary.round(4).to_string(index=False))
    print_completion_report("09 - Classification Error Analysis", [p_pred, p_fold, p_cls, p_conf, p_cm, p_ep])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run outer-LODO error analysis.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--objective", choices=["mean_driver", "pooled"], default="mean_driver")
    args = parser.parse_args()
    run_error_analysis(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs, objective=args.objective)


if __name__ == "__main__":
    main()
