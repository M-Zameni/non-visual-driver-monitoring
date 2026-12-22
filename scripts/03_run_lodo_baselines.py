"""Evaluate LODO baselines across Configurations A, B, C (BASE & TEMPORAL) and class weights."""

import argparse
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix

from src.config import CLASSES, DRIVER_COL, DRIVERS, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH, WEIGHTING_METHODS
from src.data import load_temporal_dataset
from src.features import get_official_feature_sets
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_argmax
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "03_baseline_and_lodo"


def run_baselines(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1, include_dummy: bool = True) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    feature_sets = get_official_feature_sets()
    all_req = sorted({col for cols in feature_sets.values() for col in cols})
    df = load_temporal_dataset(data_path, required_features=all_req)

    print("=" * 76)
    print("03 - LODO BASELINES (CONFIGURATIONS A, B, C - BASE & TEMPORAL)")
    print("=" * 76)

    fold_records, prediction_frames, confusion_records = [], [], []
    methods = [("dummy_prior", None), *WEIGHTING_METHODS.items()] if include_dummy else list(WEIGHTING_METHODS.items())

    for set_name, feat_cols in feature_sets.items():
        X_all, y_all, drivers_all = df[feat_cols], df[TARGET_COL], df[DRIVER_COL]
        for method_name, class_weight in methods:
            for test_driver in DRIVERS:
                train_mask, test_mask = drivers_all != test_driver, drivers_all == test_driver
                X_train, y_train = X_all.loc[train_mask], y_all.loc[train_mask]
                X_test, y_test = X_all.loc[test_mask], y_all.loc[test_mask]

                t0 = time.perf_counter()
                model = DummyClassifier(strategy="prior") if method_name == "dummy_prior" else make_rf_classifier(class_weight=class_weight, n_jobs=n_jobs)
                model.fit(X_train, y_train)
                fit_sec = time.perf_counter() - t0

                t1 = time.perf_counter()
                probs = get_aligned_probabilities(model, X_test)
                y_pred = predict_argmax(probs)
                pred_sec = time.perf_counter() - t1

                metrics = calculate_classification_metrics(y_test.to_numpy(), y_pred, include_per_class=True)
                fold_records.append({"feature_set": set_name, "weighting": method_name, "test_driver": test_driver, "feature_count": len(feat_cols), "train_rows": len(X_train), "test_rows": len(X_test), "fit_seconds": fit_sec, "predict_seconds": pred_sec, **metrics})
                prediction_frames.append(pd.DataFrame({"feature_set": set_name, "weighting": method_name, "test_driver": test_driver, "row_index": X_test.index.to_numpy(), "actual": y_test.to_numpy(), "predicted": y_pred, "probability_normal": probs[:, 0], "probability_drowsy": probs[:, 1], "probability_aggressive": probs[:, 2]}))
                cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
                for ti, t_cls in enumerate(CLASSES):
                    for pi, p_cls in enumerate(CLASSES):
                        confusion_records.append({"feature_set": set_name, "weighting": method_name, "test_driver": test_driver, "actual": t_cls, "predicted": p_cls, "count": int(cm[ti, pi])})
            print(f"  Completed {set_name} | {method_name}")

    fold_df, pred_df, cm_df = pd.DataFrame(fold_records), pd.concat(prediction_frames, ignore_index=True), pd.DataFrame(confusion_records)
    summary_cols = ["accuracy", "macro_f1", "balanced_accuracy", "normal_recall", "drowsy_precision", "drowsy_recall", "drowsy_f1", "drowsy_false_alarm_rate", "aggressive_recall", "fit_seconds", "predict_seconds"]
    mean_summary = fold_df.groupby(["feature_set", "weighting", "feature_count"])[summary_cols].agg(["mean", "std"])
    mean_summary.columns = [f"{m}_{s}" for m, s in mean_summary.columns]
    mean_summary = mean_summary.reset_index()

    pooled_rows = []
    for (set_name, method_name), group in pred_df.groupby(["feature_set", "weighting"], sort=False):
        pooled_rows.append({"feature_set": set_name, "weighting": method_name, "feature_count": len(feature_sets[set_name]), **calculate_classification_metrics(group["actual"].to_numpy(), group["predicted"].to_numpy(), include_per_class=True)})
    pooled_df = pd.DataFrame(pooled_rows)

    paths = [
        report_dir / "01_lodo_fold_results.csv",
        report_dir / "02_lodo_mean_fold_summary.csv",
        report_dir / "03_lodo_pooled_metrics.csv",
        report_dir / "04_lodo_predictions.csv",
        report_dir / "05_lodo_confusion_matrices.csv",
    ]
    for p, table in zip(paths, [fold_df, mean_summary, pooled_df, pred_df, cm_df]):
        table.to_csv(p, index=False)

    print("\nPOOLED OOF SUMMARY (custom_1_15_6):")
    sub = pooled_df[pooled_df["weighting"] == "custom_1_15_6"]
    print(sub[["feature_set", "feature_count", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_recall"]].round(4).to_string(index=False))

    print_completion_report("03 - LODO Baselines", paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LODO baselines across configs A, B, C.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--skip-dummy", action="store_true")
    args = parser.parse_args()
    run_baselines(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs, include_dummy=not args.skip_dummy)


if __name__ == "__main__":
    main()
