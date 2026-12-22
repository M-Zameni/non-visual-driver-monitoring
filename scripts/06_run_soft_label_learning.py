"""Hard vs. Soft label learning under nested LODO.

By default, rows with ratio-sum anomalies (|sum - 1| > 0.01) are excluded from
soft-target training while retained for hard-label training and full outer-test
evaluation. Pass `--include-anomalies` to include all rows in soft training.
"""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import confusion_matrix

from src.config import (
    CLASSES, DEFAULT_CLASS_WEIGHTS, DRIVER_COL, DRIVERS, MIN_SAMPLES_LEAF,
    N_ESTIMATORS, RANDOM_STATE, RATIO_COLUMNS, RATIO_SUM_TOLERANCE,
    RAW_DIR, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH,
)
from src.data import ensure_ratio_columns, load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES
from src.lodo import get_aligned_probabilities, make_rf_classifier, normalize_probability_matrix, predict_with_threshold, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics, calculate_soft_target_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "06_soft_label_learning"
MODEL_NAMES = ["HARD_RF", "SOFT_RF_UNWEIGHTED", "SOFT_RF_EXPECTED_WEIGHTED"]


def fit_model(model_name: str, X_train: np.ndarray, y_hard: np.ndarray, y_soft: np.ndarray, n_jobs: int = -1):
    if model_name == "HARD_RF":
        model = make_rf_classifier(n_jobs=n_jobs)
        model.fit(X_train, y_hard)
        return model
    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS, min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features="sqrt", random_state=RANDOM_STATE, n_jobs=n_jobs,
    )
    if model_name == "SOFT_RF_UNWEIGHTED":
        model.fit(X_train, y_soft)
    else:
        w_vec = np.array([DEFAULT_CLASS_WEIGHTS[c] for c in CLASSES], dtype=float)
        sw = y_soft @ w_vec
        model.fit(X_train, y_soft, sample_weight=sw / sw.mean())
    return model


def predict_probs(model_name: str, model, X: np.ndarray) -> np.ndarray:
    return get_aligned_probabilities(model, X) if model_name == "HARD_RF" else normalize_probability_matrix(model.predict(X))


def run_soft_label_learning(
    data_path: Path = TEMPORAL_FEATURES_PATH,
    raw_dir: Path = RAW_DIR,
    report_dir: Path = REPORT_DIR,
    include_anomalies: bool = False,
    n_jobs: int = -1,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)
    df, align_audit = ensure_ratio_columns(df, raw_dir=raw_dir)

    X = df[B_TEMPORAL_FEATURES].to_numpy(dtype=float)
    y_hard = df[TARGET_COL].to_numpy(dtype=object)
    driver_ids = df[DRIVER_COL].to_numpy(dtype=object)

    raw_ratios = df[RATIO_COLUMNS].to_numpy(dtype=float)
    ratio_sums = raw_ratios.sum(axis=1)
    valid_soft = np.ones(len(df), dtype=bool) if include_anomalies else (np.abs(ratio_sums - 1.0) <= RATIO_SUM_TOLERANCE)
    y_soft = np.full((len(df), len(CLASSES)), np.nan, dtype=float)
    y_soft[valid_soft] = raw_ratios[valid_soft] / ratio_sums[valid_soft, None]

    suffix = "_with_anomalies" if include_anomalies else ""

    print("=" * 76)
    print(f"06 - SOFT LABEL LEARNING (include_anomalies={include_anomalies})")
    print(f"Valid soft-target rows: {int(valid_soft.sum()):,} / {len(df):,} (excluded: {int((~valid_soft).sum()):,})")
    print("=" * 76)

    fold_rows, pred_frames, curve_frames = [], [], []
    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        outer_train_drivers = [d for d in DRIVERS if d != test_driver]
        outer_train_mask, outer_test_mask = driver_ids != test_driver, driver_ids == test_driver
        X_test, y_test, soft_test = X[outer_test_mask], y_hard[outer_test_mask], y_soft[outer_test_mask]

        for model_name in MODEL_NAMES:
            inner_results = {}
            for val_driver in outer_train_drivers:
                in_tr = (driver_ids != val_driver) & np.isin(driver_ids, outer_train_drivers)
                if model_name != "HARD_RF":
                    in_tr = in_tr & valid_soft
                in_va = driver_ids == val_driver
                in_model = fit_model(model_name, X[in_tr], y_hard[in_tr], y_soft[in_tr], n_jobs=n_jobs)
                inner_results[val_driver] = {"y_true": y_hard[in_va], "probabilities": predict_probs(model_name, in_model, X[in_va])}

            threshold, inner_f1, curve = select_threshold_from_inner_oof(inner_results)
            curve.insert(0, "test_driver", test_driver)
            curve.insert(0, "model", model_name)
            curve_frames.append(curve)

            tr_mask = outer_train_mask if model_name == "HARD_RF" else (outer_train_mask & valid_soft)
            model = fit_model(model_name, X[tr_mask], y_hard[tr_mask], y_soft[tr_mask], n_jobs=n_jobs)
            probs = predict_probs(model_name, model, X_test)
            preds = predict_with_threshold(probs, threshold)

            fold_rows.append({"fold": fold_idx, "test_driver": test_driver, "model": model_name, "selected_threshold": threshold, "inner_macro_f1": inner_f1, "train_rows": int(tr_mask.sum()), "test_rows": len(X_test), **calculate_classification_metrics(y_test, preds, include_per_class=True), **calculate_soft_target_metrics(probs, soft_test)})
            pred_frames.append(pd.DataFrame({"sample_index": df.index[outer_test_mask].to_numpy(), "driver_id": test_driver, "model": model_name, "actual_label": y_test, "predicted_label": preds, "selected_threshold": threshold, "p_normal": probs[:, 0], "p_drowsy": probs[:, 1], "p_aggressive": probs[:, 2], "soft_target_valid": valid_soft[outer_test_mask], "target_ratio_normal": soft_test[:, 0], "target_ratio_drowsy": soft_test[:, 1], "target_ratio_aggressive": soft_test[:, 2]}))
        print(f"  Fold {fold_idx}/6 ({test_driver}) completed.")

    fold_df, pred_df, curves_df = pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True), pd.concat(curve_frames, ignore_index=True)
    pooled_rows, cm_rows = [], []
    for model_name in MODEL_NAMES:
        sub = pred_df[pred_df["model"] == model_name]
        y_t, y_p = sub["actual_label"].to_numpy(), sub["predicted_label"].to_numpy()
        p_mat = sub[["p_normal", "p_drowsy", "p_aggressive"]].to_numpy(dtype=float)
        s_mat = sub[["target_ratio_normal", "target_ratio_drowsy", "target_ratio_aggressive"]].to_numpy(dtype=float)
        pooled_rows.append({"model": model_name, **calculate_classification_metrics(y_t, y_p, include_per_class=True), **calculate_soft_target_metrics(p_mat, s_mat)})
        cm = confusion_matrix(y_t, y_p, labels=CLASSES)
        for ti, tc in enumerate(CLASSES):
            for pi, pc in enumerate(CLASSES):
                cm_rows.append({"model": model_name, "actual_class": tc, "predicted_class": pc, "count": int(cm[ti, pi])})
    pooled_df = pd.DataFrame(pooled_rows)

    paths = [
        report_dir / f"01_soft_label{suffix}_alignment_audit.csv",
        report_dir / f"02_soft_label{suffix}_fold_results.csv",
        report_dir / f"03_soft_label{suffix}_predictions.csv",
        report_dir / f"04_soft_label{suffix}_threshold_curves.csv",
        report_dir / f"05_soft_label{suffix}_pooled_summary.csv",
        report_dir / f"06_soft_label{suffix}_confusion_matrices.csv",
    ]
    for p, table in zip(paths, [align_audit, fold_df, pred_df, curves_df, pooled_df, pd.DataFrame(cm_rows)]):
        table.to_csv(p, index=False)

    print("\nPOOLED OOF SUMMARY:")
    print(pooled_df[["model", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_precision", "drowsy_recall", "drowsy_f1", "soft_target_mse"]].round(4).to_string(index=False))
    print_completion_report("06 - Soft Label Learning", paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hard vs. Soft label learning under nested LODO.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--include-anomalies", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    run_soft_label_learning(data_path=args.data, raw_dir=args.raw_dir, report_dir=args.report_dir, include_anomalies=args.include_anomalies, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
