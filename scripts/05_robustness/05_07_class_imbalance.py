"""Class imbalance robustness (paired nested Drowsy downsampling in training)."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from _common import save_robustness_outputs
from src.config import DRIVER_COL, DRIVERS, RANDOM_STATE, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "05_robustness"
SCENARIOS = {"NATURAL": 1.00, "DROWSY_75": 0.75, "DROWSY_50": 0.50, "DROWSY_25": 0.25}


def reduce_drowsy_samples(data: pd.DataFrame, retention_rate: float, seed: int) -> pd.DataFrame:
    if retention_rate == 1.0:
        return data.copy()
    parts = []
    for d_idx, driver in enumerate(DRIVERS):
        d_df = data[data[DRIVER_COL] == driver]
        if d_df.empty:
            continue
        drowsy, other = d_df[d_df[TARGET_COL] == "Drowsy"], d_df[d_df[TARGET_COL] != "Drowsy"]
        n_keep = min(len(drowsy), max(1, int(round(len(drowsy) * retention_rate)))) if len(drowsy) > 0 else 0
        rng = np.random.default_rng(seed + d_idx * 1000)
        sel = drowsy.iloc[rng.permutation(len(drowsy))[:n_keep]] if n_keep > 0 else drowsy
        parts.extend([other, sel])
    return pd.concat(parts, axis=0).sort_index()


def run_class_imbalance(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1) -> None:
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)
    fold_rows, pred_frames = [], []

    print("=" * 76)
    print("05_07 - CLASS IMBALANCE ROBUSTNESS")
    print("=" * 76)

    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        outer_train_orig, test_df = df[df[DRIVER_COL] != test_driver].copy(), df[df[DRIVER_COL] == test_driver].copy()
        y_test = test_df[TARGET_COL].to_numpy()
        for scen, rate in SCENARIOS.items():
            inner_res, _ = run_inner_lodo_oof(outer_train_orig, B_TEMPORAL_FEATURES, n_jobs=n_jobs, transform_inner_train=lambda tr, inner_i: reduce_drowsy_samples(tr, rate, seed=RANDOM_STATE + fold_idx * 10000 + inner_i * 100))
            threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res)
            outer_train = reduce_drowsy_samples(outer_train_orig, rate, seed=RANDOM_STATE + fold_idx * 10000)
            model = make_rf_classifier(n_jobs=n_jobs)
            model.fit(outer_train[B_TEMPORAL_FEATURES], outer_train[TARGET_COL])
            probs = get_aligned_probabilities(model, test_df[B_TEMPORAL_FEATURES])
            preds = predict_with_threshold(probs, threshold)
            fold_rows.append({"test_driver": test_driver, "scenario": scen, "target_drowsy_retention": rate, "retained_training_rows": len(outer_train), "retained_drowsy_count": int((outer_train[TARGET_COL] == "Drowsy").sum()), "threshold": threshold, "inner_macro_f1": inner_f1, **calculate_classification_metrics(y_test, preds)})
            pred_frames.append(pd.DataFrame({"test_driver": test_driver, "scenario": scen, "row_index": test_df.index.to_numpy(), "actual": y_test, "predicted": preds, "p_normal": probs[:, 0], "p_drowsy": probs[:, 1], "p_aggressive": probs[:, 2], "threshold": threshold}))
        print(f"  Fold {fold_idx}/6 ({test_driver}) completed.")

    _, pooled_df, _, saved = save_robustness_outputs(
        pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True),
        "scenario", "NATURAL", list(SCENARIOS.keys()), report_dir, "class_imbalance",
    )
    print("\nPOOLED OOF SUMMARY:")
    print(pooled_df[["scenario", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_recall"]].round(4).to_string(index=False))
    print_completion_report("05_07 - Class Imbalance Robustness", saved)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run class imbalance robustness.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    run_class_imbalance(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
