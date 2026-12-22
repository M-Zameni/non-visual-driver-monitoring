"""Symmetric multiclass label noise robustness (training labels only)."""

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
from src.config import CLASSES, DRIVER_COL, DRIVERS, RANDOM_STATE, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "05_robustness"
NOISE_LEVELS = {"CLEAN": 0.00, "NOISE_05": 0.05, "NOISE_10": 0.10, "NOISE_20": 0.20}


def inject_label_noise(data: pd.DataFrame, noise_rate: float, seed: int) -> tuple[pd.DataFrame, int]:
    out = data.copy()
    original = out[TARGET_COL].to_numpy()
    n = len(out)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_corrupt = int(round(n * noise_rate))
    alternatives = np.empty(n, dtype=object)
    for i, lbl in enumerate(original):
        alternatives[i] = rng.choice([c for c in CLASSES if c != lbl])
    noisy = original.copy()
    noisy[perm[:n_corrupt]] = alternatives[perm[:n_corrupt]]
    out["_train_label"] = noisy
    return out, int(np.sum(noisy != original))


def run_label_noise(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1) -> None:
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)
    fold_rows, pred_frames = [], []

    print("=" * 76)
    print("05_06 - LABEL NOISE ROBUSTNESS")
    print("=" * 76)

    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        outer_train_clean, test_df = df[df[DRIVER_COL] != test_driver].copy(), df[df[DRIVER_COL] == test_driver].copy()
        y_test = test_df[TARGET_COL].to_numpy()
        for scen, rate in NOISE_LEVELS.items():
            inner_res, _ = run_inner_lodo_oof(outer_train_clean, B_TEMPORAL_FEATURES, n_jobs=n_jobs, transform_inner_train=lambda tr, inner_i: inject_label_noise(tr, rate, seed=RANDOM_STATE + fold_idx * 10000 + inner_i * 100)[0], train_target_col="_train_label")
            threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res)
            outer_train_noisy, n_corrupted = inject_label_noise(outer_train_clean, rate, seed=RANDOM_STATE + fold_idx * 10000)
            model = make_rf_classifier(n_jobs=n_jobs)
            model.fit(outer_train_noisy[B_TEMPORAL_FEATURES], outer_train_noisy["_train_label"])
            probs = get_aligned_probabilities(model, test_df[B_TEMPORAL_FEATURES])
            preds = predict_with_threshold(probs, threshold)
            fold_rows.append({"test_driver": test_driver, "scenario": scen, "target_noise_rate": rate, "actual_noise_rate": n_corrupted / len(outer_train_clean), "corrupted_training_labels": n_corrupted, "threshold": threshold, "inner_macro_f1": inner_f1, **calculate_classification_metrics(y_test, preds)})
            pred_frames.append(pd.DataFrame({"test_driver": test_driver, "scenario": scen, "row_index": test_df.index.to_numpy(), "actual": y_test, "predicted": preds, "p_normal": probs[:, 0], "p_drowsy": probs[:, 1], "p_aggressive": probs[:, 2], "threshold": threshold}))
        print(f"  Fold {fold_idx}/6 ({test_driver}) completed.")

    _, pooled_df, _, saved = save_robustness_outputs(
        pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True),
        "scenario", "CLEAN", list(NOISE_LEVELS.keys()), report_dir, "label_noise",
    )
    print("\nPOOLED OOF SUMMARY:")
    print(pooled_df[["scenario", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_recall"]].round(4).to_string(index=False))
    print_completion_report("05_06 - Label Noise Robustness", saved)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run label noise robustness.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    run_label_noise(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
