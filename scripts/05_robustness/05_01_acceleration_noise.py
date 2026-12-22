"""Acceleration noise robustness (raw, KF, and combined) with causal temporal rebuild."""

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
from src.config import B_BASE_SIGNALS, DRIVER_COL, DRIVERS, KF_ACCEL_FEATURES, RANDOM_STATE, RAW_ACCEL_FEATURES, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES, attach_recomputed_temporal_features
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "05_robustness"
NOISE_SCENARIOS = ["RAW_ONLY", "KF_ONLY", "RAW_KF"]
NOISE_LEVELS = [0.05, 0.10, 0.20]


def inject_acceleration_noise(test_df: pd.DataFrame, scenario: str, alpha: float, train_stds: dict[str, float], seed: int) -> pd.DataFrame:
    noisy = test_df.copy()
    affected = RAW_ACCEL_FEATURES if scenario == "RAW_ONLY" else KF_ACCEL_FEATURES if scenario == "KF_ONLY" else [*RAW_ACCEL_FEATURES, *KF_ACCEL_FEATURES]
    rng = np.random.default_rng(seed)
    for col in affected:
        noisy[col] = noisy[col].to_numpy(dtype=float) + rng.normal(0.0, alpha * train_stds[col], size=len(noisy))
    return attach_recomputed_temporal_features(noisy, base_signals=B_BASE_SIGNALS)


def run_acceleration_noise(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1) -> None:
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)
    fold_rows, pred_frames = [], []
    scenario_order = ["CLEAN"] + [f"{s}_{int(a * 100)}" for s in NOISE_SCENARIOS for a in NOISE_LEVELS]

    print("=" * 76)
    print("05_01 - ACCELERATION NOISE ROBUSTNESS")
    print("=" * 76)

    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        train_df, clean_test = df[df[DRIVER_COL] != test_driver].copy(), df[df[DRIVER_COL] == test_driver].copy()
        y_test = clean_test[TARGET_COL].to_numpy()
        inner_res, _ = run_inner_lodo_oof(train_df, B_TEMPORAL_FEATURES, n_jobs=n_jobs)
        threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res)
        model = make_rf_classifier(n_jobs=n_jobs)
        model.fit(train_df[B_TEMPORAL_FEATURES], train_df[TARGET_COL])
        train_stds = {col: float(np.std(train_df[col].to_numpy(dtype=float), ddof=0)) for col in [*RAW_ACCEL_FEATURES, *KF_ACCEL_FEATURES]}

        eval_jobs = [("CLEAN", "NONE", 0.0, clean_test)]
        for s_idx, scen in enumerate(NOISE_SCENARIOS):
            for l_idx, alpha in enumerate(NOISE_LEVELS):
                seed = RANDOM_STATE + fold_idx * 1000 + s_idx * 100 + l_idx
                eval_jobs.append((f"{scen}_{int(alpha * 100)}", scen, alpha, inject_acceleration_noise(clean_test, scen, alpha, train_stds, seed)))

        for cond_name, scen_name, alpha, test_part in eval_jobs:
            probs = get_aligned_probabilities(model, test_part[B_TEMPORAL_FEATURES])
            preds = predict_with_threshold(probs, threshold)
            fold_rows.append({"test_driver": test_driver, "condition": cond_name, "noise_scenario": scen_name, "noise_level": alpha, "threshold": threshold, "inner_macro_f1": inner_f1, **calculate_classification_metrics(y_test, preds)})
            pred_frames.append(pd.DataFrame({"test_driver": test_driver, "condition": cond_name, "row_index": test_part.index.to_numpy(), "actual": y_test, "predicted": preds, "p_normal": probs[:, 0], "p_drowsy": probs[:, 1], "p_aggressive": probs[:, 2], "threshold": threshold}))
        print(f"  Fold {fold_idx}/6 ({test_driver}) completed | th={threshold:.2f}")

    _, pooled_df, _, saved = save_robustness_outputs(
        pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True),
        "condition", "CLEAN", scenario_order, report_dir, "acceleration_noise",
    )
    print("\nPOOLED OOF SUMMARY:")
    print(pooled_df[["condition", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_recall"]].round(4).to_string(index=False))
    print_completion_report("05_01 - Acceleration Noise Robustness", saved)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run acceleration noise robustness.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    run_acceleration_noise(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
