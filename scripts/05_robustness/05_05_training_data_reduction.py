"""Training data reduction (100%, 75%, 50%, 25% driver-label stratified subsampling)."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from _common import save_robustness_outputs
from src.config import DRIVER_COL, DRIVERS, RANDOM_STATE, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "05_robustness"
DATA_FRACTIONS = {"DATA_100": 1.00, "DATA_075": 0.75, "DATA_050": 0.50, "DATA_025": 0.25}


def reduce_training_data(data: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    if fraction == 1.0:
        return data.copy()
    parts = []
    for i, (_, group) in enumerate(data.groupby([DRIVER_COL, TARGET_COL], sort=True)):
        n_keep = min(len(group), max(1, int(round(len(group) * fraction))))
        parts.append(group.sample(n=n_keep, random_state=seed + i, replace=False))
    return pd.concat(parts, axis=0).sort_index()


def run_training_data_reduction(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1) -> None:
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)
    fold_rows, pred_frames = [], []

    print("=" * 76)
    print("05_05 - TRAINING DATA REDUCTION")
    print("=" * 76)

    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        outer_train_full, test_df = df[df[DRIVER_COL] != test_driver].copy(), df[df[DRIVER_COL] == test_driver].copy()
        y_test = test_df[TARGET_COL].to_numpy()
        for s_idx, (scen, frac) in enumerate(DATA_FRACTIONS.items()):
            inner_res, _ = run_inner_lodo_oof(outer_train_full, B_TEMPORAL_FEATURES, n_jobs=n_jobs, transform_inner_train=lambda tr, inner_i: reduce_training_data(tr, frac, seed=RANDOM_STATE + fold_idx * 10000 + inner_i * 100))
            threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res)
            outer_train = reduce_training_data(outer_train_full, frac, seed=RANDOM_STATE + fold_idx * 10000 + s_idx * 100)
            model = make_rf_classifier(n_jobs=n_jobs)
            model.fit(outer_train[B_TEMPORAL_FEATURES], outer_train[TARGET_COL])
            probs = get_aligned_probabilities(model, test_df[B_TEMPORAL_FEATURES])
            preds = predict_with_threshold(probs, threshold)
            fold_rows.append({"test_driver": test_driver, "scenario": scen, "training_fraction": frac, "training_rows": len(outer_train), "threshold": threshold, "inner_macro_f1": inner_f1, **calculate_classification_metrics(y_test, preds)})
            pred_frames.append(pd.DataFrame({"test_driver": test_driver, "scenario": scen, "row_index": test_df.index.to_numpy(), "actual": y_test, "predicted": preds, "p_normal": probs[:, 0], "p_drowsy": probs[:, 1], "p_aggressive": probs[:, 2], "threshold": threshold}))
        print(f"  Fold {fold_idx}/6 ({test_driver}) completed.")

    _, pooled_df, _, saved = save_robustness_outputs(
        pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True),
        "scenario", "DATA_100", list(DATA_FRACTIONS.keys()), report_dir, "training_data_reduction",
    )
    print("\nPOOLED OOF SUMMARY:")
    print(pooled_df[["scenario", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_recall"]].round(4).to_string(index=False))
    print_completion_report("05_05 - Training Data Reduction", saved)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run training data reduction experiment.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    run_training_data_reduction(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
