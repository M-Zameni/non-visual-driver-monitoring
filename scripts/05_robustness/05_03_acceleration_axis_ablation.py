"""Acceleration axis ablation (drop X, Y, or Z raw + KF signals and their temporal stats)."""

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
from src.config import AXIS_FEATURES, B_BASE_SIGNALS, DRIVER_COL, DRIVERS, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES, build_feature_list
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "05_robustness"
CONFIGS = {"B_TEMPORAL": B_TEMPORAL_FEATURES}
for _axis, _removed in AXIS_FEATURES.items():
    CONFIGS[f"B_TEMPORAL_NO_AXIS_{_axis}"] = build_feature_list([s for s in B_BASE_SIGNALS if s not in _removed], include_temporal=True)


def run_axis_ablation(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1) -> None:
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)
    fold_rows, pred_frames = [], []

    print("=" * 76)
    print("05_03 - ACCELERATION AXIS ABLATION")
    print("=" * 76)

    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        train_df, test_df = df[df[DRIVER_COL] != test_driver], df[df[DRIVER_COL] == test_driver]
        y_test = test_df[TARGET_COL].to_numpy()
        for cfg_name, feat_cols in CONFIGS.items():
            inner_res, _ = run_inner_lodo_oof(train_df, feat_cols, n_jobs=n_jobs)
            threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res)
            model = make_rf_classifier(n_jobs=n_jobs)
            model.fit(train_df[feat_cols], train_df[TARGET_COL])
            probs = get_aligned_probabilities(model, test_df[feat_cols])
            preds = predict_with_threshold(probs, threshold)
            fold_rows.append({"test_driver": test_driver, "configuration": cfg_name, "n_features": len(feat_cols), "threshold": threshold, "inner_macro_f1": inner_f1, **calculate_classification_metrics(y_test, preds)})
            pred_frames.append(pd.DataFrame({"test_driver": test_driver, "configuration": cfg_name, "row_index": test_df.index.to_numpy(), "actual": y_test, "predicted": preds, "p_drowsy": probs[:, 1], "threshold": threshold}))
        print(f"  Fold {fold_idx}/6 ({test_driver}) completed.")

    _, pooled_df, _, saved = save_robustness_outputs(
        pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True),
        "configuration", "B_TEMPORAL", list(CONFIGS.keys()), report_dir, "acceleration_axis_ablation",
    )
    print("\nPOOLED OOF SUMMARY:")
    print(pooled_df[["configuration", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_recall"]].round(4).to_string(index=False))
    print_completion_report("05_03 - Acceleration Axis Ablation", saved)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run acceleration axis ablation.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    run_axis_ablation(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
