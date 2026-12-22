"""Performance breakdown by reference behavioral-ratio ambiguity margin."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src.config import DRIVER_COL, DRIVERS, RATIO_COLUMNS, RAW_DIR, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import ensure_ratio_columns, load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "05_robustness"
AMBIGUITY_BINS = ["VERY_AMBIGUOUS", "AMBIGUOUS", "MODERATE", "CLEARER"]


def assign_ambiguity_bins(margins: np.ndarray) -> pd.Categorical:
    labels = np.where(margins <= 0.01, "VERY_AMBIGUOUS", np.where(margins <= 0.05, "AMBIGUOUS", np.where(margins <= 0.10, "MODERATE", "CLEARER")))
    return pd.Categorical(labels, categories=AMBIGUITY_BINS, ordered=True)


def run_ambiguous_labels(data_path: Path = TEMPORAL_FEATURES_PATH, raw_dir: Path = RAW_DIR, report_dir: Path = REPORT_DIR, n_jobs: int = -1) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)
    df, align_audit = ensure_ratio_columns(df, raw_dir=raw_dir)

    sorted_r = np.sort(df[RATIO_COLUMNS].to_numpy(dtype=float), axis=1)
    df["ambiguity_margin"] = sorted_r[:, -1] - sorted_r[:, -2]
    df["ambiguity_group"] = assign_ambiguity_bins(df["ambiguity_margin"].to_numpy())

    print("=" * 76)
    print("05_09 - AMBIGUOUS LABEL ANALYSIS")
    print("=" * 76)

    fold_rows, pred_frames = [], []
    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        train_df, test_df = df[df[DRIVER_COL] != test_driver], df[df[DRIVER_COL] == test_driver]
        inner_res, _ = run_inner_lodo_oof(train_df, B_TEMPORAL_FEATURES, n_jobs=n_jobs)
        threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res)
        model = make_rf_classifier(n_jobs=n_jobs)
        model.fit(train_df[B_TEMPORAL_FEATURES], train_df[TARGET_COL])
        probs = get_aligned_probabilities(model, test_df[B_TEMPORAL_FEATURES])
        preds = predict_with_threshold(probs, threshold)

        fold_pred = pd.DataFrame({
            "fold": fold_idx, "test_driver": test_driver, "row_index": test_df.index.to_numpy(),
            "actual": test_df[TARGET_COL].to_numpy(), "predicted": preds,
            "ambiguity_margin": test_df["ambiguity_margin"].to_numpy(),
            "ambiguity_group": test_df["ambiguity_group"].astype(str).to_numpy(),
            "p_normal": probs[:, 0], "p_drowsy": probs[:, 1], "p_aggressive": probs[:, 2], "threshold": threshold,
        })
        pred_frames.append(fold_pred)
        for grp_name in ["ALL", *AMBIGUITY_BINS]:
            sub = fold_pred if grp_name == "ALL" else fold_pred[fold_pred["ambiguity_group"] == grp_name]
            if not sub.empty:
                fold_rows.append({"fold": fold_idx, "test_driver": test_driver, "scenario": grp_name, "threshold": threshold, "inner_macro_f1": inner_f1, **calculate_classification_metrics(sub["actual"].to_numpy(), sub["predicted"].to_numpy())})
        print(f"  Fold {fold_idx}/6 ({test_driver}) completed | th={threshold:.2f}")

    fold_df, pred_df = pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True)
    pooled_rows = []
    for grp_name in ["ALL", *AMBIGUITY_BINS]:
        sub = pred_df if grp_name == "ALL" else pred_df[pred_df["ambiguity_group"] == grp_name]
        if not sub.empty:
            pooled_rows.append({"scenario": grp_name, **calculate_classification_metrics(sub["actual"].to_numpy(), sub["predicted"].to_numpy())})
    pooled_df = pd.DataFrame(pooled_rows)

    paths = [
        report_dir / "ambiguous_labels_ratio_alignment_audit.csv",
        report_dir / "ambiguous_labels_fold_results.csv",
        report_dir / "ambiguous_labels_predictions.csv",
        report_dir / "ambiguous_labels_pooled_summary.csv",
    ]
    for p, table in zip(paths, [align_audit, fold_df, pred_df, pooled_df]):
        table.to_csv(p, index=False)

    print("\nPOOLED OOF SUMMARY:")
    print(pooled_df[["scenario", "n_samples", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_recall"]].round(4).to_string(index=False))
    print_completion_report("05_09 - Ambiguous Label Analysis", paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ambiguous label analysis.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    run_ambiguous_labels(data_path=args.data, raw_dir=args.raw_dir, report_dir=args.report_dir, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
