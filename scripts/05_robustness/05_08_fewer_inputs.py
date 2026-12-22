"""Fewer input features (training-only RF importance ranking; canonical column ordering)."""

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
from src.config import DRIVER_COL, DRIVERS, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "05_robustness"
FEATURE_COUNTS = {"FULL_91": 91, "TOP_40": 40, "TOP_20": 20, "TOP_10": 10}


def select_top_k_features(train_df: pd.DataFrame, k: int, n_jobs: int = -1) -> tuple[list[str], dict[str, float]]:
    selector = make_rf_classifier(n_jobs=n_jobs)
    selector.fit(train_df[B_TEMPORAL_FEATURES], train_df[TARGET_COL])
    importances = selector.feature_importances_
    imp_map = {feat: float(imp) for feat, imp in zip(B_TEMPORAL_FEATURES, importances)}
    if k >= len(B_TEMPORAL_FEATURES):
        return list(B_TEMPORAL_FEATURES), imp_map
    ranking = np.argsort(-importances, kind="mergesort")
    top_set = {B_TEMPORAL_FEATURES[i] for i in ranking[:k]}
    return [f for f in B_TEMPORAL_FEATURES if f in top_set], imp_map


def run_fewer_inputs(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1) -> None:
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)
    fold_rows, pred_frames, audit_rows = [], [], []

    print("=" * 76)
    print("05_08 - FEWER INPUT FEATURES")
    print("=" * 76)

    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        outer_train, test_df = df[df[DRIVER_COL] != test_driver].copy(), df[df[DRIVER_COL] == test_driver].copy()
        y_test = test_df[TARGET_COL].to_numpy()
        for scen, k in FEATURE_COUNTS.items():
            inner_res, _ = run_inner_lodo_oof(outer_train, B_TEMPORAL_FEATURES, n_jobs=n_jobs, select_features_fn=lambda tr: select_top_k_features(tr, k, n_jobs=n_jobs)[0])
            threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res)
            selected_feats, imp_map = select_top_k_features(outer_train, k, n_jobs=n_jobs)
            model = make_rf_classifier(n_jobs=n_jobs)
            model.fit(outer_train[selected_feats], outer_train[TARGET_COL])
            probs = get_aligned_probabilities(model, test_df[selected_feats])
            preds = predict_with_threshold(probs, threshold)
            fold_rows.append({"test_driver": test_driver, "scenario": scen, "n_features": k, "feature_fraction": k / len(B_TEMPORAL_FEATURES), "threshold": threshold, "inner_macro_f1": inner_f1, **calculate_classification_metrics(y_test, preds)})
            pred_frames.append(pd.DataFrame({"test_driver": test_driver, "scenario": scen, "row_index": test_df.index.to_numpy(), "actual": y_test, "predicted": preds, "p_normal": probs[:, 0], "p_drowsy": probs[:, 1], "p_aggressive": probs[:, 2], "threshold": threshold}))
            for rank, feat in enumerate(sorted(selected_feats, key=lambda f: -imp_map[f]), start=1):
                audit_rows.append({"test_driver": test_driver, "scenario": scen, "rank": rank, "feature": feat, "importance": imp_map[feat]})
        print(f"  Fold {fold_idx}/6 ({test_driver}) completed.")

    _, pooled_df, _, saved = save_robustness_outputs(
        pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True),
        "scenario", "FULL_91", list(FEATURE_COUNTS.keys()), report_dir, "fewer_inputs",
    )
    audit_path = report_dir / "fewer_inputs_feature_audit.csv"
    pd.DataFrame(audit_rows).to_csv(audit_path, index=False)
    saved.append(audit_path)

    print("\nPOOLED OOF SUMMARY:")
    print(pooled_df[["scenario", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_recall"]].round(4).to_string(index=False))
    print_completion_report("05_08 - Fewer Input Features", saved)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fewer input features experiment.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    run_fewer_inputs(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
