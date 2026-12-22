"""Outer-LODO permutation importance (individual features & base-signal groups)."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src.config import B_BASE_SIGNALS, DRIVER_COL, DRIVERS, RANDOM_STATE, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES, build_signal_groups
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "08_explainability"


def evaluate_permutation_drop(model, X_test, y_test, threshold, base_m, feat_names, fold_idx, test_driver, imp_type, label_name, n_repeats, rng):
    records = []
    for rep in range(1, n_repeats + 1):
        X_perm = X_test.copy()
        perm = rng.permutation(len(X_test))
        X_perm.loc[:, feat_names] = X_test.iloc[perm][feat_names].to_numpy()
        perm_m = calculate_classification_metrics(y_test, predict_with_threshold(get_aligned_probabilities(model, X_perm), threshold), include_per_class=True)
        records.append({
            "fold": fold_idx, "test_driver": test_driver, "importance_type": imp_type,
            "feature_or_group": label_name, "repeat": rep,
            "macro_f1_drop": base_m["macro_f1"] - perm_m["macro_f1"],
            "balanced_accuracy_drop": base_m["balanced_accuracy"] - perm_m["balanced_accuracy"],
            "drowsy_recall_drop": base_m["drowsy_recall"] - perm_m["drowsy_recall"],
            "normal_recall_drop": base_m["normal_recall"] - perm_m["normal_recall"],
            "aggressive_recall_drop": base_m["aggressive_recall"] - perm_m["aggressive_recall"],
        })
    return records


def run_explainability(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_repeats: int = 5, n_jobs: int = -1, objective: str = "mean_driver") -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)
    signal_groups = build_signal_groups(B_BASE_SIGNALS)

    print("=" * 76)
    print(f"08 - PERMUTATION IMPORTANCE EXPLAINABILITY (repeats={n_repeats}, objective={objective})")
    print("=" * 76)

    individual_rows, group_rows, baseline_rows = [], [], []
    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        outer_train, outer_test = df[df[DRIVER_COL] != test_driver], df[df[DRIVER_COL] == test_driver]
        inner_res, _ = run_inner_lodo_oof(outer_train, B_TEMPORAL_FEATURES, n_jobs=n_jobs)
        threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res, objective=objective)
        model = make_rf_classifier(n_jobs=n_jobs)
        model.fit(outer_train[B_TEMPORAL_FEATURES], outer_train[TARGET_COL])

        X_test, y_test = outer_test[B_TEMPORAL_FEATURES].copy(), outer_test[TARGET_COL].to_numpy()
        base_m = calculate_classification_metrics(y_test, predict_with_threshold(get_aligned_probabilities(model, X_test), threshold), include_per_class=True)
        baseline_rows.append({"fold": fold_idx, "test_driver": test_driver, "drowsy_threshold": threshold, "inner_macro_f1": inner_f1, **base_m})

        rng = np.random.default_rng(RANDOM_STATE + fold_idx * 10000)
        for feat in B_TEMPORAL_FEATURES:
            individual_rows.extend(evaluate_permutation_drop(model, X_test, y_test, threshold, base_m, [feat], fold_idx, test_driver, "INDIVIDUAL_FEATURE", feat, n_repeats, rng))
        for grp_name, grp_cols in signal_groups.items():
            group_rows.extend(evaluate_permutation_drop(model, X_test, y_test, threshold, base_m, grp_cols, fold_idx, test_driver, "SIGNAL_GROUP", grp_name, n_repeats, rng))
        print(f"  Fold {fold_idx}/6 ({test_driver}) completed | th={threshold:.2f} | Macro-F1={base_m['macro_f1']:.4f}")

    ind_df, grp_df, base_df = pd.DataFrame(individual_rows), pd.DataFrame(group_rows), pd.DataFrame(baseline_rows)

    def summarize(raw_df: pd.DataFrame) -> pd.DataFrame:
        s = raw_df.groupby("feature_or_group", as_index=False).agg(
            mean_macro_f1_drop=("macro_f1_drop", "mean"), std_macro_f1_drop=("macro_f1_drop", "std"),
            mean_balanced_accuracy_drop=("balanced_accuracy_drop", "mean"), mean_drowsy_recall_drop=("drowsy_recall_drop", "mean"),
            mean_normal_recall_drop=("normal_recall_drop", "mean"), mean_aggressive_recall_drop=("aggressive_recall_drop", "mean"),
        ).sort_values("mean_macro_f1_drop", ascending=False)
        s.insert(0, "rank", range(1, len(s) + 1))
        return s

    ind_summary, grp_summary = summarize(ind_df), summarize(grp_df)
    paths = [
        report_dir / "01_individual_permutation_results.csv",
        report_dir / "02_signal_group_permutation_results.csv",
        report_dir / "03_explainability_baseline_results.csv",
        report_dir / "04_individual_feature_importance_summary.csv",
        report_dir / "05_signal_group_importance_summary.csv",
    ]
    for p, table in zip(paths, [ind_df, grp_df, base_df, ind_summary, grp_summary]):
        table.to_csv(p, index=False)

    print("\nSIGNAL GROUP IMPORTANCE:")
    print(grp_summary.round(5).to_string(index=False))
    print_completion_report("08 - Permutation Importance Explainability", paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run outer-LODO permutation importance.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--objective", choices=["mean_driver", "pooled"], default="mean_driver")
    args = parser.parse_args()
    run_explainability(data_path=args.data, report_dir=args.report_dir, n_repeats=args.n_repeats, n_jobs=args.n_jobs, objective=args.objective)


if __name__ == "__main__":
    main()
