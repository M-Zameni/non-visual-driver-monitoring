"""Nested LODO temporal consistency & causal post-processing (Majority, Persistence, Hysteresis)."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src.config import DRIVER_COL, DRIVERS, REPORTS_DIR, SEGMENT_COL, TARGET_COL, TEMPORAL_FEATURES_PATH, TIMESTAMP_COL
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES
from src.lodo import get_aligned_probabilities, make_rf_classifier, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics, calculate_temporal_transition_metrics
from src.postprocessing import apply_postprocessing_method
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "10_temporal_postprocessing"
CANDIDATES = [
    ("BASELINE", 0.0),
    ("MAJORITY", 3), ("MAJORITY", 5), ("MAJORITY", 7),
    ("PERSISTENCE", 2), ("PERSISTENCE", 3), ("PERSISTENCE", 5),
    ("HYSTERESIS", 0.02), ("HYSTERESIS", 0.05), ("HYSTERESIS", 0.10),
]


def evaluate_candidate(df_probs: pd.DataFrame, method: str, param: float, threshold: float):
    processed = apply_postprocessing_method(df_probs, method=method, parameter=param, threshold=threshold, driver_col=DRIVER_COL, segment_col=SEGMENT_COL, time_col=TIMESTAMP_COL)
    cls_m = calculate_classification_metrics(processed[TARGET_COL].to_numpy(), processed["prediction"].to_numpy())
    tmp_m = calculate_temporal_transition_metrics(processed, true_col=TARGET_COL, pred_col="prediction", chain_cols=(DRIVER_COL, SEGMENT_COL, "chain_id"))
    return processed, {**cls_m, **tmp_m}


def select_best_postprocessor(inner_oof: pd.DataFrame, threshold: float):
    rows = []
    for method, param in CANDIDATES:
        processed, pooled_m = evaluate_candidate(inner_oof, method, param, threshold)
        driver_f1s = [calculate_classification_metrics(grp[TARGET_COL].to_numpy(), grp["prediction"].to_numpy())["macro_f1"] for _, grp in processed.groupby(DRIVER_COL, sort=False)]
        rows.append({"method": method, "parameter": param, "mean_inner_macro_f1": float(np.mean(driver_f1s)), "pooled_inner_macro_f1": pooled_m["macro_f1"], "inner_switch_rate": pooled_m["prediction_switch_rate"], "inner_drowsy_recall": pooled_m["drowsy_recall"]})
    cand_df = pd.DataFrame(rows).sort_values(by=["mean_inner_macro_f1", "inner_switch_rate"], ascending=[False, True])
    best = cand_df.iloc[0]
    return str(best["method"]), float(best["parameter"]), cand_df


def run_nested_postprocessing(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1, objective: str = "mean_driver") -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)

    print("=" * 76)
    print(f"10 - NESTED TEMPORAL POST-PROCESSING (objective={objective})")
    print("=" * 76)

    fold_rows, inner_candidate_frames, baseline_frames, selected_frames = [], [], [], []
    for fold_idx, test_driver in enumerate(DRIVERS, start=1):
        outer_train, outer_test = df[df[DRIVER_COL] != test_driver], df[df[DRIVER_COL] == test_driver]
        inner_res, inner_oof = run_inner_lodo_oof(outer_train, B_TEMPORAL_FEATURES, n_jobs=n_jobs)
        threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res, objective=objective)
        best_method, best_param, inner_cand_df = select_best_postprocessor(inner_oof, threshold)
        inner_cand_df.insert(0, "test_driver", test_driver)
        inner_candidate_frames.append(inner_cand_df)

        model = make_rf_classifier(n_jobs=n_jobs)
        model.fit(outer_train[B_TEMPORAL_FEATURES], outer_train[TARGET_COL])
        probs = get_aligned_probabilities(model, outer_test[B_TEMPORAL_FEATURES])

        outer_df = outer_test[[DRIVER_COL, SEGMENT_COL, TIMESTAMP_COL, TARGET_COL]].copy()
        outer_df["original_row_index"] = outer_test.index.to_numpy()
        outer_df["p_normal"], outer_df["p_drowsy"], outer_df["p_aggressive"] = probs[:, 0], probs[:, 1], probs[:, 2]

        base_proc, base_m = evaluate_candidate(outer_df, "BASELINE", 0.0, threshold)
        sel_proc, sel_m = evaluate_candidate(outer_df, best_method, best_param, threshold)
        base_proc["selected_threshold"] = threshold
        sel_proc["selected_threshold"], sel_proc["selected_method"], sel_proc["selected_parameter"] = threshold, best_method, best_param
        baseline_frames.append(base_proc)
        selected_frames.append(sel_proc)

        for variant, m_name, param_val, metrics in [("NESTED_BASELINE", "BASELINE", 0.0, base_m), ("NESTED_SELECTED", best_method, best_param, sel_m)]:
            fold_rows.append({"fold": fold_idx, "test_driver": test_driver, "variant": variant, "method": m_name, "parameter": param_val, "threshold": threshold, "inner_macro_f1": inner_f1, **metrics})
        print(f"  Fold {fold_idx}/6 ({test_driver}) | selected={best_method}({best_param}) | Macro-F1: {base_m['macro_f1']:.4f} -> {sel_m['macro_f1']:.4f} | Switch rate: {base_m['prediction_switch_rate']:.4f} -> {sel_m['prediction_switch_rate']:.4f}")

    fold_df = pd.DataFrame(fold_rows)
    base_all, sel_all = pd.concat(baseline_frames, ignore_index=True), pd.concat(selected_frames, ignore_index=True)
    pooled_rows = []
    for variant, table in [("NESTED_BASELINE", base_all), ("NESTED_SELECTED", sel_all)]:
        pooled_rows.append({"variant": variant, **calculate_classification_metrics(table[TARGET_COL].to_numpy(), table["prediction"].to_numpy()), **calculate_temporal_transition_metrics(table, true_col=TARGET_COL, pred_col="prediction", chain_cols=(DRIVER_COL, SEGMENT_COL, "chain_id"))})
    pooled_df = pd.DataFrame(pooled_rows)

    paths = [
        report_dir / "01_nested_postprocessing_fold_results.csv",
        report_dir / "02_inner_postprocessing_candidates.csv",
        report_dir / "03_nested_postprocessing_pooled_summary.csv",
        report_dir / "04_nested_postprocessing_predictions.csv",
    ]
    for p, table in zip(paths, [fold_df, pd.concat(inner_candidate_frames, ignore_index=True), pooled_df, sel_all]):
        table.to_csv(p, index=False)

    print("\nPOOLED OOF COMPARISON:")
    cols = ["variant", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_precision", "drowsy_recall", "drowsy_f1", "drowsy_false_alarm_rate", "predicted_transitions", "false_switches", "prediction_switch_rate"]
    print(pooled_df[cols].round(4).to_string(index=False))
    print_completion_report("10 - Nested Temporal Post-Processing", paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run nested LODO temporal post-processing.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--objective", choices=["mean_driver", "pooled"], default="mean_driver")
    args = parser.parse_args()
    run_nested_postprocessing(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs, objective=args.objective)


if __name__ == "__main__":
    main()
