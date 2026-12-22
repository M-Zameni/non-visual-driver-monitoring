"""Shared summary & delta reporting helpers for robustness experiments."""

from pathlib import Path
from typing import List, Sequence
import pandas as pd

from src.metrics import calculate_classification_metrics

SUMMARY_METRICS = [
    "accuracy", "balanced_accuracy", "macro_f1",
    "drowsy_precision", "drowsy_recall", "drowsy_f1",
    "drowsy_false_alarm_rate", "predicted_drowsy_share",
]


def save_robustness_outputs(
    fold_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    scenario_col: str,
    baseline_scenario: str,
    scenario_order: Sequence[str],
    report_dir: Path,
    prefix: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Path]]:
    report_dir.mkdir(parents=True, exist_ok=True)

    p_fold = report_dir / f"{prefix}_fold_results.csv"
    p_pred = report_dir / f"{prefix}_predictions.csv"
    p_mean = report_dir / f"{prefix}_mean_fold_summary.csv"
    p_pool = report_dir / f"{prefix}_pooled_summary.csv"
    p_pair = report_dir / f"{prefix}_paired_driver_deltas.csv"
    p_delt = report_dir / f"{prefix}_mean_deltas.csv"

    fold_df.to_csv(p_fold, index=False)
    pred_df.to_csv(p_pred, index=False)

    mean_summary = fold_df.groupby(scenario_col, as_index=False)[SUMMARY_METRICS].mean()
    mean_summary[scenario_col] = pd.Categorical(mean_summary[scenario_col], categories=list(scenario_order), ordered=True)
    mean_summary = mean_summary.sort_values(scenario_col).reset_index(drop=True)
    mean_summary.to_csv(p_mean, index=False)

    pooled_rows = []
    for scen in scenario_order:
        sub = pred_df[pred_df[scenario_col] == scen]
        if not sub.empty:
            pooled_rows.append({scenario_col: scen, **calculate_classification_metrics(sub["actual"].to_numpy(), sub["predicted"].to_numpy())})
    pooled_summary = pd.DataFrame(pooled_rows)
    pooled_summary.to_csv(p_pool, index=False)

    base = fold_df[fold_df[scenario_col] == baseline_scenario].set_index("test_driver")
    delta_metrics = ["accuracy", "balanced_accuracy", "macro_f1", "drowsy_precision", "drowsy_recall", "drowsy_f1"]
    paired_rows = []
    for _, row in fold_df[fold_df[scenario_col] != baseline_scenario].iterrows():
        b_row = base.loc[row["test_driver"]]
        rec = {"test_driver": row["test_driver"], scenario_col: row[scenario_col]}
        for m_name in delta_metrics:
            rec[f"{m_name}_delta"] = float(row[m_name] - b_row[m_name])
        paired_rows.append(rec)

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(p_pair, index=False)
    mean_deltas = paired_df.groupby(scenario_col, as_index=False)[[f"{m}_delta" for m in delta_metrics]].mean() if not paired_df.empty else pd.DataFrame()
    mean_deltas.to_csv(p_delt, index=False)

    saved_paths = [p_fold, p_pred, p_mean, p_pool, p_pair, p_delt]
    return mean_summary, pooled_summary, mean_deltas, saved_paths
