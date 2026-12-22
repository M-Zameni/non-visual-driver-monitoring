"""Causal temporal chain builder and post-processing filters (Majority, Persistence, Hysteresis)."""

from collections import Counter
from typing import List, Sequence
import numpy as np
import pandas as pd

from src.config import DRIVER_COL, MAX_TEMPORAL_GAP_SECONDS, SEGMENT_COL, TIMESTAMP_COL
from src.lodo import predict_with_threshold


def prepare_temporal_chains(
    df: pd.DataFrame,
    driver_col: str = DRIVER_COL,
    segment_col: str = SEGMENT_COL,
    time_col: str = TIMESTAMP_COL,
    max_gap_seconds: float = MAX_TEMPORAL_GAP_SECONDS,
) -> pd.DataFrame:
    sort_cols = [driver_col, segment_col, time_col]
    if "original_row_index" in df.columns:
        sort_cols.append("original_row_index")
    ordered = df.sort_values(sort_cols, kind="mergesort").copy()
    ordered["time_gap"] = ordered.groupby([driver_col, segment_col])[time_col].diff()
    valid_gap = ordered["time_gap"].gt(0) & ordered["time_gap"].le(max_gap_seconds)
    ordered["chain_start"] = ordered["time_gap"].isna() | ~valid_gap
    ordered["chain_id"] = ordered.groupby([driver_col, segment_col])["chain_start"].cumsum().astype(int)
    ordered["chain_key"] = (
        ordered[driver_col].astype(str) + "_" + ordered[segment_col].astype(str) + "_" + ordered["chain_id"].astype(str)
    )
    return ordered


def majority_filter(labels: Sequence[str], window: int) -> List[str]:
    seq = list(labels)
    output: List[str] = []
    for i in range(len(seq)):
        history = seq[max(0, i - window + 1) : i + 1]
        counts = Counter(history)
        max_count = max(counts.values())
        winners = {lbl for lbl, cnt in counts.items() if cnt == max_count}
        if len(winners) == 1:
            selected = next(iter(winners))
        elif output and output[-1] in winners:
            selected = output[-1]
        else:
            selected = seq[i]
        output.append(selected)
    return output


def persistence_filter(labels: Sequence[str], minimum_length: int) -> List[str]:
    seq = list(labels)
    if not seq:
        return []
    output: List[str] = [seq[0]]
    current_class = seq[0]
    candidate_class = None
    candidate_count = 0
    for candidate in seq[1:]:
        if candidate == current_class:
            candidate_class, candidate_count = None, 0
        elif candidate == candidate_class:
            candidate_count += 1
        else:
            candidate_class, candidate_count = candidate, 1
        if candidate_class is not None and candidate_count >= minimum_length:
            current_class, candidate_class, candidate_count = candidate_class, None, 0
        output.append(current_class)
    return output


def hysteresis_filter(p_normal: np.ndarray, p_drowsy: np.ndarray, p_aggressive: np.ndarray, threshold: float, delta: float) -> List[str]:
    enter_th, exit_th = min(1.0, threshold + delta), max(0.0, threshold - delta)
    output: List[str] = []
    current_class = None
    for pn, pd_val, pa in zip(p_normal, p_drowsy, p_aggressive):
        non_drowsy = "Aggressive" if pa > pn else "Normal"
        if current_class is None:
            current_class = "Drowsy" if pd_val >= enter_th else non_drowsy
        elif current_class == "Drowsy":
            if pd_val < exit_th:
                current_class = non_drowsy
        else:
            current_class = "Drowsy" if pd_val >= enter_th else non_drowsy
        output.append(current_class)
    return output


def apply_postprocessing_method(
    df: pd.DataFrame, method: str, parameter: float, threshold: float,
    driver_col: str = DRIVER_COL, segment_col: str = SEGMENT_COL, time_col: str = TIMESTAMP_COL,
) -> pd.DataFrame:
    result = prepare_temporal_chains(df, driver_col=driver_col, segment_col=segment_col, time_col=time_col)
    probs = result[["p_normal", "p_drowsy", "p_aggressive"]].to_numpy(dtype=float)
    result["baseline_prediction"] = predict_with_threshold(probs, threshold)
    result["prediction"] = result["baseline_prediction"].copy()
    if method == "BASELINE":
        return result

    for _, group in result.groupby([driver_col, segment_col, "chain_id"], sort=False):
        idx = group.index
        base_labels = group["baseline_prediction"].tolist()
        if method == "MAJORITY":
            preds = majority_filter(base_labels, int(parameter))
        elif method == "PERSISTENCE":
            preds = persistence_filter(base_labels, int(parameter))
        elif method == "HYSTERESIS":
            preds = hysteresis_filter(
                group["p_normal"].to_numpy(dtype=float), group["p_drowsy"].to_numpy(dtype=float),
                group["p_aggressive"].to_numpy(dtype=float), threshold=threshold, delta=float(parameter),
            )
        else:
            raise ValueError(f"Unknown post-processing method: {method}")
        result.loc[idx, "prediction"] = preds
    return result
