"""Causal temporal feature naming and computation utilities."""

from typing import Dict, List, Sequence
import numpy as np
import pandas as pd

from src.config import (
    BASE_CONFIGS, B_BASE_SIGNALS, DRIVER_COL, SEGMENT_COL,
    TEMPORAL_STATS, TIMESTAMP_COL, WINDOWS_SECONDS,
)


def temporal_feature_names(
    base_signals: Sequence[str],
    windows: Sequence[int] = WINDOWS_SECONDS,
    stats: Sequence[str] = TEMPORAL_STATS,
) -> List[str]:
    """Return temporal feature names in canonical signal -> window -> stat order."""
    return [
        f"{signal}__{stat}_{window}s"
        for signal in base_signals
        for window in windows
        for stat in stats
    ]


def build_feature_list(
    base_signals: Sequence[str],
    include_temporal: bool = True,
    windows: Sequence[int] = WINDOWS_SECONDS,
    stats: Sequence[str] = TEMPORAL_STATS,
) -> List[str]:
    base = list(base_signals)
    if not include_temporal:
        return base
    return base + temporal_feature_names(base, windows=windows, stats=stats)


def get_official_feature_sets() -> Dict[str, List[str]]:
    feature_sets: Dict[str, List[str]] = {}
    for name, base_signals in BASE_CONFIGS.items():
        feature_sets[f"{name}_BASE"] = build_feature_list(base_signals, include_temporal=False)
        feature_sets[f"{name}_TEMPORAL"] = build_feature_list(base_signals, include_temporal=True)
    return feature_sets


B_TEMPORAL_FEATURES: List[str] = build_feature_list(B_BASE_SIGNALS, include_temporal=True)
assert len(B_TEMPORAL_FEATURES) == 91


def build_signal_groups(base_signals: Sequence[str] = B_BASE_SIGNALS) -> Dict[str, List[str]]:
    return {signal: [signal] + temporal_feature_names([signal]) for signal in base_signals}


def compute_temporal_features(
    df: pd.DataFrame,
    base_signals: Sequence[str],
    windows: Sequence[int] = WINDOWS_SECONDS,
    group_cols: Sequence[str] = (DRIVER_COL, SEGMENT_COL),
    timestamp_col: str = TIMESTAMP_COL,
) -> pd.DataFrame:
    """Compute strictly causal rolling features (mean, std, min, max) per (driver_id, segment_id)."""
    valid_group_cols = [c for c in group_cols if c in df.columns]
    if not valid_group_cols:
        raise ValueError(f"None of the grouping columns {group_cols} exist in DataFrame.")
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found.")

    base_list = list(base_signals)
    temp_cols = temporal_feature_names(base_list, windows=windows)
    out = pd.DataFrame(index=df.index, columns=temp_cols, dtype=float)

    for group_key, group in df.groupby(valid_group_cols, sort=False, dropna=False):
        ordered = group.sort_values(timestamp_col, kind="mergesort")
        timestamps = ordered[timestamp_col].to_numpy(dtype=float)

        if len(timestamps) > 1 and np.any(np.diff(timestamps) < 0):
            raise ValueError(f"Non-monotonic timestamps inside group {group_key}.")

        time_index = pd.to_timedelta(timestamps, unit="s")
        signal_frame = ordered[base_list].astype(float).copy()
        signal_frame.index = time_index

        group_features = {}
        for window in windows:
            rolling = signal_frame.rolling(window=f"{window}s", closed="right", min_periods=1)
            r_mean = rolling.mean()
            r_std = rolling.std(ddof=0).fillna(0.0)
            r_min = rolling.min()
            r_max = rolling.max()

            for signal in base_list:
                group_features[f"{signal}__mean_{window}s"] = r_mean[signal].to_numpy()
                group_features[f"{signal}__std_{window}s"] = r_std[signal].to_numpy()
                group_features[f"{signal}__min_{window}s"] = r_min[signal].to_numpy()
                group_features[f"{signal}__max_{window}s"] = r_max[signal].to_numpy()

        group_df = pd.DataFrame(group_features, index=ordered.index)
        out.loc[ordered.index, temp_cols] = group_df[temp_cols]

    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values detected in computed temporal features.")

    return out


def attach_recomputed_temporal_features(
    df: pd.DataFrame,
    base_signals: Sequence[str] = B_BASE_SIGNALS,
    windows: Sequence[int] = WINDOWS_SECONDS,
) -> pd.DataFrame:
    result = df.copy()
    temporal = compute_temporal_features(result, base_signals=base_signals, windows=windows)
    for col in temporal.columns:
        result[col] = temporal[col].to_numpy()
    return result
