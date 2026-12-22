"""Data loading, raw CSV cleaning, segment reconstruction, and ratio alignment."""

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.config import (
    CLASSES, DRIVER_COL, DRIVERS, RATIO_COLUMNS, RATIO_SUM_TOLERANCE, RAW_DIR,
    SEGMENT_COL, SEGMENT_RESET_THRESHOLD, TARGET_COL, TEMPORAL_FEATURES_PATH,
    TIE_TOLERANCE, TIMESTAMP_COL,
)


def normalize_columns(columns: Iterable[str]) -> List[str]:
    return [" ".join(str(c).split()) for c in columns]


def read_raw_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    try:
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, sep=None, engine="python", encoding="latin1")
    df.columns = normalize_columns(df.columns)
    return df


def read_driver_raw(driver: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return read_raw_csv(raw_dir / f"{driver}_merged.csv")


def drop_exact_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    index_like = {
        col for col in df.columns
        if col.lower().startswith("unnamed:")
        or col.lower() in {"index", "level_0", "__index_level_0__"}
    }
    subset_cols = [col for col in df.columns if col not in index_like]
    before = len(df)
    dedup = df.drop_duplicates(subset=subset_cols, keep="first").copy()
    return dedup, before - len(dedup)


def assign_segments(timestamps: pd.Series, reset_threshold: float = SEGMENT_RESET_THRESHOLD) -> pd.Series:
    ts = pd.to_numeric(timestamps, errors="coerce")
    starts = (ts.diff() < reset_threshold) | ts.isna()
    if len(starts) > 0:
        starts.iloc[0] = True
    return starts.cumsum().astype(int)


def extract_label_metadata(df: pd.DataFrame) -> pd.DataFrame:
    ratios = df[RATIO_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if ratios.isna().any().any():
        raise ValueError("Missing or non-numeric values in behavioral ratio columns.")
    values = ratios.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite values in behavioral ratio columns.")
    if (values < 0.0).any() or (values > 1.0).any():
        raise ValueError("Behavioral ratio values outside [0, 1].")

    ratio_sums = values.sum(axis=1)
    sorted_vals = np.sort(values, axis=1)
    tie_flag = np.isclose(sorted_vals[:, -1], sorted_vals[:, -2], atol=TIE_TOLERANCE, rtol=0.0)
    ratio_sum_flag = np.abs(ratio_sums - 1.0) > RATIO_SUM_TOLERANCE
    labels = np.asarray(CLASSES, dtype=object)[np.argmax(values, axis=1)]

    return pd.DataFrame(
        {TARGET_COL: labels, "ratio_sum": ratio_sums, "ratio_sum_flag": ratio_sum_flag, "label_tie_flag": tie_flag},
        index=df.index,
    )


def load_temporal_dataset(
    path: Path = TEMPORAL_FEATURES_PATH,
    required_features: Optional[Sequence[str]] = None,
    require_all_drivers: bool = True,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found: {path}. Run `python scripts/02_prepare_dataset.py` first."
        )
    df = pd.read_csv(path)
    df.columns = normalize_columns(df.columns)

    required = [DRIVER_COL, TARGET_COL, SEGMENT_COL, TIMESTAMP_COL]
    if required_features is not None:
        required.extend(required_features)

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing[:10]}")

    df[DRIVER_COL] = df[DRIVER_COL].astype(str)
    df[TARGET_COL] = df[TARGET_COL].astype(str)
    df[TIMESTAMP_COL] = pd.to_numeric(df[TIMESTAMP_COL], errors="raise")

    if df[[DRIVER_COL, TARGET_COL, SEGMENT_COL, TIMESTAMP_COL]].isna().any().any():
        raise ValueError("Missing values detected in metadata columns.")
    if not set(df[TARGET_COL].unique()).issubset(set(CLASSES)):
        raise ValueError(f"Unexpected target labels: {sorted(df[TARGET_COL].unique())}")

    if require_all_drivers:
        df = df[df[DRIVER_COL].isin(DRIVERS)].copy()
        if set(df[DRIVER_COL].unique()) != set(DRIVERS):
            raise ValueError(f"Expected all drivers {DRIVERS}, found {sorted(df[DRIVER_COL].unique())}.")

    if required_features is not None:
        feat_list = list(required_features)
        df[feat_list] = df[feat_list].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(df[feat_list].to_numpy(dtype=float)).all():
            raise ValueError("Non-finite values detected in model features.")

    return df


def ensure_ratio_columns(df: pd.DataFrame, raw_dir: Path = RAW_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Use embedded ratio metadata if present; otherwise align from raw D*_merged.csv."""
    drivers = sorted(df[DRIVER_COL].unique())

    if all(col in df.columns for col in RATIO_COLUMNS):
        out = df.copy()
        out[RATIO_COLUMNS] = out[RATIO_COLUMNS].apply(pd.to_numeric, errors="raise")
        values = out[RATIO_COLUMNS].to_numpy(dtype=float)
        reconstructed = np.asarray(CLASSES, dtype=object)[np.argmax(values, axis=1)]
        mismatches = int(np.sum(reconstructed != out[TARGET_COL].to_numpy()))
        if mismatches > 0:
            raise ValueError(f"Embedded ratio columns mismatch labels on {mismatches} rows.")

        audit_rows = []
        for driver in drivers:
            part = out[out[DRIVER_COL] == driver]
            sums = part[RATIO_COLUMNS].sum(axis=1).to_numpy(dtype=float)
            valid = np.abs(sums - 1.0) <= RATIO_SUM_TOLERANCE
            audit_rows.append({
                "driver_id": driver, "source": "embedded_in_processed_csv",
                "prepared_rows_aligned": len(part), "valid_ratio_rows": int(valid.sum()),
                "invalid_ratio_rows": int((~valid).sum()), "ratio_sum_min": float(sums.min()),
                "ratio_sum_max": float(sums.max()), "ratio_sum_mean": float(sums.mean()), "label_mismatches": 0,
            })
        return out, pd.DataFrame(audit_rows)

    raw_frames, audit_rows = [], []
    for driver in drivers:
        raw = read_driver_raw(driver, raw_dir=raw_dir)
        original_count = len(raw)
        raw, dup_removed = drop_exact_duplicates(raw)
        meta = extract_label_metadata(raw)
        tie_mask = meta["label_tie_flag"].to_numpy(dtype=bool)
        usable = raw.loc[~tie_mask, RATIO_COLUMNS].apply(pd.to_numeric, errors="raise").copy()
        usable[DRIVER_COL] = driver
        usable["_alignment_order"] = np.arange(len(usable))

        ratio_sums = usable[RATIO_COLUMNS].sum(axis=1).to_numpy(dtype=float)
        valid = np.abs(ratio_sums - 1.0) <= RATIO_SUM_TOLERANCE
        raw_frames.append(usable)
        audit_rows.append({
            "driver_id": driver, "source": "aligned_from_raw_csv",
            "raw_original_rows": original_count, "duplicates_removed": dup_removed,
            "exact_ties_removed": int(tie_mask.sum()), "prepared_rows_aligned": len(usable),
            "valid_ratio_rows": int(valid.sum()), "invalid_ratio_rows": int((~valid).sum()),
            "ratio_sum_min": float(ratio_sums.min()), "ratio_sum_max": float(ratio_sums.max()),
            "ratio_sum_mean": float(ratio_sums.mean()), "label_mismatches": 0,
        })

    raw_ratios = pd.concat(raw_frames, ignore_index=True)
    out = df.copy()
    out["_alignment_order"] = out.groupby(DRIVER_COL, sort=False).cumcount()
    out = out.merge(raw_ratios, on=[DRIVER_COL, "_alignment_order"], how="left", validate="one_to_one", sort=False).drop(columns=["_alignment_order"])

    if out[RATIO_COLUMNS].isna().any().any():
        raise ValueError("Missing ratio values after raw alignment.")
    reconstructed = np.asarray(CLASSES, dtype=object)[np.argmax(out[RATIO_COLUMNS].to_numpy(dtype=float), axis=1)]
    mismatches = int(np.sum(reconstructed != out[TARGET_COL].to_numpy()))
    if mismatches > 0:
        raise ValueError(f"Raw/prepared label alignment failed on {mismatches} rows.")
    return out, pd.DataFrame(audit_rows)
