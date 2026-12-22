"""Unified data preparation and strictly causal temporal feature engineering."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src.config import (
    ALL_BASE_SIGNALS, DRIVER_COL, DRIVERS, EXCLUDED_TIES_PATH, EXPECTED_ROWS,
    EXPECTED_SEGMENTS, METADATA_COLUMNS, RATIO_COLUMNS, RAW_DIR, REPORTS_DIR,
    SEGMENT_COL, TEMPORAL_FEATURES_PATH, TIMESTAMP_COL, TRIP_COL, WINDOWS_SECONDS,
)
from src.data import assign_segments, drop_exact_duplicates, extract_label_metadata, read_driver_raw
from src.features import compute_temporal_features, temporal_feature_names
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "02_data_preparation"


def prepare_dataset(
    raw_dir: Path = RAW_DIR,
    output_path: Path = TEMPORAL_FEATURES_PATH,
    ties_path: Path = EXCLUDED_TIES_PATH,
    report_dir: Path = REPORT_DIR,
    strict_uah_counts: bool = True,
) -> pd.DataFrame:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ties_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    all_parts, excluded_ties, prep_summary_rows, segment_audit_rows = [], [], [], []
    expected_temp_cols = temporal_feature_names(ALL_BASE_SIGNALS, windows=WINDOWS_SECONDS)

    print("=" * 76)
    print("02 - UNIFIED DATASET PREPARATION & CAUSAL TEMPORAL FEATURES")
    print("=" * 76)

    for driver in DRIVERS:
        df = read_driver_raw(driver, raw_dir=raw_dir)
        raw_rows = len(df)
        required = [*ALL_BASE_SIGNALS, *RATIO_COLUMNS, TIMESTAMP_COL]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{driver}: missing required columns {missing}")

        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].isna().any() or not np.isfinite(df[col].to_numpy(dtype=float)).all():
                raise ValueError(f"{driver}: missing or non-finite values in '{col}'")

        df, duplicates_removed = drop_exact_duplicates(df)
        df[DRIVER_COL] = driver
        df[SEGMENT_COL] = assign_segments(df[TIMESTAMP_COL])
        df[TRIP_COL] = df[SEGMENT_COL]

        actual_segments = int(df[SEGMENT_COL].nunique())
        if strict_uah_counts and actual_segments != EXPECTED_SEGMENTS[driver]:
            raise ValueError(f"{driver}: expected {EXPECTED_SEGMENTS[driver]} segments, found {actual_segments}")

        label_meta = extract_label_metadata(df)
        for col in label_meta.columns:
            df[col] = label_meta[col]

        temporal_df = compute_temporal_features(df, base_signals=ALL_BASE_SIGNALS, windows=WINDOWS_SECONDS)
        df = pd.concat([df, temporal_df], axis=1)

        for seg_id, seg in df.groupby(SEGMENT_COL, sort=True):
            ts = seg[TIMESTAMP_COL].to_numpy(dtype=float)
            diffs = np.diff(ts)
            pos_diffs = diffs[diffs > 0]
            segment_audit_rows.append({
                "driver_id": driver, "segment_id": int(seg_id),
                "rows_before_tie_exclusion": len(seg), "excluded_ties": int(seg["label_tie_flag"].sum()),
                "usable_rows": int((~seg["label_tie_flag"]).sum()),
                "timestamp_start": float(ts[0]), "timestamp_end": float(ts[-1]),
                "median_positive_interval": float(np.median(pos_diffs)) if len(pos_diffs) else np.nan,
                "zero_intervals": int((diffs == 0).sum()), "negative_intervals": int((diffs < 0).sum()),
                "intervals_over_1_5s": int((diffs > 1.5).sum()),
            })

        tie_mask = df["label_tie_flag"].to_numpy(dtype=bool)
        if np.any(tie_mask):
            excluded_ties.append(df.loc[tie_mask, [*ALL_BASE_SIGNALS, *METADATA_COLUMNS]].copy())

        usable = df.loc[~tie_mask, [*ALL_BASE_SIGNALS, *expected_temp_cols, *METADATA_COLUMNS]].copy()
        if strict_uah_counts and len(usable) != EXPECTED_ROWS[driver]:
            raise ValueError(f"{driver}: expected {EXPECTED_ROWS[driver]} usable rows, found {len(usable)}")

        all_parts.append(usable)
        prep_summary_rows.append({
            "driver_id": driver, "raw_rows": raw_rows, "duplicates_removed": duplicates_removed,
            "segments": actual_segments, "exact_label_ties_excluded": int(tie_mask.sum()),
            "ratio_sum_anomalies_retained": int(usable["ratio_sum_flag"].sum()), "final_model_rows": len(usable),
        })
        print(f"  {driver}: raw={raw_rows:,} | dups_removed={duplicates_removed} | segments={actual_segments} | ties_excluded={int(tie_mask.sum())} | final_rows={len(usable):,}")

    final_df = pd.concat(all_parts, ignore_index=True)
    if not np.isfinite(final_df[[*ALL_BASE_SIGNALS, *expected_temp_cols]].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values found in final feature matrix.")

    prep_summary_path = report_dir / "01_preparation_summary.csv"
    seg_audit_path = report_dir / "02_temporal_segment_audit.csv"

    final_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    (pd.concat(excluded_ties, ignore_index=True) if excluded_ties else pd.DataFrame()).to_csv(ties_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(prep_summary_rows).to_csv(prep_summary_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(segment_audit_rows).to_csv(seg_audit_path, index=False, encoding="utf-8-sig")

    print_completion_report(
        "02 - Unified Dataset Preparation & Temporal Features",
        [output_path, ties_path, prep_summary_path, seg_audit_path],
        notes=[f"Final dataset shape: {final_df.shape[0]:,} rows x {final_df.shape[1]} columns (11 base + 132 temporal + metadata)."],
    )
    return final_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare unified temporal feature dataset.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--no-strict-counts", action="store_true")
    args = parser.parse_args()
    prepare_dataset(raw_dir=args.raw_dir, output_path=args.output, strict_uah_counts=not args.no_strict_counts)


if __name__ == "__main__":
    main()
