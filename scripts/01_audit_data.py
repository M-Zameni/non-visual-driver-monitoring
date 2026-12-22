"""Consolidated raw data, duplicate, signal quality, label semantics, trip, and leakage audit."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src.config import (
    ALL_BASE_SIGNALS, BASE_CONFIGS, CLASSES, DRIVERS, RATIO_COLUMNS,
    RATIO_SUM_TOLERANCE, RAW_DIR, REPORTS_DIR, TIE_TOLERANCE, TIMESTAMP_COL, TRIP_ORDER,
)
from src.data import assign_segments, drop_exact_duplicates, read_driver_raw
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "01_data_audit"

FORBIDDEN_NON_FEATURE_COLUMNS = {
    "Unnamed: 0", TIMESTAMP_COL,
    "Latitude coordinate (degrees)", "Longitude coordinate (degrees)", "Altitude (meters)",
    "Vertical accuracy (degrees)", "Horizontal accuracy (degrees)", "Course (degrees)",
    "Boolean of system activated (1 if >50km/h)",
    "GPS speed (km/h) [same as in RAW GPS]", "GPS speed (km/h) [same as in RAW GPS]]",
    "X: car position relative to lane center (meters)", "Phi: car angle relative to lane curvature (degrees)",
    "W: road width (meters)",
    "State of the lane det. algorithm [-1=calibrating, 0=initializing, 1=undetected, 2=detected/running]",
    "Distance to ahead vehicle in current lane (meters) [value -1 means no car is detected in front]",
    "Time of impact to ahead vehicle (seconds) [distance related to own speed]",
    "Number of detected vehicles in this frame (traffic)",
    "Maximum allowed speed of current road (km/h)",
    "Reliability of obtained maxspeed (0=unknown, 1=reliable, 2=used previously obtained maxspeed,3=estimated by type of road)",
    "Type of road (motorway, trunk, secondary...)", "Number of lanes in current road",
    "Estimated current lane (1=right lane, 2=first left lane, 3=second left lane, etc) [experimental]",
    "GPS Latitude used to query OSM (degrees)", "GPS Longitude used to query OSM (degrees)",
    "OSM delay to answer query (seconds)", *RATIO_COLUMNS, "Behavior",
}


def expected_trip_class(trip_name: str) -> str:
    if trip_name.startswith("NORMAL"):
        return "Normal"
    if trip_name.startswith("DROWSY"):
        return "Drowsy"
    if trip_name.startswith("AGGRESSIVE"):
        return "Aggressive"
    raise ValueError(f"Unknown trip prefix: {trip_name}")


def run_audit(raw_dir: Path = RAW_DIR, report_dir: Path = REPORT_DIR) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    allowed_set = set(ALL_BASE_SIGNALS)
    file_rows, signal_rows, label_rows = [], [], []
    adjacent_ts_rows, trip_agreement_rows, leakage_rows = [], [], []

    print("=" * 76)
    print("01 - CONSOLIDATED RAW DATA & LEAKAGE AUDIT")
    print("=" * 76)

    for driver in DRIVERS:
        path = raw_dir / f"{driver}_merged.csv"
        df = read_driver_raw(driver, raw_dir=raw_dir)
        _, exact_dup_count = drop_exact_duplicates(df)

        ts = pd.to_numeric(df[TIMESTAMP_COL], errors="coerce") if TIMESTAMP_COL in df.columns else None
        repeated_ts_pairs = 0
        if ts is not None:
            same_next = ts.eq(ts.shift(-1))
            for idx in np.flatnonzero(same_next.to_numpy()):
                repeated_ts_pairs += 1
                a, b = df.iloc[idx], df.iloc[idx + 1]
                differing = [c for c in df.columns if not ((pd.isna(a[c]) and pd.isna(b[c])) or a[c] == b[c])]
                adjacent_ts_rows.append({
                    "driver": driver, "row_a": int(idx), "row_b": int(idx + 1),
                    "timestamp": float(ts.iloc[idx]), "n_differing_cols": len(differing),
                    "differing_cols": "; ".join(differing[:15]),
                })

        file_rows.append({
            "driver": driver, "file": path.name, "rows": len(df), "columns": len(df.columns),
            "exact_duplicate_rows": exact_dup_count, "adjacent_repeated_timestamp_pairs": repeated_ts_pairs,
            "missing_base_signals": "; ".join([c for c in ALL_BASE_SIGNALS if c not in df.columns]),
            "missing_label_columns": "; ".join([c for c in RATIO_COLUMNS if c not in df.columns]),
        })

        for col in [TIMESTAMP_COL, *ALL_BASE_SIGNALS]:
            if col not in df.columns:
                continue
            num = pd.to_numeric(df[col], errors="coerce")
            finite = num[np.isfinite(num)]
            signal_rows.append({
                "driver": driver, "signal": col, "missing": int(df[col].isna().sum()),
                "non_numeric": int((df[col].notna() & num.isna()).sum()), "infinite": int(np.isinf(num).sum()),
                "min": float(finite.min()) if len(finite) else np.nan,
                "p01": float(finite.quantile(0.01)) if len(finite) else np.nan,
                "median": float(finite.median()) if len(finite) else np.nan,
                "p99": float(finite.quantile(0.99)) if len(finite) else np.nan,
                "max": float(finite.max()) if len(finite) else np.nan,
                "mean": float(finite.mean()) if len(finite) else np.nan,
                "std": float(finite.std()) if len(finite) > 1 else np.nan,
            })

        vals = df[RATIO_COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        r_sum = vals.sum(axis=1)
        sorted_vals = np.sort(vals, axis=1)
        margin = sorted_vals[:, -1] - sorted_vals[:, -2]
        ties = np.isclose(sorted_vals[:, -1], sorted_vals[:, -2], atol=TIE_TOLERANCE, rtol=0.0)
        anomalies = np.abs(r_sum - 1.0) > RATIO_SUM_TOLERANCE
        winners = np.asarray(CLASSES)[np.argmax(vals, axis=1)]

        label_rows.append({
            "driver": driver, "rows": len(df), "exact_top_ties": int(ties.sum()),
            "ratio_sum_anomalies_gt_0_01": int(anomalies.sum()),
            "ratio_sum_min": float(r_sum.min()), "ratio_sum_max": float(r_sum.max()),
            "normal_rows": int((winners == "Normal").sum()),
            "drowsy_rows": int((winners == "Drowsy").sum()),
            "aggressive_rows": int((winners == "Aggressive").sum()),
            "margin_le_0_01": int((margin <= 0.01).sum()),
            "margin_le_0_05": int((margin <= 0.05).sum()),
            "margin_le_0_10": int((margin <= 0.10).sum()),
        })

        segments = assign_segments(df[TIMESTAMP_COL])
        trip_names = TRIP_ORDER.get(driver, [])
        if segments.nunique() == len(trip_names):
            for seg_id, part in df.groupby(segments, sort=True):
                trip_name = trip_names[int(seg_id) - 1]
                expected = expected_trip_class(trip_name)
                part_ratios = part[RATIO_COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                proxy = np.asarray(CLASSES)[np.argmax(part_ratios, axis=1)]
                trip_agreement_rows.append({
                    "driver": driver, "segment_id": int(seg_id), "trip_name": trip_name,
                    "expected_class": expected, "rows": len(part),
                    "agreement_pct": float(np.mean(proxy == expected) * 100.0),
                })

        present_allowed = [c for c in ALL_BASE_SIGNALS if c in df.columns]
        missing_allowed = [c for c in ALL_BASE_SIGNALS if c not in df.columns]
        unclassified = [c for c in df.columns if c not in allowed_set and c not in FORBIDDEN_NON_FEATURE_COLUMNS]
        leakage_rows.append({
            "driver": driver, "rows": len(df), "allowed_signals_present": len(present_allowed),
            "missing_allowed": "; ".join(missing_allowed), "unclassified_columns": "; ".join(unclassified),
            "config_A_ready": all(c in df.columns for c in BASE_CONFIGS["A_Speed"]),
            "config_B_ready": all(c in df.columns for c in BASE_CONFIGS["B_Speed_Raw_Filtered_Accel"]),
            "config_C_ready": all(c in df.columns for c in BASE_CONFIGS["C_All_Signals"]),
            "status": "PASS" if (not missing_allowed and not unclassified) else "REVIEW",
        })
        print(f"  {driver}: rows={len(df):,} | exact_dups={exact_dup_count} | ties={int(ties.sum())} | ratio_anomalies={int(anomalies.sum())}")

    saved = []
    for filename, table in {
        "01_file_and_duplicate_summary.csv": pd.DataFrame(file_rows),
        "02_signal_quality_summary.csv": pd.DataFrame(signal_rows),
        "03_label_semantics_summary.csv": pd.DataFrame(label_rows),
        "04_adjacent_timestamp_pairs.csv": pd.DataFrame(adjacent_ts_rows),
        "05_trip_design_agreement.csv": pd.DataFrame(trip_agreement_rows),
        "06_feature_leakage_audit.csv": pd.DataFrame(leakage_rows),
    }.items():
        out_path = report_dir / filename
        table.to_csv(out_path, index=False, encoding="utf-8-sig")
        saved.append(out_path)

    print_completion_report("01 - Raw Data & Leakage Audit", saved, notes=["No raw source files were modified."])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run consolidated raw UAH-DriveSet audit.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    run_audit(raw_dir=args.raw_dir, report_dir=args.report_dir)


if __name__ == "__main__":
    main()
