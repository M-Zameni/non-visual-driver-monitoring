"""Centralized configuration for paths, signals, feature sets, and model hyperparameters."""

import os
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_DIR / "reports"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = PROJECT_DIR / "models"

TEMPORAL_FEATURES_PATH = PROCESSED_DIR / "model_dataset_temporal_features.csv"
EXCLUDED_TIES_PATH = PROCESSED_DIR / "excluded_label_ties.csv"

DRIVERS = ["D1", "D2", "D3", "D4", "D5", "D6"]
CLASSES = ["Normal", "Drowsy", "Aggressive"]

DRIVER_COL = "driver_id"
TARGET_COL = "label"
SEGMENT_COL = "segment_id"
TRIP_COL = "trip_id"
TIMESTAMP_COL = "Timestamp (seconds)"

RATIO_COLUMNS = [
    "Ratio normal (base 1)",
    "Ratio drowsy (base 1)",
    "Ratio aggressive (base 1)",
]

METADATA_COLUMNS = [
    DRIVER_COL,
    TARGET_COL,
    *RATIO_COLUMNS,
    "ratio_sum",
    "ratio_sum_flag",
    "label_tie_flag",
    TRIP_COL,
    SEGMENT_COL,
    TIMESTAMP_COL,
]

SPEED_FEATURES = ["Speed (km/h)"]

RAW_ACCEL_FEATURES = [
    "Acceleration in X (Gs)",
    "Acceleration in Y (Gs)",
    "Acceleration in Z (Gs)",
]

KF_ACCEL_FEATURES = [
    "Acceleration in X filtered by KF (Gs)",
    "Acceleration in Y filtered by KF (Gs)",
    "Acceleration in Z filtered by KF (Gs)",
]

ATTITUDE_AND_COURSE_FEATURES = [
    "Roll (degrees)",
    "Pitch (degrees)",
    "Yaw (degrees)",
    "Difcourse: course variation (degrees)",
]

# Canonical base feature sets (A: 1 signal, B: 7 signals, C: 11 signals).
# Configuration B retains raw Z acceleration alongside KF-filtered Z because
# axis ablation and permutation importance show longitudinal Z carries strong
# discriminative signal across driving styles.
BASE_CONFIGS = {
    "A_Speed": SPEED_FEATURES.copy(),
    "B_Speed_Raw_Filtered_Accel": [
        "Speed (km/h)",
        "Acceleration in X (Gs)",
        "Acceleration in Y (Gs)",
        "Acceleration in X filtered by KF (Gs)",
        "Acceleration in Y filtered by KF (Gs)",
        "Acceleration in Z filtered by KF (Gs)",
        "Acceleration in Z (Gs)",
    ],
    "C_All_Signals": [
        "Speed (km/h)",
        "Acceleration in X (Gs)",
        "Acceleration in Y (Gs)",
        "Acceleration in X filtered by KF (Gs)",
        "Acceleration in Y filtered by KF (Gs)",
        "Acceleration in Z filtered by KF (Gs)",
        "Acceleration in Z (Gs)",
        *ATTITUDE_AND_COURSE_FEATURES,
    ],
}

ALL_BASE_SIGNALS = BASE_CONFIGS["C_All_Signals"]
B_BASE_SIGNALS = BASE_CONFIGS["B_Speed_Raw_Filtered_Accel"]

AXIS_FEATURES = {
    "X": ["Acceleration in X (Gs)", "Acceleration in X filtered by KF (Gs)"],
    "Y": ["Acceleration in Y (Gs)", "Acceleration in Y filtered by KF (Gs)"],
    "Z": ["Acceleration in Z (Gs)", "Acceleration in Z filtered by KF (Gs)"],
}

WINDOWS_SECONDS = [5, 10, 20]
TEMPORAL_STATS = ["mean", "std", "min", "max"]

SEGMENT_RESET_THRESHOLD = -1.5
MAX_TEMPORAL_GAP_SECONDS = 1.5
RATIO_SUM_TOLERANCE = 0.01
TIE_TOLERANCE = 1e-12

EXPECTED_SEGMENTS = {"D1": 7, "D2": 7, "D3": 7, "D4": 7, "D5": 7, "D6": 5}
EXPECTED_ROWS = {"D1": 4797, "D2": 5265, "D3": 5398, "D4": 5648, "D5": 5287, "D6": 4514}

TRIP_ORDER = {
    d: [
        "NORMAL1_SECONDARY",
        "NORMAL2_SECONDARY",
        "NORMAL_MOTORWAY",
        "AGGRESSIVE_MOTORWAY",
        "DROWSY_MOTORWAY",
        "AGGRESSIVE_SECONDARY",
        "DROWSY_SECONDARY",
    ]
    for d in ["D1", "D2", "D3", "D4", "D5"]
}
TRIP_ORDER["D6"] = [
    "NORMAL_SECONDARY",
    "NORMAL_MOTORWAY",
    "AGGRESSIVE_MOTORWAY",
    "DROWSY_MOTORWAY",
    "DROWSY_SECONDARY",
]

RANDOM_STATE = 42
N_ESTIMATORS = int(os.getenv("DM_N_ESTIMATORS", "300"))
MIN_SAMPLES_LEAF = 2
DEFAULT_CLASS_WEIGHTS = {"Normal": 1, "Drowsy": 15, "Aggressive": 6}

WEIGHTING_METHODS = {
    "balanced_subsample": "balanced_subsample",
    "balanced": "balanced",
    "custom_1_15_6": DEFAULT_CLASS_WEIGHTS,
}

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
