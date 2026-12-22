"""Shared Random Forest factory, vectorized thresholding, and nested LODO utilities."""

from typing import Callable, Dict, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from src.config import (
    CLASSES, DEFAULT_CLASS_WEIGHTS, DRIVER_COL, MIN_SAMPLES_LEAF,
    N_ESTIMATORS, RANDOM_STATE, TARGET_COL, THRESHOLD_GRID,
)


def make_rf_classifier(
    class_weight=DEFAULT_CLASS_WEIGHTS,
    n_estimators: int = N_ESTIMATORS,
    min_samples_leaf: int = MIN_SAMPLES_LEAF,
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
        class_weight=class_weight, random_state=random_state, n_jobs=n_jobs,
    )


def normalize_probability_matrix(values: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
    row_sums = arr.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 1e-12
    row_sums[zero_rows] = 1.0
    arr = arr / row_sums
    if np.any(zero_rows):
        arr[zero_rows] = 1.0 / arr.shape[1]
    return arr


def get_aligned_probabilities(model, X: pd.DataFrame | np.ndarray, classes: Sequence[str] = CLASSES) -> np.ndarray:
    raw = model.predict_proba(X)
    aligned = np.zeros((len(X), len(classes)), dtype=float)
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
    for src_idx, cls_name in enumerate(model.classes_):
        if cls_name not in class_to_idx:
            raise ValueError(f"Unexpected class label from model: {cls_name}")
        aligned[:, class_to_idx[cls_name]] = raw[:, src_idx]
    return normalize_probability_matrix(aligned)


def predict_argmax(probabilities: np.ndarray, classes: Sequence[str] = CLASSES) -> np.ndarray:
    return np.asarray(classes, dtype=object)[np.argmax(probabilities, axis=1)]


def predict_with_threshold(probabilities: np.ndarray, threshold: float, classes: Sequence[str] = CLASSES) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=float)
    normal_idx, drowsy_idx, aggressive_idx = classes.index("Normal"), classes.index("Drowsy"), classes.index("Aggressive")
    return np.where(probs[:, drowsy_idx] >= threshold, "Drowsy", np.where(probs[:, aggressive_idx] > probs[:, normal_idx], "Aggressive", "Normal"))


def select_threshold_from_inner_oof(
    inner_results: Dict[str, Dict[str, np.ndarray]],
    thresholds: Sequence[float] = THRESHOLD_GRID,
    objective: str = "mean_driver",
) -> Tuple[float, float, pd.DataFrame]:
    if objective not in {"mean_driver", "pooled"}:
        raise ValueError(f"Unsupported objective '{objective}'.")
    if objective == "pooled":
        y_stacked = np.concatenate([v["y_true"] for v in inner_results.values()])
        p_stacked = np.vstack([v["probabilities"] for v in inner_results.values()])

    curve_rows = []
    for threshold in thresholds:
        t = float(threshold)
        driver_f1s = [
            f1_score(res["y_true"], predict_with_threshold(res["probabilities"], t), labels=CLASSES, average="macro", zero_division=0)
            for res in inner_results.values()
        ]
        mean_driver_f1 = float(np.mean(driver_f1s))
        score = float(f1_score(y_stacked, predict_with_threshold(p_stacked, t), labels=CLASSES, average="macro", zero_division=0)) if objective == "pooled" else mean_driver_f1
        curve_rows.append({"threshold": t, "selection_score": score, "mean_inner_macro_f1": mean_driver_f1, "inner_driver_count": len(inner_results)})

    curve = pd.DataFrame(curve_rows)
    best_score = curve["selection_score"].max()
    tied = curve[np.isclose(curve["selection_score"], best_score, atol=1e-12, rtol=0.0)].copy()
    tied["dist_050"] = (tied["threshold"] - 0.50).abs()
    best_row = tied.sort_values(["dist_050", "threshold"]).iloc[0]
    return float(best_row["threshold"]), float(best_row["selection_score"]), curve


def run_inner_lodo_oof(
    outer_train: pd.DataFrame,
    feature_cols: Sequence[str],
    n_jobs: int = -1,
    class_weight=DEFAULT_CLASS_WEIGHTS,
    transform_inner_train: Optional[Callable[[pd.DataFrame, int], pd.DataFrame]] = None,
    transform_inner_valid: Optional[Callable[[pd.DataFrame, pd.DataFrame, int], pd.DataFrame]] = None,
    select_features_fn: Optional[Callable[[pd.DataFrame], Sequence[str]]] = None,
    train_target_col: str = TARGET_COL,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], pd.DataFrame]:
    inner_drivers = sorted(outer_train[DRIVER_COL].unique())
    inner_results: Dict[str, Dict[str, np.ndarray]] = {}
    oof_parts = []

    for inner_idx, valid_driver in enumerate(inner_drivers, start=1):
        inner_train = outer_train[outer_train[DRIVER_COL] != valid_driver].copy()
        inner_valid = outer_train[outer_train[DRIVER_COL] == valid_driver].copy()

        if transform_inner_train is not None:
            inner_train = transform_inner_train(inner_train, inner_idx)
        if transform_inner_valid is not None:
            inner_valid = transform_inner_valid(inner_valid, inner_train, inner_idx)

        cols = list(select_features_fn(inner_train)) if select_features_fn is not None else list(feature_cols)
        if set(inner_train[train_target_col].unique()) != set(CLASSES):
            raise ValueError(f"Inner training fold (valid={valid_driver}) is missing a class.")

        model = make_rf_classifier(class_weight=class_weight, n_jobs=n_jobs)
        model.fit(inner_train[cols], inner_train[train_target_col])
        probs = get_aligned_probabilities(model, inner_valid[cols])

        inner_results[valid_driver] = {"y_true": inner_valid[TARGET_COL].to_numpy(), "probabilities": probs}
        keep_meta = [c for c in [DRIVER_COL, "segment_id", "Timestamp (seconds)", TARGET_COL] if c in inner_valid.columns]
        part = inner_valid[keep_meta].copy()
        part["original_row_index"] = inner_valid.index.to_numpy()
        part["p_normal"], part["p_drowsy"], part["p_aggressive"] = probs[:, 0], probs[:, 1], probs[:, 2]
        oof_parts.append(part)

    return inner_results, pd.concat(oof_parts, ignore_index=True)
