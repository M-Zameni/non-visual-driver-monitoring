"""Classification, uncertainty, soft-target, and temporal transition metrics."""

from typing import Dict, Sequence
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_recall_fscore_support,
)

from src.config import CLASSES


def calculate_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    include_per_class: bool = False,
) -> Dict[str, float]:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(y_true_arr, y_pred_arr, labels=CLASSES, zero_division=0)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=CLASSES)

    drowsy_idx = CLASSES.index("Drowsy")
    drowsy_fp = int(cm[:, drowsy_idx].sum() - cm[drowsy_idx, drowsy_idx])
    actual_non_drowsy = int(cm.sum() - cm[drowsy_idx, :].sum())
    drowsy_far = drowsy_fp / actual_non_drowsy if actual_non_drowsy > 0 else np.nan

    result: Dict[str, float] = {
        "n_samples": int(len(y_true_arr)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, labels=CLASSES, average="macro", zero_division=0)),
        "drowsy_precision": float(precision[drowsy_idx]),
        "drowsy_recall": float(recall[drowsy_idx]),
        "drowsy_f1": float(f1[drowsy_idx]),
        "drowsy_false_alarm_rate": float(drowsy_far),
        "predicted_drowsy_share": float(np.mean(y_pred_arr == "Drowsy")),
        "true_drowsy_share": float(np.mean(y_true_arr == "Drowsy")),
    }

    if include_per_class:
        for i, cls_name in enumerate(CLASSES):
            key = cls_name.lower()
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - tp - fp - fn
            result[f"{key}_precision"] = float(precision[i])
            result[f"{key}_recall"] = float(recall[i])
            result[f"{key}_f1"] = float(f1[i])
            result[f"{key}_false_alarm_rate"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return result


def calculate_uncertainty_scores(probabilities: np.ndarray) -> Dict[str, np.ndarray]:
    probs = np.asarray(probabilities, dtype=float)
    sorted_probs = np.sort(probs, axis=1)
    max_p, second_p = sorted_probs[:, -1], sorted_probs[:, -2]
    clipped = np.clip(probs, 1e-12, 1.0)
    entropy = -np.sum(clipped * np.log(clipped), axis=1) / np.log(probs.shape[1])
    return {
        "MAX_PROBABILITY": 1.0 - max_p,
        "PROBABILITY_MARGIN": 1.0 - (max_p - second_p),
        "PREDICTIVE_ENTROPY": entropy,
    }


def calculate_soft_target_metrics(probabilities: np.ndarray, soft_targets: np.ndarray) -> Dict[str, float]:
    valid = np.isfinite(soft_targets).all(axis=1)
    if not np.any(valid):
        return {"soft_target_mse": float("nan"), "soft_target_brier": float("nan"), "soft_target_rows": 0}
    p, q = probabilities[valid], soft_targets[valid]
    return {
        "soft_target_mse": float(np.mean((p - q) ** 2)),
        "soft_target_brier": float(np.mean(np.sum((p - q) ** 2, axis=1))),
        "soft_target_rows": int(valid.sum()),
    }


def calculate_temporal_transition_metrics(df: pd.DataFrame, true_col: str, pred_col: str, chain_cols: Sequence[str]) -> Dict[str, float]:
    valid_pairs = true_transitions = predicted_transitions = false_switches = missed_transitions = exact_matches = 0
    for _, chain in df.groupby(list(chain_cols), sort=False):
        if len(chain) < 2:
            continue
        t_arr, p_arr = chain[true_col].to_numpy(), chain[pred_col].to_numpy()
        t_changed, p_changed = t_arr[1:] != t_arr[:-1], p_arr[1:] != p_arr[:-1]
        valid_pairs += len(t_changed)
        true_transitions += int(np.sum(t_changed))
        predicted_transitions += int(np.sum(p_changed))
        false_switches += int(np.sum(p_changed & ~t_changed))
        missed_transitions += int(np.sum(t_changed & ~p_changed))
        exact_matches += int(np.sum(t_changed & p_changed & (p_arr[:-1] == t_arr[:-1]) & (p_arr[1:] == t_arr[1:])))

    stable_true = valid_pairs - true_transitions
    return {
        "valid_adjacent_pairs": int(valid_pairs),
        "true_transitions": int(true_transitions),
        "predicted_transitions": int(predicted_transitions),
        "false_switches": int(false_switches),
        "missed_true_transitions": int(missed_transitions),
        "exact_transition_matches": int(exact_matches),
        "true_transition_rate": float(true_transitions / valid_pairs) if valid_pairs else np.nan,
        "prediction_switch_rate": float(predicted_transitions / valid_pairs) if valid_pairs else np.nan,
        "false_switch_rate_all_pairs": float(false_switches / valid_pairs) if valid_pairs else np.nan,
        "false_switch_rate_when_true_stable": float(false_switches / stable_true) if stable_true > 0 else np.nan,
        "missed_transition_rate": float(missed_transitions / true_transitions) if true_transitions > 0 else np.nan,
        "exact_transition_match_rate": float(exact_matches / true_transitions) if true_transitions > 0 else np.nan,
        "stable_prediction_rate": float((valid_pairs - predicted_transitions) / valid_pairs) if valid_pairs else np.nan,
    }
