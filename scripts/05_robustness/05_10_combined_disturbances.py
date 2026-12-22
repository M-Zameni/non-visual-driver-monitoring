"""Combined disturbances with physically consistent base perturbation + causal temporal rebuild."""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from _common import save_robustness_outputs
from src.config import B_BASE_SIGNALS, CLASSES, DRIVER_COL, DRIVERS, KF_ACCEL_FEATURES, RANDOM_STATE, RAW_ACCEL_FEATURES, REPORTS_DIR, TARGET_COL, TEMPORAL_FEATURES_PATH
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES, attach_recomputed_temporal_features
from src.lodo import get_aligned_probabilities, make_rf_classifier, predict_with_threshold, run_inner_lodo_oof, select_threshold_from_inner_oof
from src.metrics import calculate_classification_metrics
from src.reporting import print_completion_report

REPORT_DIR = REPORTS_DIR / "05_robustness"
ACCEL_BASE_SIGNALS = [*RAW_ACCEL_FEATURES, *KF_ACCEL_FEATURES]

SCENARIOS = {
    "CLEAN": {"noise": 0.00, "scale": 1.00, "training_fraction": 1.00, "label_noise": 0.00, "drowsy_retention": 1.00},
    "COMBINED_MILD": {"noise": 0.05, "scale": 0.90, "training_fraction": 0.75, "label_noise": 0.05, "drowsy_retention": 0.75},
    "COMBINED_MODERATE": {"noise": 0.10, "scale": 1.20, "training_fraction": 0.50, "label_noise": 0.10, "drowsy_retention": 0.50},
    "COMBINED_SEVERE": {"noise": 0.20, "scale": 1.50, "training_fraction": 0.25, "label_noise": 0.20, "drowsy_retention": 0.25},
}


def disturb_training_data(train_df: pd.DataFrame, cfg: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for driver in sorted(train_df[DRIVER_COL].unique()):
        d_df = train_df[train_df[DRIVER_COL] == driver].copy()
        if cfg["training_fraction"] < 1.0:
            n_keep = max(1, int(np.floor(len(d_df) * cfg["training_fraction"])))
            d_df = d_df.loc[rng.choice(d_df.index.to_numpy(), size=n_keep, replace=False)].copy()
        if cfg["drowsy_retention"] < 1.0:
            drowsy_mask = d_df[TARGET_COL] == "Drowsy"
            drowsy, non_drowsy = d_df[drowsy_mask], d_df[~drowsy_mask]
            if len(drowsy) > 0:
                n_d = max(1, int(np.floor(len(drowsy) * cfg["drowsy_retention"])))
                drowsy = drowsy.loc[rng.choice(drowsy.index.to_numpy(), size=n_d, replace=False)].copy()
            d_df = pd.concat([non_drowsy, drowsy], axis=0)
        parts.append(d_df)

    out = pd.concat(parts, axis=0).sort_index().copy()
    labels = out[TARGET_COL].to_numpy(dtype=object).copy()
    n_corrupt = int(np.floor(len(out) * cfg["label_noise"]))
    if n_corrupt > 0:
        for pos in rng.choice(len(out), size=n_corrupt, replace=False):
            labels[pos] = rng.choice([c for c in CLASSES if c != labels[pos]])
    out["_train_label"] = labels
    return out


def disturb_test_signals_and_rebuild(test_df: pd.DataFrame, train_df: pd.DataFrame, cfg: dict, seed: int) -> pd.DataFrame:
    if cfg["noise"] == 0.0 and cfg["scale"] == 1.0:
        return test_df.copy()
    rng = np.random.default_rng(seed)
    perturbed = test_df.copy()
    if cfg["noise"] > 0.0:
        for col in ACCEL_BASE_SIGNALS:
            sigma = cfg["noise"] * float(np.std(train_df[col].to_numpy(dtype=float), ddof=0))
            perturbed[col] = perturbed[col].to_numpy(dtype=float) + rng.normal(0.0, sigma, size=len(perturbed))
    if cfg["scale"] != 1.0:
        for col in B_BASE_SIGNALS:
            center = float(train_df[col].median())
            perturbed[col] = center + cfg["scale"] * (perturbed[col].to_numpy(dtype=float) - center)
    return attach_recomputed_temporal_features(perturbed, base_signals=B_BASE_SIGNALS)


def run_combined_disturbances(data_path: Path = TEMPORAL_FEATURES_PATH, report_dir: Path = REPORT_DIR, n_jobs: int = -1) -> None:
    df = load_temporal_dataset(data_path, required_features=B_TEMPORAL_FEATURES)
    fold_rows, pred_frames = [], []

    print("=" * 76)
    print("05_10 - COMBINED DISTURBANCES ROBUSTNESS")
    print("=" * 76)

    for s_idx, (scen_name, cfg) in enumerate(SCENARIOS.items()):
        print(f"\nScenario: {scen_name}")
        for fold_idx, test_driver in enumerate(DRIVERS, start=1):
            outer_train, outer_test = df[df[DRIVER_COL] != test_driver].copy(), df[df[DRIVER_COL] == test_driver].copy()
            y_test = outer_test[TARGET_COL].to_numpy()

            inner_res, _ = run_inner_lodo_oof(
                outer_train, B_TEMPORAL_FEATURES, n_jobs=n_jobs,
                transform_inner_train=lambda tr, inner_i: disturb_training_data(tr, cfg, seed=RANDOM_STATE + fold_idx * 100000 + s_idx * 10000 + inner_i * 100),
                transform_inner_valid=lambda va, tr_dist, inner_i: disturb_test_signals_and_rebuild(va, tr_dist, cfg, seed=RANDOM_STATE + fold_idx * 100000 + s_idx * 10000 + inner_i * 100 + 1),
                train_target_col="_train_label",
            )
            threshold, inner_f1, _ = select_threshold_from_inner_oof(inner_res)
            outer_seed = RANDOM_STATE + fold_idx * 100000 + s_idx * 10000 + 9000
            disturbed_train = disturb_training_data(outer_train, cfg, seed=outer_seed)
            disturbed_test = disturb_test_signals_and_rebuild(outer_test, disturbed_train, cfg, seed=outer_seed + 1)

            model = make_rf_classifier(n_jobs=n_jobs)
            model.fit(disturbed_train[B_TEMPORAL_FEATURES], disturbed_train["_train_label"])
            probs = get_aligned_probabilities(model, disturbed_test[B_TEMPORAL_FEATURES])
            preds = predict_with_threshold(probs, threshold)
            metrics = calculate_classification_metrics(y_test, preds)
            fold_rows.append({"scenario": scen_name, "fold": fold_idx, "test_driver": test_driver, "threshold": threshold, "inner_macro_f1": inner_f1, "retained_training_rows": len(disturbed_train), **metrics})
            pred_frames.append(pd.DataFrame({"scenario": scen_name, "fold": fold_idx, "test_driver": test_driver, "row_index": outer_test.index.to_numpy(), "actual": y_test, "predicted": preds, "p_normal": probs[:, 0], "p_drowsy": probs[:, 1], "p_aggressive": probs[:, 2], "threshold": threshold}))
            print(f"  {test_driver}: th={threshold:.2f} | Macro-F1={metrics['macro_f1']:.4f} | Drowsy Recall={metrics['drowsy_recall']:.4f}")

    _, pooled_df, _, saved = save_robustness_outputs(
        pd.DataFrame(fold_rows), pd.concat(pred_frames, ignore_index=True),
        "scenario", "CLEAN", list(SCENARIOS.keys()), report_dir, "combined_disturbances",
    )
    print("\nPOOLED OOF SUMMARY:")
    print(pooled_df[["scenario", "accuracy", "balanced_accuracy", "macro_f1", "drowsy_precision", "drowsy_recall", "drowsy_f1"]].round(4).to_string(index=False))
    print_completion_report("05_10 - Combined Disturbances Robustness", saved)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run combined disturbances robustness.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    run_combined_disturbances(data_path=args.data, report_dir=args.report_dir, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
