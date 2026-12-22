"""Unit tests verifying causality, feature order, thresholding, filters, prototype, and figure generation."""

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from prototype.replay_app import build_replay_figure, generate_synthetic_demo_data, run_segment_inference, train_or_load_fold_bundle
from src.config import CLASSES, DRIVER_COL, DRIVERS, SEGMENT_COL, TIMESTAMP_COL
from src.features import B_TEMPORAL_FEATURES, compute_temporal_features, get_official_feature_sets
from src.lodo import predict_with_threshold, select_threshold_from_inner_oof
from src.metrics import calculate_uncertainty_scores
from src.postprocessing import hysteresis_filter, majority_filter, persistence_filter


class TestDriverMonitoringPipeline(unittest.TestCase):
    def test_canonical_feature_counts(self):
        sets = get_official_feature_sets()
        self.assertEqual(len(sets["A_Speed_BASE"]), 1)
        self.assertEqual(len(sets["A_Speed_TEMPORAL"]), 13)
        self.assertEqual(len(sets["B_Speed_Raw_Filtered_Accel_BASE"]), 7)
        self.assertEqual(len(sets["B_Speed_Raw_Filtered_Accel_TEMPORAL"]), 91)
        self.assertEqual(len(sets["C_All_Signals_BASE"]), 11)
        self.assertEqual(len(sets["C_All_Signals_TEMPORAL"]), 143)
        self.assertEqual(sets["B_Speed_Raw_Filtered_Accel_TEMPORAL"], B_TEMPORAL_FEATURES)

    def test_temporal_features_strictly_causal(self):
        n = 30
        base_df = pd.DataFrame({DRIVER_COL: ["D1"] * n, SEGMENT_COL: [1] * n, TIMESTAMP_COL: np.arange(n, dtype=float), "Speed (km/h)": np.linspace(80.0, 100.0, n)})
        perturbed_df = base_df.copy()
        perturbed_df.loc[15:, "Speed (km/h)"] += 500.0
        f_base = compute_temporal_features(base_df, base_signals=["Speed (km/h)"])
        f_pert = compute_temporal_features(perturbed_df, base_signals=["Speed (km/h)"])
        np.testing.assert_allclose(f_base.iloc[:15].to_numpy(), f_pert.iloc[:15].to_numpy(), atol=1e-12)

    def test_vectorized_threshold_decision_and_tiebreak(self):
        probs = np.array([[0.50, 0.30, 0.20], [0.40, 0.20, 0.40], [0.39, 0.20, 0.41]])
        self.assertEqual(predict_with_threshold(probs, threshold=0.30).tolist(), ["Drowsy", "Normal", "Aggressive"])

    def test_threshold_selection_tiebreak_prefers_050(self):
        inner = {"D1": {"y_true": np.array(["Normal", "Aggressive", "Normal"]), "probabilities": np.array([[0.9, 0.01, 0.09], [0.05, 0.01, 0.94], [0.8, 0.01, 0.19]])}}
        best_th, _, _ = select_threshold_from_inner_oof(inner)
        self.assertAlmostEqual(best_th, 0.50, places=2)

    def test_uncertainty_bounds(self):
        unc = calculate_uncertainty_scores(np.array([[1.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3]]))
        self.assertAlmostEqual(unc["PREDICTIVE_ENTROPY"][0], 0.0, places=5)
        self.assertAlmostEqual(unc["PREDICTIVE_ENTROPY"][1], 1.0, places=5)

    def test_causal_postprocessing_filters(self):
        seq = ["Normal", "Normal", "Drowsy", "Normal", "Drowsy", "Drowsy", "Drowsy"]
        self.assertEqual(persistence_filter(seq, 2), ["Normal", "Normal", "Normal", "Normal", "Normal", "Drowsy", "Drowsy"])
        self.assertEqual(majority_filter(seq, 3)[2], "Normal")
        hyst = hysteresis_filter(np.array([0.8, 0.4, 0.5, 0.7]), np.array([0.1, 0.42, 0.33, 0.20]), np.array([0.1, 0.18, 0.17, 0.10]), threshold=0.35, delta=0.05)
        self.assertEqual(hyst, ["Normal", "Drowsy", "Drowsy", "Normal"])

    def test_end_to_end_demo_replay(self):
        demo_df = generate_synthetic_demo_data()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle = train_or_load_fold_bundle(demo_df, test_driver="D1", cache_dir=tmp_path, retrain=True, n_jobs=1, n_estimators=15)
            seg = demo_df[(demo_df[DRIVER_COL] == "D1") & (demo_df[SEGMENT_COL] == 1)]
            replay_df, ms_per_sample = run_segment_inference(seg, bundle)
            self.assertGreater(ms_per_sample, 0.0)
            fig, _, _ = build_replay_figure(replay_df, bundle, ms_per_sample, "HYSTERESIS(0.05)")
            out_png = tmp_path / "test_replay.png"
            fig.savefig(out_png)
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 1000)

    def test_figure_generator_renders_all_nine_figures(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("gen_figs", PROJECT_DIR / "scripts" / "11_generate_figures.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            rep = t / "reports"
            figs = t / "figures"
            data_csv = t / "data.csv"

            # Mock dataset for fig01
            pd.DataFrame({
                DRIVER_COL: np.repeat(DRIVERS, 10),
                "label": np.tile(["Normal"] * 6 + ["Drowsy"] * 2 + ["Aggressive"] * 2, 6),
            }).to_csv(data_csv, index=False)

            # Mock 04 reports for fig02
            (rep / "04_threshold_calibration").mkdir(parents=True)
            fsets = ["A_Speed_BASE", "A_Speed_TEMPORAL", "B_Speed_Raw_Filtered_Accel_BASE", "B_Speed_Raw_Filtered_Accel_TEMPORAL", "C_All_Signals_BASE", "C_All_Signals_TEMPORAL"]
            pd.DataFrame([
                {"feature_set": fs, "decision": dec, "macro_f1": 0.45 + 0.05 * (dec == "nested_threshold"), "drowsy_recall": 0.06 + 0.25 * (dec == "nested_threshold")}
                for fs in fsets for dec in ["argmax", "nested_threshold"]
            ]).to_csv(rep / "04_threshold_calibration" / "05_nested_threshold_pooled_summary.csv", index=False)
            pd.DataFrame([
                {"feature_set": "B_Speed_Raw_Filtered_Accel_TEMPORAL", "test_driver": d, "threshold": th, "mean_inner_macro_f1": 0.5 - abs(th - 0.3), "selection_score": 0.5 - abs(th - 0.3)}
                for d in DRIVERS for th in [0.1, 0.3, 0.5, 0.7]
            ]).to_csv(rep / "04_threshold_calibration" / "03_nested_threshold_curves.csv", index=False)

            # Mock 05 robustness reports for fig03, fig04, fig05
            (rep / "05_robustness").mkdir(parents=True)
            pd.DataFrame([
                {"configuration": "B_TEMPORAL", "macro_f1": 0.52, "balanced_accuracy": 0.53, "drowsy_recall": 0.32},
                {"configuration": "B_TEMPORAL_NO_SPEED", "macro_f1": 0.48, "balanced_accuracy": 0.49, "drowsy_recall": 0.28},
            ]).to_csv(rep / "05_robustness" / "speed_ablation_pooled_summary.csv", index=False)
            pd.DataFrame([
                {"configuration": c, "macro_f1": 0.50, "balanced_accuracy": 0.50, "drowsy_recall": 0.25}
                for c in ["B_TEMPORAL", "B_TEMPORAL_NO_AXIS_X", "B_TEMPORAL_NO_AXIS_Y", "B_TEMPORAL_NO_AXIS_Z"]
            ]).to_csv(rep / "05_robustness" / "acceleration_axis_ablation_pooled_summary.csv", index=False)
            pd.DataFrame([
                {"scenario": s, "macro_f1": 0.51, "balanced_accuracy": 0.52, "drowsy_recall": 0.25}
                for s in ["FULL_91", "TOP_40", "TOP_20", "TOP_10"]
            ]).to_csv(rep / "05_robustness" / "fewer_inputs_pooled_summary.csv", index=False)
            pd.DataFrame([
                {"condition": c, "macro_f1": 0.51}
                for c in ["CLEAN", "RAW_ONLY_5", "RAW_ONLY_10", "RAW_ONLY_20", "KF_ONLY_5", "KF_ONLY_10", "KF_ONLY_20", "RAW_KF_5", "RAW_KF_10", "RAW_KF_20"]
            ]).to_csv(rep / "05_robustness" / "acceleration_noise_pooled_summary.csv", index=False)
            pd.DataFrame([
                {"scenario": s, "macro_f1": 0.49, "balanced_accuracy": 0.51, "drowsy_recall": 0.27}
                for s in ["CLEAN", "SCALE_080", "SCALE_120", "SCALE_150"]
            ]).to_csv(rep / "05_robustness" / "signal_range_shift_pooled_summary.csv", index=False)
            pd.DataFrame([
                {"scenario": s, "macro_f1": 0.51, "drowsy_recall": 0.28}
                for s in ["DATA_100", "DATA_075", "DATA_050", "DATA_025"]
            ]).to_csv(rep / "05_robustness" / "training_data_reduction_pooled_summary.csv", index=False)
            pd.DataFrame([
                {"scenario": s, "macro_f1": 0.50, "drowsy_recall": 0.26}
                for s in ["CLEAN", "NOISE_05", "NOISE_10", "NOISE_20"]
            ]).to_csv(rep / "05_robustness" / "label_noise_pooled_summary.csv", index=False)
            pd.DataFrame([
                {"scenario": s, "accuracy": 0.5, "balanced_accuracy": 0.45, "macro_f1": 0.40, "drowsy_precision": 0.20, "drowsy_recall": 0.25}
                for s in ["CLEAN", "COMBINED_MILD", "COMBINED_MODERATE", "COMBINED_SEVERE"]
            ]).to_csv(rep / "05_robustness" / "combined_disturbances_pooled_summary.csv", index=False)
            pd.DataFrame([
                {"scenario": s, "n_samples": 100, "macro_f1": 0.48, "balanced_accuracy": 0.49, "drowsy_recall": 0.30}
                for s in ["VERY_AMBIGUOUS", "AMBIGUOUS", "MODERATE", "CLEARER"]
            ]).to_csv(rep / "05_robustness" / "ambiguous_labels_pooled_summary.csv", index=False)

            # Mock 06 soft labels
            (rep / "06_soft_label_learning").mkdir(parents=True)
            pd.DataFrame([
                {"model": m, "accuracy": 0.70, "balanced_accuracy": 0.50, "macro_f1": 0.50, "drowsy_f1": 0.27, "soft_target_mse": 0.05}
                for m in ["HARD_RF", "SOFT_RF_UNWEIGHTED", "SOFT_RF_EXPECTED_WEIGHTED"]
            ]).to_csv(rep / "06_soft_label_learning" / "05_soft_label_pooled_summary.csv", index=False)

            # Mock 07 uncertainty
            (rep / "07_uncertainty_abstention").mkdir(parents=True)
            unc_rows = [{"method": "NO_ABSTENTION", "actual_coverage": 1.0, "macro_f1": 0.52, "drowsy_recall": 0.32}]
            for m in ["PREDICTIVE_ENTROPY", "MAX_PROBABILITY", "PROBABILITY_MARGIN"]:
                for cov in [0.9, 0.7, 0.5]:
                    unc_rows.append({"method": m, "actual_coverage": cov, "macro_f1": 0.54, "drowsy_recall": 0.30})
            pd.DataFrame(unc_rows).to_csv(rep / "07_uncertainty_abstention" / "05_uncertainty_pooled_summary.csv", index=False)

            # Mock 08 explainability
            (rep / "08_explainability").mkdir(parents=True)
            pd.DataFrame([
                {"rank": i + 1, "feature_or_group": g, "mean_macro_f1_drop": 0.05 - 0.005 * i, "std_macro_f1_drop": 0.01, "mean_drowsy_recall_drop": 0.04}
                for i, g in enumerate(["Speed (km/h)", "Acceleration in Z filtered by KF (Gs)", "Acceleration in Z (Gs)"])
            ]).to_csv(rep / "08_explainability" / "05_signal_group_importance_summary.csv", index=False)
            pd.DataFrame([
                {"rank": i + 1, "feature_or_group": f"Speed (km/h)__mean_{i}s", "mean_macro_f1_drop": 0.03 - 0.001 * i}
                for i in range(15)
            ]).to_csv(rep / "08_explainability" / "04_individual_feature_importance_summary.csv", index=False)

            # Mock 09 error analysis
            (rep / "09_error_analysis").mkdir(parents=True)
            pd.DataFrame([[100, 10, 10], [20, 30, 10], [15, 5, 50]], index=[f"Actual_{c}" for c in CLASSES], columns=[f"Predicted_{c}" for c in CLASSES]).to_csv(rep / "09_error_analysis" / "05_error_confusion_matrix.csv")
            pd.DataFrame([
                {"true_class": c, "class_error_rate": 0.3, "mean_max_probability_on_errors": 0.65} for c in CLASSES
            ]).to_csv(rep / "09_error_analysis" / "03_error_class_summary.csv", index=False)

            # Mock 10 temporal postprocessing
            (rep / "10_temporal_postprocessing").mkdir(parents=True)
            pd.DataFrame([
                {"variant": v, "accuracy": 0.68, "balanced_accuracy": 0.53, "macro_f1": 0.52, "drowsy_precision": 0.24, "drowsy_recall": 0.31, "drowsy_false_alarm_rate": 0.10, "prediction_switch_rate": 0.06 if v == "NESTED_BASELINE" else 0.03}
                for v in ["NESTED_BASELINE", "NESTED_SELECTED"]
            ]).to_csv(rep / "10_temporal_postprocessing" / "03_nested_postprocessing_pooled_summary.csv", index=False)
            pd.DataFrame([
                {"test_driver": d, "variant": v, "method": "HYSTERESIS" if v == "NESTED_SELECTED" else "BASELINE", "parameter": 0.05, "prediction_switch_rate": 0.06 if v == "NESTED_BASELINE" else 0.03}
                for d in DRIVERS for v in ["NESTED_BASELINE", "NESTED_SELECTED"]
            ]).to_csv(rep / "10_temporal_postprocessing" / "01_nested_postprocessing_fold_results.csv", index=False)

            saved = mod.generate_all_figures(data_path=data_csv, reports_dir=rep, out_dir=figs)
            self.assertEqual(len(saved), 9)
            for p in saved:
                self.assertTrue(p.exists() and p.stat().st_size > 10000)


if __name__ == "__main__":
    unittest.main()
