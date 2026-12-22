"""Matplotlib Trip-Replay Prototype for Non-Visual Driver Behavior Monitoring.

Usage:
  python prototype/replay_app.py --demo --save-png docs/replay_preview.png
  python prototype/replay_app.py --driver D1 --segment 5 --save-png results/figures/fig10_replay_prototype.png
  python prototype/replay_app.py --driver D1 --segment 5 --save-gif results/figures/fig10_replay_prototype.gif
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import joblib
import matplotlib
import numpy as np
import pandas as pd

if "--interactive" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

from src.config import (
    B_BASE_SIGNALS, DRIVER_COL, MODELS_DIR, RANDOM_STATE,
    SEGMENT_COL, TARGET_COL, TEMPORAL_FEATURES_PATH, TIMESTAMP_COL,
)
from src.data import load_temporal_dataset
from src.features import B_TEMPORAL_FEATURES, build_signal_groups, compute_temporal_features
from src.lodo import (
    get_aligned_probabilities, make_rf_classifier, predict_with_threshold,
    run_inner_lodo_oof, select_threshold_from_inner_oof,
)
from src.metrics import calculate_uncertainty_scores
from src.postprocessing import hysteresis_filter, persistence_filter
from src.reporting import print_completion_report

STATE_TO_INT = {"Normal": 0, "Drowsy": 1, "Aggressive": 2}
CLASS_COLORS = {"Normal": "#2E7D32", "Drowsy": "#D84315", "Aggressive": "#1565C0"}


def generate_synthetic_demo_data(seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for d_idx, driver in enumerate(["D1", "D2", "D3", "D4", "D5", "D6"]):
        n_rows = 240
        t = np.arange(n_rows, dtype=float)
        labels = np.array(["Normal"] * 80 + ["Drowsy"] * 80 + ["Aggressive"] * 80, dtype=object)

        speed = np.zeros(n_rows)
        ax = rng.normal(0.0, 0.015, n_rows)
        ay = rng.normal(0.0, 0.015, n_rows)
        az = rng.normal(0.0, 0.020, n_rows)

        speed[:80] = 95.0 + 2.5 * np.sin(t[:80] / 12.0) + rng.normal(0, 1.0, 80)
        speed[80:160] = 84.0 - 4.0 * np.sin(t[80:160] / 10.0) + rng.normal(0, 1.5, 80)
        ay[80:160] += 0.08 * np.sin(t[80:160] / 3.0) + rng.normal(0, 0.03, 80)
        az[80:160] -= 0.04 + rng.normal(0, 0.025, 80)

        speed[160:] = 118.0 + 7.0 * np.sin(t[160:] / 6.0) + rng.normal(0, 2.0, 80)
        az[160:] += 0.14 * np.sin(t[160:] / 2.5) + rng.normal(0, 0.05, 80)
        ay[160:] += rng.normal(0, 0.04, 80)
        speed += (d_idx - 2.5) * 1.5

        frames.append(pd.DataFrame({
            DRIVER_COL: driver, SEGMENT_COL: 1, TIMESTAMP_COL: t, TARGET_COL: labels,
            "Speed (km/h)": speed,
            "Acceleration in X (Gs)": ax + rng.normal(0, 0.01, n_rows),
            "Acceleration in Y (Gs)": ay + rng.normal(0, 0.01, n_rows),
            "Acceleration in Z (Gs)": az + rng.normal(0, 0.01, n_rows),
            "Acceleration in X filtered by KF (Gs)": ax,
            "Acceleration in Y filtered by KF (Gs)": ay,
            "Acceleration in Z filtered by KF (Gs)": az,
        }))

    full = pd.concat(frames, ignore_index=True)
    return pd.concat([full, compute_temporal_features(full, base_signals=B_BASE_SIGNALS)], axis=1)


def train_or_load_fold_bundle(df: pd.DataFrame, test_driver: str, target_coverage: float = 0.70, cache_dir: Path = MODELS_DIR, retrain: bool = False, n_jobs: int = -1, n_estimators: int = 300) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = cache_dir / f"lodo_b_temporal_heldout_{test_driver}.joblib"
    if bundle_path.exists() and not retrain:
        bundle = joblib.load(bundle_path)
        bundle["model_size_mb"] = bundle_path.stat().st_size / (1024 * 1024)
        bundle["bundle_path"] = bundle_path
        return bundle

    outer_train = df[df[DRIVER_COL] != test_driver]
    inner_res, inner_oof = run_inner_lodo_oof(outer_train, B_TEMPORAL_FEATURES, n_jobs=n_jobs)
    drowsy_th, inner_f1, _ = select_threshold_from_inner_oof(inner_res, objective="mean_driver")

    inner_entropy = calculate_uncertainty_scores(inner_oof[["p_normal", "p_drowsy", "p_aggressive"]].to_numpy(dtype=float))["PREDICTIVE_ENTROPY"]
    entropy_cutoff = float(np.quantile(inner_entropy, target_coverage))

    model = make_rf_classifier(n_estimators=n_estimators, n_jobs=n_jobs)
    model.fit(outer_train[B_TEMPORAL_FEATURES], outer_train[TARGET_COL])

    feat_to_imp = dict(zip(B_TEMPORAL_FEATURES, model.feature_importances_))
    group_importances = {sig: float(sum(feat_to_imp[f] for f in cols)) for sig, cols in build_signal_groups(B_BASE_SIGNALS).items()}

    bundle = {
        "test_driver": test_driver, "model": model, "drowsy_threshold": drowsy_th,
        "inner_macro_f1": inner_f1, "entropy_cutoff": entropy_cutoff,
        "target_coverage": target_coverage, "group_importances": group_importances,
        "features": list(B_TEMPORAL_FEATURES),
    }
    joblib.dump(bundle, bundle_path, compress=3)
    bundle["model_size_mb"] = bundle_path.stat().st_size / (1024 * 1024)
    bundle["bundle_path"] = bundle_path
    return bundle


def run_segment_inference(segment_df: pd.DataFrame, bundle: dict, postproc_method: str = "HYSTERESIS", postproc_param: float = 0.05):
    seg = segment_df.sort_values(TIMESTAMP_COL, kind="mergesort").reset_index(drop=True)
    t0 = time.perf_counter()
    probs = get_aligned_probabilities(bundle["model"], seg[bundle["features"]])
    ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / max(1, len(seg))

    th = bundle["drowsy_threshold"]
    raw_preds = predict_with_threshold(probs, th)
    if postproc_method == "HYSTERESIS":
        smooth_preds = np.asarray(hysteresis_filter(probs[:, 0], probs[:, 1], probs[:, 2], threshold=th, delta=postproc_param))
    elif postproc_method == "PERSISTENCE":
        smooth_preds = np.asarray(persistence_filter(raw_preds.tolist(), int(postproc_param)))
    else:
        smooth_preds = raw_preds.copy()

    entropy = calculate_uncertainty_scores(probs)["PREDICTIVE_ENTROPY"]
    uncertain = entropy > bundle["entropy_cutoff"]

    out = seg.copy()
    out["p_normal"], out["p_drowsy"], out["p_aggressive"] = probs[:, 0], probs[:, 1], probs[:, 2]
    out["pred_raw"], out["pred_smooth"] = raw_preds, smooth_preds
    out["entropy"], out["is_uncertain"] = entropy, uncertain
    out["drowsy_warning"] = (smooth_preds == "Drowsy") & (~uncertain)
    return out, ms_per_sample


def build_replay_figure(replay_df: pd.DataFrame, bundle: dict, ms_per_sample: float, postproc_label: str, title_prefix: str = ""):
    t = replay_df[TIMESTAMP_COL].to_numpy(dtype=float)
    t_rel = t - t[0]

    fig = plt.figure(figsize=(14, 9.5), dpi=130, facecolor="#FAFAFA")
    gs = gridspec.GridSpec(4, 2, width_ratios=[3.3, 1.15], height_ratios=[1.1, 1.1, 1.0, 0.9], hspace=0.42, wspace=0.25)

    ax_kin = fig.add_subplot(gs[0, 0])
    ax_prob = fig.add_subplot(gs[1, 0], sharex=ax_kin)
    ax_state = fig.add_subplot(gs[2, 0], sharex=ax_kin)
    ax_ent = fig.add_subplot(gs[3, 0], sharex=ax_kin)
    ax_imp = fig.add_subplot(gs[:2, 1])
    ax_info = fig.add_subplot(gs[2:, 1])
    ax_info.axis("off")

    ax_kin.set_title("1. Vehicle Kinematics (Non-Visual Telemetry)", fontsize=10, fontweight="bold", loc="left")
    l_spd = ax_kin.plot(t_rel, replay_df["Speed (km/h)"], color="#1E293B", lw=1.6, label="Speed (km/h)")
    ax_kin.set_ylabel("Speed (km/h)", fontsize=8.5, color="#1E293B")
    ax_kin.grid(True, alpha=0.25)

    ax_acc = ax_kin.twinx()
    l_ax = ax_acc.plot(t_rel, replay_df["Acceleration in X filtered by KF (Gs)"], color="#94A3B8", lw=0.9, alpha=0.8, label="KF Acc X")
    l_ay = ax_acc.plot(t_rel, replay_df["Acceleration in Y filtered by KF (Gs)"], color="#F59E0B", lw=1.0, alpha=0.85, label="KF Acc Y (lat)")
    l_az = ax_acc.plot(t_rel, replay_df["Acceleration in Z filtered by KF (Gs)"], color="#EF4444", lw=1.0, alpha=0.85, label="KF Acc Z (long)")
    ax_acc.set_ylabel("KF Accel (G)", fontsize=8.5, color="#475569")
    lines = l_spd + l_ax + l_ay + l_az
    ax_kin.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.2, ncol=4, framealpha=0.85)

    ax_prob.set_title("2. Model Class Probabilities & Calibrated Drowsy Threshold", fontsize=10, fontweight="bold", loc="left")
    ax_prob.plot(t_rel, replay_df["p_normal"], color=CLASS_COLORS["Normal"], lw=1.3, label="P(Normal)")
    ax_prob.plot(t_rel, replay_df["p_drowsy"], color=CLASS_COLORS["Drowsy"], lw=1.6, label="P(Drowsy)")
    ax_prob.plot(t_rel, replay_df["p_aggressive"], color=CLASS_COLORS["Aggressive"], lw=1.3, label="P(Aggressive)")
    ax_prob.axhline(bundle["drowsy_threshold"], color=CLASS_COLORS["Drowsy"], ls="--", lw=1.1, label=f"Drowsy th = {bundle['drowsy_threshold']:.2f}")
    ax_prob.set_ylim(-0.03, 1.05)
    ax_prob.set_ylabel("Probability", fontsize=8.5)
    ax_prob.grid(True, alpha=0.25)
    ax_prob.legend(loc="upper right", fontsize=7.5, ncol=4, framealpha=0.85)

    ax_state.set_title(f"3. Driver State Timeline (Raw vs. {postproc_label}) & Warnings", fontsize=10, fontweight="bold", loc="left")
    ax_state.step(t_rel, [STATE_TO_INT[s] for s in replay_df[TARGET_COL]], where="post", color="#64748B", lw=2.2, alpha=0.55, label="Reference Label")
    ax_state.step(t_rel, [STATE_TO_INT[s] for s in replay_df["pred_raw"]], where="post", color="#F59E0B", lw=1.0, ls=":", label="Raw Threshold")
    ax_state.step(t_rel, [STATE_TO_INT[s] for s in replay_df["pred_smooth"]], where="post", color="#0F172A", lw=1.5, label=postproc_label)

    warn_mask = replay_df["drowsy_warning"].to_numpy(dtype=bool)
    if np.any(warn_mask):
        ax_state.scatter(t_rel[warn_mask], np.ones(int(warn_mask.sum())) * 1.15, color="#DC2626", marker="v", s=22, zorder=5, label="Drowsy Warning")
    ax_state.set_yticks([0, 1, 2])
    ax_state.set_yticklabels(["Normal", "Drowsy", "Aggressive"], fontsize=8.5)
    ax_state.set_ylim(-0.3, 2.45)
    ax_state.grid(True, alpha=0.25)
    ax_state.legend(loc="upper right", fontsize=7.3, ncol=4, framealpha=0.85)

    ax_ent.set_title("4. Predictive Entropy & Uncertainty Abstention", fontsize=10, fontweight="bold", loc="left")
    ent, cutoff = replay_df["entropy"].to_numpy(dtype=float), bundle["entropy_cutoff"]
    ax_ent.plot(t_rel, ent, color="#6D28D9", lw=1.3, label="Normalized Entropy")
    ax_ent.axhline(cutoff, color="#7C3AED", ls="--", lw=1.1, label=f"Cutoff = {cutoff:.2f} ({bundle['target_coverage']:.0%} cov)")
    ax_ent.fill_between(t_rel, cutoff, ent, where=ent > cutoff, color="#DDD6FE", alpha=0.75, label="Uncertain (Abstain)")
    ax_ent.set_ylim(-0.03, 1.05)
    ax_ent.set_ylabel("Entropy", fontsize=8.5)
    ax_ent.set_xlabel("Elapsed Segment Time (seconds)", fontsize=9)
    ax_ent.grid(True, alpha=0.25)
    ax_ent.legend(loc="upper right", fontsize=7.5, ncol=3, framealpha=0.85)

    short_names = {
        "Speed (km/h)": "Speed",
        "Acceleration in X (Gs)": "Raw Acc X", "Acceleration in Y (Gs)": "Raw Acc Y", "Acceleration in Z (Gs)": "Raw Acc Z",
        "Acceleration in X filtered by KF (Gs)": "KF Acc X", "Acceleration in Y filtered by KF (Gs)": "KF Acc Y", "Acceleration in Z filtered by KF (Gs)": "KF Acc Z",
    }
    sorted_imp = sorted(bundle["group_importances"].items(), key=lambda kv: kv[1])
    ax_imp.barh([short_names.get(k, k) for k, _ in sorted_imp], [v for _, v in sorted_imp], color="#334155", alpha=0.88)
    ax_imp.set_title("Signal Group Importance\n(Outer-Fold RF)", fontsize=9.5, fontweight="bold")
    ax_imp.set_xlabel("Summed Impurity Share", fontsize=8)
    ax_imp.tick_params(axis="both", labelsize=8)
    ax_imp.grid(True, axis="x", alpha=0.25)

    raw_switches = int(np.sum(replay_df["pred_raw"].to_numpy()[1:] != replay_df["pred_raw"].to_numpy()[:-1]))
    smooth_switches = int(np.sum(replay_df["pred_smooth"].to_numpy()[1:] != replay_df["pred_smooth"].to_numpy()[:-1]))
    summary_text = "\n".join([
        "REPLAY TELEMETRY",
        "-" * 24,
        f"Held-out driver : {bundle['test_driver']}",
        f"Segment samples : {len(replay_df):,}",
        f"Duration        : {t_rel[-1]:.1f} s",
        f"Drowsy threshold: {bundle['drowsy_threshold']:.2f}",
        f"Entropy cutoff  : {bundle['entropy_cutoff']:.2f}",
        f"Uncertain share : {float(replay_df['is_uncertain'].mean()):.1%}",
        f"Drowsy warnings : {int(replay_df['drowsy_warning'].sum())}",
        f"Segment acc     : {float(np.mean(replay_df['pred_smooth'] == replay_df[TARGET_COL])):.1%}",
        f"State switches  : {raw_switches} -> {smooth_switches}",
        "-" * 24,
        f"CPU latency     : {ms_per_sample:.2f} ms/sample",
        f"Model size      : {bundle['model_size_mb']:.2f} MB",
    ])
    ax_info.text(0.02, 0.95, summary_text, va="top", ha="left", fontsize=8.3, family="monospace", bbox=dict(boxstyle="round,pad=0.6", facecolor="#FFFFFF", edgecolor="#CBD5E1"))
    fig.suptitle(f"{title_prefix}Non-Visual Driver Behavior Monitoring — Held-Out Driver {bundle['test_driver']} Replay", fontsize=12, fontweight="bold", y=0.98)
    playheads = [ax.axvline(t_rel[0], color="#0F172A", lw=1.2, alpha=0.0) for ax in (ax_kin, ax_prob, ax_state, ax_ent)]
    return fig, playheads, t_rel


def export_animation_gif(fig, playheads, t_rel: np.ndarray, gif_path: Path, max_frames: int = 80, fps: int = 10) -> None:
    for line in playheads:
        line.set_alpha(0.75)
    frame_indices = np.linspace(0, len(t_rel) - 1, min(max_frames, len(t_rel)), dtype=int)

    def update(frame_idx):
        x = t_rel[frame_idx]
        for line in playheads:
            line.set_xdata([x, x])
        return playheads

    anim = animation.FuncAnimation(fig, update, frames=frame_indices, interval=1000 // fps, blit=True)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(gif_path, writer="pillow", fps=fps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Non-Visual Driver Monitoring Matplotlib Replay Prototype.")
    parser.add_argument("--data", type=Path, default=TEMPORAL_FEATURES_PATH)
    parser.add_argument("--driver", type=str, default="D1")
    parser.add_argument("--segment", type=int, default=1)
    parser.add_argument("--postproc", choices=["HYSTERESIS", "PERSISTENCE", "NONE"], default="HYSTERESIS")
    parser.add_argument("--postproc-param", type=float, default=0.05)
    parser.add_argument("--coverage", type=float, default=0.70)
    parser.add_argument("--save-png", type=Path, default=None)
    parser.add_argument("--save-gif", type=Path, default=None)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    print("=" * 76)
    print("TRIP-REPLAY PROTOTYPE")
    print("=" * 76)

    if args.demo:
        df = generate_synthetic_demo_data()
        cache_dir, n_est, title_prefix = MODELS_DIR / "demo_cache", 60, "[DEMO] "
    else:
        df = load_temporal_dataset(args.data, required_features=B_TEMPORAL_FEATURES)
        cache_dir, n_est, title_prefix = MODELS_DIR, 300, ""

    bundle = train_or_load_fold_bundle(df, test_driver=args.driver, target_coverage=args.coverage, cache_dir=cache_dir, retrain=args.retrain or args.demo, n_jobs=args.n_jobs, n_estimators=n_est)
    driver_df = df[df[DRIVER_COL] == args.driver]
    avail_segments = sorted(driver_df[SEGMENT_COL].unique().tolist())
    seg_id = args.segment if args.segment in avail_segments else avail_segments[0]

    replay_df, ms_per_sample = run_segment_inference(driver_df[driver_df[SEGMENT_COL] == seg_id], bundle, postproc_method=args.postproc, postproc_param=args.postproc_param)
    pp_label = f"{args.postproc}({args.postproc_param:g})" if args.postproc != "NONE" else "Raw"
    fig, playheads, t_rel = build_replay_figure(replay_df, bundle, ms_per_sample=ms_per_sample, postproc_label=pp_label, title_prefix=title_prefix)

    saved = [bundle["bundle_path"]]
    if args.save_png is not None:
        args.save_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save_png, dpi=150, bbox_inches="tight")
        saved.append(args.save_png)
    if args.save_gif is not None:
        export_animation_gif(fig, playheads, t_rel, args.save_gif)
        saved.append(args.save_gif)
    if args.interactive:
        plt.show()
    else:
        plt.close(fig)

    print_completion_report(
        f"Trip-Replay Prototype (Driver {args.driver}, Segment {seg_id})",
        saved,
        notes=[f"CPU latency: {ms_per_sample:.2f} ms/sample | Compressed model size: {bundle['model_size_mb']:.2f} MB"],
    )


if __name__ == "__main__":
    main()
