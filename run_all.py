"""End-to-end pipeline runner for Non-Visual Driver Behavior Monitoring.

Usage examples:
  # Run the entire pipeline including report figures & replay prototype:
  python run_all.py

  # Preview planned commands without running:
  python run_all.py --dry-run

  # Run a specific group (core, robustness, analysis, visual):
  python run_all.py --group core
  python run_all.py --group robustness
  python run_all.py --group analysis
  python run_all.py --group visual

  # Resume from a specific step:
  python run_all.py --from-step 04

  # Run selected steps only:
  python run_all.py --steps 02 noise combined 10 figures prototype
"""

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

PROJECT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Step:
    step_id: str
    group: str
    script: str
    supports_n_jobs: bool = True
    extra_args: List[str] = field(default_factory=list)


PIPELINE_STEPS: List[Step] = [
    # Core pipeline
    Step("01", "core", "scripts/01_audit_data.py", supports_n_jobs=False),
    Step("02", "core", "scripts/02_prepare_dataset.py", supports_n_jobs=False),
    Step("03", "core", "scripts/03_run_lodo_baselines.py"),
    Step("04", "core", "scripts/04_run_threshold_calibration.py"),
    # Robustness stress tests
    Step("noise", "robustness", "scripts/05_robustness/05_01_acceleration_noise.py"),
    Step("speed_ablation", "robustness", "scripts/05_robustness/05_02_speed_ablation.py"),
    Step("axis_ablation", "robustness", "scripts/05_robustness/05_03_acceleration_axis_ablation.py"),
    Step("range_shift", "robustness", "scripts/05_robustness/05_04_signal_range_shift.py"),
    Step("data_reduction", "robustness", "scripts/05_robustness/05_05_training_data_reduction.py"),
    Step("label_noise", "robustness", "scripts/05_robustness/05_06_label_noise_robustness.py"),
    Step("imbalance", "robustness", "scripts/05_robustness/05_07_class_imbalance.py"),
    Step("fewer_inputs", "robustness", "scripts/05_robustness/05_08_fewer_inputs.py"),
    Step("ambiguity", "robustness", "scripts/05_robustness/05_09_ambiguous_labels.py"),
    Step("combined", "robustness", "scripts/05_robustness/05_10_combined_disturbances.py"),
    # Secondary analyses & post-processing
    Step("06", "analysis", "scripts/06_run_soft_label_learning.py"),
    Step("07", "analysis", "scripts/07_run_uncertainty_abstention.py"),
    Step("08", "analysis", "scripts/08_run_explainability.py"),
    Step("09", "analysis", "scripts/09_run_error_analysis.py"),
    Step("10", "analysis", "scripts/10_run_temporal_postprocessing.py"),
    # Report figures & replay prototype
    Step("figures", "visual", "scripts/11_generate_figures.py", supports_n_jobs=False),
    Step(
        "prototype",
        "visual",
        "prototype/replay_app.py",
        extra_args=["--driver", "D1", "--segment", "5", "--save-png", "results/figures/fig10_replay_prototype.png"],
    ),
]


def resolve_steps(args: argparse.Namespace) -> List[Step]:
    valid_ids = {s.step_id for s in PIPELINE_STEPS}
    if args.steps:
        requested = [s.lower() for s in args.steps]
        unknown = [s for s in requested if s not in valid_ids]
        if unknown:
            raise ValueError(f"Unknown step ID(s): {unknown}. Valid IDs: {sorted(valid_ids)}")
        selected = [s for s in PIPELINE_STEPS if s.step_id in requested]
    elif args.group != "all":
        selected = [s for s in PIPELINE_STEPS if s.group == args.group]
    else:
        selected = list(PIPELINE_STEPS)

    if args.from_step:
        start_id = args.from_step.lower()
        if start_id not in valid_ids:
            raise ValueError(f"Unknown --from-step '{start_id}'. Valid IDs: {sorted(valid_ids)}")
        ids = [s.step_id for s in selected]
        if start_id not in ids:
            raise ValueError(f"Step '{start_id}' is not part of the selected group.")
        selected = selected[ids.index(start_id) :]
    return selected


def format_duration(seconds: float) -> str:
    mins, secs = divmod(seconds, 60.0)
    hrs, mins = divmod(mins, 60.0)
    if hrs >= 1:
        return f"{int(hrs)}h {int(mins)}m {secs:.1f}s"
    if mins >= 1:
        return f"{int(mins)}m {secs:.1f}s"
    return f"{secs:.1f}s"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Non-Visual Driver Monitoring pipeline.")
    parser.add_argument("--group", choices=["all", "core", "robustness", "analysis", "visual"], default="all")
    parser.add_argument("--steps", nargs="+", default=None)
    parser.add_argument("--from-step", type=str, default=None)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    steps = resolve_steps(args)
    env = os.environ.copy()
    if args.n_estimators is not None:
        env["DM_N_ESTIMATORS"] = str(args.n_estimators)

    print("=" * 76)
    print(f"PIPELINE RUNNER — {len(steps)} step(s) scheduled")
    if args.n_estimators is not None:
        print(f"Override: DM_N_ESTIMATORS={args.n_estimators}")
    print("=" * 76)

    results = []
    total_start = time.perf_counter()

    for idx, step in enumerate(steps, start=1):
        script_path = PROJECT_DIR / step.script
        if not script_path.exists():
            raise FileNotFoundError(f"Script not found: {script_path}")
        cmd = [sys.executable, str(script_path), *step.extra_args]
        if step.supports_n_jobs:
            cmd.extend(["--n-jobs", str(args.n_jobs)])

        print(f"\n[{idx}/{len(steps)}] Step '{step.step_id}' -> {' '.join(cmd)}")
        if args.dry_run:
            results.append((step.step_id, "DRY_RUN", 0.0))
            continue

        t0 = time.perf_counter()
        completed = subprocess.run(cmd, cwd=PROJECT_DIR, env=env)
        elapsed = time.perf_counter() - t0

        if completed.returncode != 0:
            results.append((step.step_id, f"FAILED (code {completed.returncode})", elapsed))
            print(f"[FAIL] Step '{step.step_id}' failed after {format_duration(elapsed)}.")
            if not args.continue_on_error:
                break
        else:
            results.append((step.step_id, "OK", elapsed))

    total_elapsed = time.perf_counter() - total_start
    print("\n" + "=" * 76)
    print("PIPELINE RUNNER SUMMARY")
    print("=" * 76)
    for step_id, status, dur in results:
        print(f"  {step_id:16s} | {status:16s} | {format_duration(dur)}")
    print(f"\nTotal wall time: {format_duration(total_elapsed)}")
    print("=" * 76)

    if any(status.startswith("FAILED") for _, status, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
