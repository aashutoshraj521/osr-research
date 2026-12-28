"""Common evaluation and 8-detector OSR orchestration for trained ResNet-50 E1-E5 models.

Produces the 10 primary train-by-test-view evaluations (5 checkpoints x {original, foreground}),
reusable feature exports using the explicit shared label-independent ``reference_condition``
(never E5 class-conditioned training noise), OSR detector fitting/calibration/evaluation plans
for all 8 approved detectors (S01-S08), semantic compactness/separation analysis, and controlled
background/shortcut diagnostics. Never retrains checkpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (str(SCRIPTS), str(SRC)):
    if path in sys.path:
        sys.path.remove(path)
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))

from osr.config import METHODS as OSR_METHODS
from resnet50.config import ADAPTIVE_DEFAULT, DYNAMIC_PROFILES, load_config
from run_study import ORDERED_RESNET_PROFILES as ORDERED_PROFILES, inspect_resnet50_completion as inspect_run_completion
from standard_vit.config import read_json
from standard_vit.repro import write_json

COMMON_TEST_VIEWS = ("original", "foreground")
PRIMARY_DIAGNOSTICS = (
    "EVAL_BACKGROUND_ONLY",
    "EVAL_SWAPPED_NOISE",
    "EVAL_UNSEEN_NOISE",
    "EVAL_INDEPENDENT_NOISE",
    "EVAL_OCCLUDED",
    "EVAL_PADDING_SILHOUETTE",
)
REPORTED_METRICS = (
    "known_class_accuracy",
    "auroc",
    "auoscr",
    "tnr_at_95_tpr",
    "semantic_difficulty_rejection_metrics",
    "feature_compactness_and_separation",
    "background_only_diagnostics",
    "background_swapping_diagnostics",
    "unseen_noise_diagnostics",
    "silhouette_and_occlusion_diagnostics",
)


def build_evaluation_plan(
    *,
    config_path: Path,
    run_dir: Path,
    output_dir: Path,
    repeat: int = 1,
    data_path: Path | None = None,
    receipt_path: Path | None = None,
    bucket_bank_path: Path | None = None,
    noise_atlas_path: Path | None = None,
    osr_config_path: Path = ROOT / "configs" / "osr.json",
    device: str = "cuda:0",
    python_exe: str = sys.executable,
) -> dict[str, Any]:
    config = load_config(config_path)
    reference_view = "<STUDY_SELECTION_CONDITION>"
    if data_path is not None and data_path.is_file():
        study_spec = read_json(data_path)
        if isinstance(study_spec, dict) and study_spec.get("selection_condition") in COMMON_TEST_VIEWS:
            reference_view = str(study_spec["selection_condition"])

    data_arg = str(data_path) if data_path else "<STUDY_DATASET_JSON>"
    receipt_arg = str(receipt_path) if receipt_path else "<DATASET_RECEIPT_JSON>"
    bank_arg = str(bucket_bank_path) if bucket_bank_path else "<FROZEN_BUCKET_BANK_JSON>"

    checkpoints = []
    primary_cells = []
    feature_exports = []
    osr_pipeline = []
    semantic_analyses = []
    diagnostics_plan = []

    for profile in ORDERED_PROFILES:
        completion = inspect_run_completion(run_dir, profile, repeat, config)
        ckpt_dir = Path(run_dir) / f"repeat-{repeat}" / profile
        weights_pkg = Path(output_dir) / f"repeat-{repeat}" / profile / "classifier.zip"
        prof_out = Path(output_dir) / f"repeat-{repeat}" / profile
        checkpoints.append({
            "profile": profile,
            "condition": DYNAMIC_PROFILES[profile],
            "reuses_existing_checkpoint": True,
            "retrains_backbone": False,
            "checkpoint_status": completion,
            "reference_condition": reference_view,
            "e5_training_noise_excluded_from_fit_and_calibration": True,
        })

        # 10 primary train-by-test-view evaluations (5 profiles x {original, foreground}).
        for view in COMMON_TEST_VIEWS:
            stem = prof_out / f"eval-{view}"
            cmd = [
                python_exe, "-B", str(ROOT / "scripts" / "resnet50.py"), "evaluate",
                "--profile", profile, "--repeat", str(repeat), "--condition", view,
                "--config", str(config_path), "--data", data_arg, "--bucket-bank", bank_arg,
                "--run-dir", str(run_dir), "--device", device,
                "--output", f"{stem}.json", "--artifacts", f"{stem}.parquet",
            ]
            primary_cells.append({
                "profile": profile,
                "test_view": view,
                "reference_condition": reference_view,
                "output_json": f"{stem}.json",
                "artifacts_parquet": f"{stem}.parquet",
                "command": cmd,
            })

        # Reusable feature exports for all 8 OSR detectors (6 slices per checkpoint).
        # Fit & calibration use explicit shared label-independent reference_view (never E5 noise).
        slices = [
            (reference_view, "known_train", "detector_fit"),
            (reference_view, "known_validation", "detector_calibration"),
            ("original", "known_test", "held_out_eval_original"),
            ("original", "unknown_test", "held_out_eval_original"),
            ("foreground", "known_test", "held_out_eval_foreground"),
            ("foreground", "unknown_test", "held_out_eval_foreground"),
        ]
        for view, partition, role in slices:
            pq_out = prof_out / "features" / f"{view}-{partition}.parquet"
            cmd = [
                python_exe, "-B", str(ROOT / "scripts" / "resnet50.py"), "features",
                "--profile", profile, "--repeat", str(repeat), "--condition", view,
                "--partition", partition, "--config", str(config_path),
                "--data", data_arg, "--bucket-bank", bank_arg,
                "--run-dir", str(run_dir), "--device", device,
                "--classifier-parameters", str(weights_pkg),
                "--output", str(pq_out),
            ]
            feature_exports.append({
                "profile": profile,
                "role": role,
                "view": view,
                "partition": partition,
                "output_parquet": str(pq_out),
                "reused_across_detectors": list(OSR_METHODS),
                "command": cmd,
            })

        # All 8 approved OSR detectors share the exact same checkpoint & exported shards.
        osr_dir = prof_out / "osr"
        fit_pq = prof_out / "features" / f"{reference_view}-known_train.parquet"
        val_pq = prof_out / "features" / f"{reference_view}-known_validation.parquet"
        for method in OSR_METHODS:
            det_path = osr_dir / f"{method}.zip"
            cal_path = osr_dir / f"{method}-calibration.json"
            fit_cmd = [
                python_exe, "-B", str(ROOT / "scripts" / "osr.py"), "--config", str(osr_config_path),
                "fit", "--data", data_arg, "--receipt", receipt_arg,
                "--checkpoint", str(ckpt_dir / "best"),
                "--recognition-approval", str(ckpt_dir / "training-approval.json"),
                "--features", str(fit_pq), "--view", reference_view,
                "--method", method, "--output", str(det_path),
                "--approval", str(osr_dir / f"{method}-fit-approval.json"),
                "--approval-sha256", f"<SHA256_FIT_{profile}_{method}>",
            ]
            if method == "costarr":
                fit_cmd.extend(["--classifier-parameters", str(weights_pkg)])
            cal_cmd = [
                python_exe, "-B", str(ROOT / "scripts" / "osr.py"), "--config", str(osr_config_path),
                "calibrate", "--data", data_arg, "--receipt", receipt_arg,
                "--checkpoint", str(ckpt_dir / "best"),
                "--recognition-approval", str(ckpt_dir / "training-approval.json"),
                "--features", str(val_pq), "--view", reference_view,
                "--method", method, "--detector", str(det_path), "--output", str(cal_path),
                "--approval", str(osr_dir / f"{method}-cal-approval.json"),
                "--approval-sha256", f"<SHA256_CAL_{profile}_{method}>",
            ]
            eval_cmds = []
            for test_view in COMMON_TEST_VIEWS:
                kt = prof_out / "features" / f"{test_view}-known_test.parquet"
                ut = prof_out / "features" / f"{test_view}-unknown_test.parquet"
                eval_cmd = [
                    python_exe, "-B", str(ROOT / "scripts" / "osr.py"), "--config", str(osr_config_path),
                    "evaluate", "--data", data_arg, "--receipt", receipt_arg,
                    "--checkpoint", str(ckpt_dir / "best"),
                    "--recognition-approval", str(ckpt_dir / "training-approval.json"),
                    "--features", str(kt), str(ut), "--view", test_view,
                    "--method", method, "--detector", str(det_path), "--calibration", str(cal_path),
                    "--output", str(osr_dir / f"{method}-{test_view}.json"),
                    "--approval", str(osr_dir / f"{method}-{test_view}-approval.json"),
                    "--approval-sha256", f"<SHA256_EVAL_{profile}_{method}_{test_view}>",
                ]
                if method == "costarr":
                    eval_cmd.extend(["--verification", str(osr_dir / f"{method}-verified.json")])
                eval_cmds.append({"test_view": test_view, "command": eval_cmd})
            osr_pipeline.append({
                "profile": profile,
                "method": method,
                "fit_partition": "known_train",
                "fit_view": reference_view,
                "calibration_partition": "known_validation",
                "calibration_view": reference_view,
                "unknown_test_used_for_fit_or_calibration": False,
                "fit_command": fit_cmd,
                "calibrate_command": cal_cmd,
                "evaluate_commands": eval_cmds,
            })

        semantic_analyses.append({
            "profile": profile,
            "output_json": str(prof_out / "semantic-analysis.json"),
            "command": [
                python_exe, "-B", str(ROOT / "scripts" / "semantic_analysis.py"),
                "--reference", str(fit_pq),
                "--original", str(prof_out / "eval-original.parquet"),
                "--foreground", str(prof_out / "eval-foreground.parquet"),
                "--output", str(prof_out / "semantic-analysis.json"),
            ],
        })

        diag_cmd = [
            python_exe, "-B", str(ROOT / "scripts" / "resnet50.py"), "evaluate",
            "--profile", profile, "--repeat", str(repeat), "--condition", reference_view,
            "--config", str(config_path), "--data", data_arg, "--bucket-bank", bank_arg,
            "--run-dir", str(run_dir), "--device", device,
            "--dynamic-probes", str(prof_out / "dynamic-probes-spec.json"),
            "--output", str(prof_out / "diagnostics.json"),
            "--artifacts", str(prof_out / "diagnostics.parquet"),
        ]
        if noise_atlas_path is not None:
            diag_cmd.extend(["--noise-atlas", str(noise_atlas_path)])
        diagnostics_plan.append({
            "profile": profile,
            "diagnostic_modes": list(PRIMARY_DIAGNOSTICS),
            "oracle_excluded_from_primary": True,
            "command": diag_cmd,
        })

    return {
        "schema": 1,
        "orchestrator": "resnet50_common_evaluation_v1",
        "repeat": repeat,
        "primary_combinations": len(primary_cells),
        "expected_primary_combinations": 10,
        "reuses_existing_checkpoints": True,
        "trains_separate_backbones_for_detectors": False,
        "reference_condition_policy": {
            "reference_condition": reference_view,
            "applies_uniformly_to": list(ORDERED_PROFILES),
            "label_independent": True,
            "e5_training_noise_excluded": True,
            "note": (
                "All five dynamic ResNet-50 profiles fit statistical detectors on known_train "
                "and calibrate on known_validation using the shared label-independent "
                "selection_condition (foreground, approved RD-023 Option B). True test WNIDs never select "
                "primary evaluation backgrounds."
            ),
        },
        "detectors": list(OSR_METHODS),
        "reported_metrics": list(REPORTED_METRICS),
        "checkpoints": checkpoints,
        "primary_evaluations": primary_cells,
        "feature_exports": feature_exports,
        "osr_detector_pipeline": osr_pipeline,
        "semantic_analyses": semantic_analyses,
        "diagnostics": diagnostics_plan,
        "summary_command": [
            python_exe, "-B", str(ROOT / "scripts" / "osr.py"), "--config", str(osr_config_path),
            "summarize", "--bootstrap", "2000", "--results",
            *[str(Path(output_dir) / f"repeat-{repeat}" / p / "osr" / f"{m}-{v}.json")
              for p in ORDERED_PROFILES for m in OSR_METHODS for v in COMMON_TEST_VIEWS],
            "--output", str(Path(output_dir) / f"repeat-{repeat}" / "osr-summary.json"),
        ],
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ADAPTIVE_DEFAULT)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--bucket-bank", type=Path)
    parser.add_argument("--noise-atlas", type=Path)
    parser.add_argument("--osr-config", type=Path, default=ROOT / "configs" / "osr.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plan", action="store_true", help="Read-only plan without executing evaluations.")
    parser.add_argument("--execute-primary", action="store_true",
                        help="Run only the 10 primary checkpoint evaluations after verifying all 5 checkpoints complete.")
    parser.add_argument("--output-log", type=Path)
    args = parser.parse_args(argv)

    if args.plan and args.execute_primary:
        parser.error("Choose either --plan or --execute-primary")
    if not args.plan and not args.execute_primary:
        args.plan = True

    plan = build_evaluation_plan(
        config_path=args.config,
        run_dir=args.run_dir,
        output_dir=args.output_dir,
        repeat=args.repeat,
        data_path=args.data,
        receipt_path=args.receipt,
        bucket_bank_path=args.bucket_bank,
        noise_atlas_path=args.noise_atlas,
        osr_config_path=args.osr_config,
        device=args.device,
    )
    if args.plan:
        if args.output_log:
            write_json(args.output_log, plan)
        print(json.dumps(plan, indent=2, allow_nan=False))
        return

    incomplete = [c["profile"] for c in plan["checkpoints"] if c["checkpoint_status"]["action"] != "skip"]
    if incomplete:
        raise RuntimeError(f"Cannot execute primary evaluations; incomplete checkpoints: {incomplete}")
    executed = []
    for cell in plan["primary_evaluations"]:
        if Path(cell["output_json"]).exists() or Path(cell["artifacts_parquet"]).exists():
            executed.append({"profile": cell["profile"], "test_view": cell["test_view"], "status": "skipped_existing"})
            continue
        proc = subprocess.run(cell["command"], check=False)
        executed.append({"profile": cell["profile"], "test_view": cell["test_view"], "returncode": proc.returncode})
        if proc.returncode != 0:
            raise RuntimeError(f"Primary evaluation failed for {cell['profile']} on {cell['test_view']}")
    result = {"plan": plan, "executed": executed}
    if args.output_log:
        write_json(args.output_log, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
