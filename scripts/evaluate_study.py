"""Common evaluation and 8-detector OSR orchestration across all 6 architectures (60 primary cells).

Covers:
- 6 finalized architectures x 5 conditions (E1-E5) = 30 trained checkpoints.
- 2 common label-independent evaluation views (original, foreground) per checkpoint
  = 10 primary model-by-view combinations per architecture, 60 across the full study.
- Reusable feature exports (6 slices per checkpoint), S01-S08 detectors reusing the same
  checkpoint and exported shards, architecture-specific MSP / SigLIP 2 VLM scores, semantic
  analysis, and controlled diagnostics (oracle noise strictly gated and excluded from primary).
- Inference-only SIGLIP2-PRETRAINED reference listed separately (never counted in the 60 runs).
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

from evaluate_resnet50_study import COMMON_TEST_VIEWS, PRIMARY_DIAGNOSTICS, REPORTED_METRICS
from experiments.study_registry import ARCHITECTURES, CONDITIONS, INFERENCE_ONLY_REFERENCES, plan_study
from osr.config import METHODS as OSR_METHODS
from run_study import experiment_root_dir, inspect_experiment_completion
from standard_vit.config import read_json
from standard_vit.repro import write_json

VLM_EXTRA_SCORES = ("max_image_text_cosine", "max_sigmoid", "mcm", "msp")


def _feature_command(
    entry: dict[str, Any], *, python_exe: str, data_arg: str, receipt_arg: str, run_root: Path,
    view: str, partition: str, weights_pkg: Path, pq_out: Path, bank_arg: str, cfg_arg: str, device: str,
) -> list[str]:
    arch = entry["architecture"]
    exp_id = entry["experiment_id"]
    repeat = int(entry["repeat"])
    trial = repeat - 1
    exp_dir = experiment_root_dir(entry, run_root)
    dyn = ["--bucket-bank", bank_arg] if entry["condition"] != "E1" else []
    if arch == "resnet50":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "resnet50.py"), "features",
            "--profile", exp_id, "--repeat", str(repeat), "--condition", view,
            "--partition", partition, "--config", cfg_arg, "--data", data_arg,
            "--bucket-bank", bank_arg, "--run-dir", str(run_root / "resnet50"),
            "--device", device, "--classifier-parameters", str(weights_pkg), "--output", str(pq_out),
        ]
    if arch in {"vit", "hiera"}:
        return [
            python_exe, "-B", str(ROOT / entry["runner_cli"]), "features",
            "--data", data_arg, "--receipt", receipt_arg, "--profile", exp_id,
            "--trial", str(trial), "--run-root", str(run_root), "--device", device,
            "--condition", view, "--partition", partition,
            "--classifier-parameters", str(weights_pkg), "--output", str(pq_out), *dyn,
        ]
    if arch == "dinov3":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "dinov3.py"), "features",
            "--profile", exp_id, "--data", data_arg, "--run-dir", str(exp_dir),
            "--config", cfg_arg, "--device", device, "--source-stage", "gram",
            "--test-condition", view, "--partition", partition,
            "--classifier-parameters", str(weights_pkg), "--output", str(pq_out), *dyn,
        ]
    if arch == "convnextv2":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "convnextv2.py"), "features",
            "--profile", exp_id, "--data", data_arg,
            "--run-dir", str(run_root / "convnextv2" / f"repeat-{repeat}"),
            "--config", cfg_arg, "--device", device, "--stage", "finetune",
            "--condition", view, "--partition", partition,
            "--classifier-parameters", str(weights_pkg), "--output", str(pq_out), *dyn,
        ]
    if arch == "siglip2":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "siglip2.py"), "features",
            "--config", cfg_arg, "--profile", exp_id, "--repeat", str(repeat),
            "--data", data_arg, "--run-dir", str(run_root / "siglip2"),
            "--device", device, "--condition", view, "--partition", partition,
            "--representation", "pooled", "--classifier-parameters", str(weights_pkg),
            "--output", str(pq_out), *dyn,
        ]
    raise ValueError(f"Unsupported architecture: {arch!r}")


def _evaluate_command(
    entry: dict[str, Any], *, python_exe: str, data_arg: str, receipt_arg: str, run_root: Path,
    view: str, stem: Path, bank_arg: str, cfg_arg: str, device: str,
) -> list[str]:
    arch = entry["architecture"]
    exp_id = entry["experiment_id"]
    repeat = int(entry["repeat"])
    trial = repeat - 1
    exp_dir = experiment_root_dir(entry, run_root)
    dyn = ["--bucket-bank", bank_arg] if entry["condition"] != "E1" else []
    if arch == "resnet50":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "resnet50.py"), "evaluate",
            "--profile", exp_id, "--repeat", str(repeat), "--condition", view,
            "--config", cfg_arg, "--data", data_arg, "--bucket-bank", bank_arg,
            "--run-dir", str(run_root / "resnet50"), "--device", device,
            "--output", f"{stem}.json", "--artifacts", f"{stem}.parquet",
        ]
    if arch in {"vit", "hiera"}:
        return [
            python_exe, "-B", str(ROOT / entry["runner_cli"]), "evaluate",
            "--data", data_arg, "--receipt", receipt_arg, "--profile", exp_id,
            "--trial", str(trial), "--run-root", str(run_root), "--device", device,
            "--test-condition", view, "--output", f"{stem}.json", "--semantic", *dyn,
        ]
    if arch == "dinov3":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "dinov3.py"), "evaluate",
            "--profile", exp_id, "--data", data_arg, "--run-dir", str(exp_dir),
            "--config", cfg_arg, "--device", device, "--source-stage", "gram",
            "--test-condition", view, "--output", f"{stem}.json", *dyn,
        ]
    if arch == "convnextv2":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "convnextv2.py"), "evaluate",
            "--profile", exp_id, "--data", data_arg,
            "--run-dir", str(run_root / "convnextv2" / f"repeat-{repeat}"),
            "--config", cfg_arg, "--device", device, "--condition", view,
            "--output", f"{stem}.json", "--artifacts", f"{stem}.parquet", *dyn,
        ]
    if arch == "siglip2":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "siglip2.py"), "evaluate",
            "--config", cfg_arg, "--profile", exp_id, "--repeat", str(repeat),
            "--data", data_arg, "--run-dir", str(run_root / "siglip2"),
            "--device", device, "--condition", view,
            "--output", f"{stem}.json", "--artifacts", f"{stem}.parquet", *dyn,
        ]
    raise ValueError(f"Unsupported architecture: {arch!r}")


def build_common_evaluation_plan(
    *,
    architecture: str | None = None,
    condition: str | None = None,
    experiment: str | None = None,
    repeat: int = 1,
    run_dir: Path | None = None,
    output_dir: Path | None = None,
    data_path: Path | None = None,
    receipt_path: Path | None = None,
    bucket_bank_path: Path | None = None,
    osr_config_path: Path = ROOT / "configs" / "osr.json",
    device: str = "cuda:0",
    python_exe: str = sys.executable,
) -> dict[str, Any]:
    """Build the 60-cell (or filtered) common evaluation plan across all 6 architectures."""
    study_plan = plan_study(architecture=architecture, experiment=experiment, condition=condition, repeat=repeat)
    reference_view = "<STUDY_SELECTION_CONDITION>"
    if data_path is not None and data_path.is_file():
        spec = read_json(data_path)
        if isinstance(spec, dict) and spec.get("selection_condition") in COMMON_TEST_VIEWS:
            reference_view = str(spec["selection_condition"])

    run_root = Path(run_dir) if run_dir else Path("<RUN_ROOT>")
    out_root = Path(output_dir) if output_dir else Path("<EVAL_OUTPUT_DIR>")
    data_arg = str(data_path) if data_path else "<STUDY_DATASET_JSON>"
    receipt_arg = str(receipt_path) if receipt_path else "<DATASET_RECEIPT_JSON>"
    bank_arg = str(bucket_bank_path) if bucket_bank_path else "<FROZEN_BUCKET_BANK_JSON>"

    checkpoints = []
    primary_cells = []
    feature_exports = []
    osr_pipeline = []
    diagnostics = []

    for entry in study_plan["runs"]:
        exp_id = entry["experiment_id"]
        arch = entry["architecture"]
        cfg_arg = str(ROOT / entry["recipe_path"])
        exp_out = out_root / f"repeat-{repeat}" / arch / exp_id
        weights_pkg = exp_out / "classifier.zip"
        exp_dir = experiment_root_dir(entry, run_root)
        status = (
            inspect_experiment_completion(entry, Path(run_dir), config_path=ROOT / entry["recipe_path"])
            if run_dir is not None and Path(run_dir).exists()
            else {"action": "pending_run", "completed_verified": False}
        )
        checkpoints.append({
            "experiment_id": exp_id,
            "architecture": arch,
            "condition": entry["condition"],
            "checkpoint_dir": str(exp_dir),
            "checkpoint_status": status,
            "reuses_existing_checkpoint": True,
            "retrains_backbone": False,
            "reference_condition": reference_view,
            "e5_training_noise_excluded_from_fit_and_calibration": True,
        })
        for view in COMMON_TEST_VIEWS:
            stem = exp_out / f"eval-{view}"
            primary_cells.append({
                "experiment_id": exp_id,
                "architecture": arch,
                "condition": entry["condition"],
                "test_view": view,
                "reference_condition": reference_view,
                "output_json": f"{stem}.json",
                "command": _evaluate_command(
                    entry, python_exe=python_exe, data_arg=data_arg, receipt_arg=receipt_arg,
                    run_root=run_root, view=view, stem=stem, bank_arg=bank_arg, cfg_arg=cfg_arg, device=device,
                ),
            })

        slices = (
            (reference_view, "known_train", "detector_fit"),
            (reference_view, "known_validation", "detector_calibration"),
            ("original", "known_test", "held_out_eval_original"),
            ("original", "unknown_test", "held_out_eval_original"),
            ("foreground", "known_test", "held_out_eval_foreground"),
            ("foreground", "unknown_test", "held_out_eval_foreground"),
        )
        for view, partition, role in slices:
            pq_out = exp_out / "features" / f"{view}-{partition}.parquet"
            feature_exports.append({
                "experiment_id": exp_id,
                "architecture": arch,
                "role": role,
                "view": view,
                "partition": partition,
                "output_parquet": str(pq_out),
                "reused_across_detectors": list(OSR_METHODS),
                "command": _feature_command(
                    entry, python_exe=python_exe, data_arg=data_arg, receipt_arg=receipt_arg,
                    run_root=run_root, view=view, partition=partition, weights_pkg=weights_pkg,
                    pq_out=pq_out, bank_arg=bank_arg, cfg_arg=cfg_arg, device=device,
                ),
            })

        osr_dir = exp_out / "osr"
        fit_pq = exp_out / "features" / f"{reference_view}-known_train.parquet"
        val_pq = exp_out / "features" / f"{reference_view}-known_validation.parquet"
        for method in OSR_METHODS:
            osr_pipeline.append({
                "experiment_id": exp_id,
                "architecture": arch,
                "method": method,
                "fit_partition": "known_train",
                "fit_view": reference_view,
                "calibration_partition": "known_validation",
                "calibration_view": reference_view,
                "unknown_test_used_for_fit_or_calibration": False,
                "reuses_exported_features": True,
                "detector_path": str(osr_dir / f"{method}.zip"),
                "calibration_path": str(osr_dir / f"{method}-calibration.json"),
                "fit_features": str(fit_pq),
                "calibration_features": str(val_pq),
            })

        diagnostics.append({
            "experiment_id": exp_id,
            "architecture": arch,
            "diagnostic_modes": list(PRIMARY_DIAGNOSTICS),
            "oracle_mode_id": "DIAGNOSTIC_ORACLE_KNOWN_NOISE",
            "oracle_requires_explicit_gate": True,
            "oracle_excluded_from_primary": True,
        })

    expected_primary = len(study_plan["runs"]) * len(COMMON_TEST_VIEWS)
    return {
        "schema": 1,
        "orchestrator": "osr_common_evaluation_v2",
        "repeat": repeat,
        "architecture_count": study_plan["architecture_count"],
        "checkpoint_count": len(checkpoints),
        "primary_combinations": len(primary_cells),
        "expected_primary_combinations": expected_primary,
        "full_study_primary_combinations": 60,
        "reuses_existing_checkpoints": True,
        "trains_separate_backbones_for_detectors": False,
        "detectors": list(OSR_METHODS),
        "architecture_extra_scores": {"siglip2": list(VLM_EXTRA_SCORES)},
        "reported_metrics": list(REPORTED_METRICS),
        "reference_condition_policy": {
            "reference_condition": reference_view,
            "label_independent": True,
            "e5_training_noise_excluded": True,
        },
        "inference_only_references": list(INFERENCE_ONLY_REFERENCES.keys()),
        "inference_only_counted_in_60": False,
        "checkpoints": checkpoints,
        "primary_evaluations": primary_cells,
        "feature_exports": feature_exports,
        "osr_detector_pipeline": osr_pipeline,
        "diagnostics": diagnostics,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=tuple(ARCHITECTURES))
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--experiment")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--bucket-bank", type=Path)
    parser.add_argument("--osr-config", type=Path, default=ROOT / "configs" / "osr.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--execute-primary", action="store_true")
    parser.add_argument("--output-log", type=Path)
    args = parser.parse_args(argv)

    if args.plan and args.execute_primary:
        parser.error("Choose either --plan or --execute-primary")
    if not args.plan and not args.execute_primary:
        args.plan = True

    plan = build_common_evaluation_plan(
        architecture=args.architecture,
        condition=args.condition,
        experiment=args.experiment,
        repeat=args.repeat,
        run_dir=args.run_dir,
        output_dir=args.output_dir,
        data_path=args.data,
        receipt_path=args.receipt,
        bucket_bank_path=args.bucket_bank,
        osr_config_path=args.osr_config,
        device=args.device,
    )
    if args.plan:
        if args.output_log:
            write_json(args.output_log, plan)
        print(json.dumps(plan, indent=2, allow_nan=False))
        return

    incomplete = [c["experiment_id"] for c in plan["checkpoints"] if not c["checkpoint_status"].get("completed_verified")]
    if incomplete:
        raise RuntimeError(f"Cannot execute primary evaluations; incomplete checkpoints: {incomplete}")
    executed = []
    for cell in plan["primary_evaluations"]:
        if Path(cell["output_json"]).exists():
            executed.append({"experiment_id": cell["experiment_id"], "test_view": cell["test_view"], "status": "skipped_existing"})
            continue
        proc = subprocess.run(cell["command"], check=False)
        executed.append({"experiment_id": cell["experiment_id"], "test_view": cell["test_view"], "returncode": proc.returncode})
        if proc.returncode != 0:
            raise RuntimeError(f"Evaluation failed for {cell['experiment_id']} on {cell['test_view']}")
    result = {"plan": plan, "executed": executed}
    if args.output_log:
        write_json(args.output_log, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, PermissionError, RuntimeError, FileNotFoundError) as exc:
        print(json.dumps({"error": str(exc)}, allow_nan=False), file=sys.stderr)
        raise SystemExit(2)
