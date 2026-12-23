"""Unified single-command experiment lifecycle orchestrator for all 6 architectures (30 runs).

Enforces:
- Exactly 6 finalized architectures, 1 training pipeline each, 5 conditions (E1-E5) = 30 runs.
- One parent run per experiment executing all required internal stages sequentially.
- Superseded IDs, inference-only references, and pending E2/E3/E5 adapters fail closed.
- Never overwrites or restarts verified completed stages; resumes interrupted stages only.
- Prevents concurrent writers and cross-condition checkpoint sharing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (str(SCRIPTS), str(SRC)):
    if p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))

from convnextv2.config import load_config as load_convnextv2_config
from dinov3.config import load_config as load_dinov3_config
from experiments.study_registry import (
    ARCHITECTURES,
    CONDITIONS,
    REGISTRY_PATH,
    export_registry,
    load_registry,
    plan_study,
    resolve_experiment,
    validate_registry,
)
from hiera_mae.config import load_profiles as load_hiera_mae_profiles
from resnet50.config import ADAPTIVE_DEFAULT, DYNAMIC_PROFILES, load_config as load_resnet50_config
from resnet50.trainer import checkpoint_format_for
from siglip2.config import load_config as load_siglip2_config
from standard_vit.config import read_json
from standard_vit.repro import digest, exclusive_writer, json_digest, repeat_policy, write_json
from vit_supcon.config import load_profiles as load_vit_supcon_profiles

ORDERED_RESNET_PROFILES = tuple(f"RESNET-E{n}" for n in range(1, 6))


def inspect_resnet50_completion(run_dir: Path, profile: str, repeat: int, config: dict[str, Any]) -> dict[str, Any]:
    """Inspect a ResNet-50 experiment directory without mutating state (skip/resume/train/error)."""
    profile_dir = Path(run_dir) / f"repeat-{repeat}" / profile
    latest_path = profile_dir / "latest.json"
    if not latest_path.is_file():
        return {"action": "train", "status": "not_started", "profile_dir": str(profile_dir), "epoch": 0}
    try:
        record = read_json(latest_path)
        expected_fmt = checkpoint_format_for(config)
        ckpt_path = profile_dir / record["path"]
        if not ckpt_path.is_file() or digest(ckpt_path) != record["sha256"]:
            return {"action": "error", "status": "corrupt_latest_checkpoint", "profile_dir": str(profile_dir)}
        if record.get("format") not in (None, expected_fmt):
            return {
                "action": "error",
                "status": "incompatible_checkpoint_format",
                "profile_dir": str(profile_dir),
                "found": record.get("format"),
                "expected": expected_fmt,
            }
        if record.get("config_sha256") not in (None, json_digest(config)):
            return {"action": "error", "status": "config_sha256_mismatch", "profile_dir": str(profile_dir)}
        import torch

        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if state.get("format") != expected_fmt:
            return {
                "action": "error",
                "status": "incompatible_checkpoint_format",
                "profile_dir": str(profile_dir),
                "found": state.get("format"),
                "expected": expected_fmt,
            }
        epoch = int(state["epoch"])
        target_epochs = int(config["training"]["epochs"])
        if epoch == target_epochs:
            best_latest = profile_dir / "best" / "latest.json"
            if not best_latest.is_file():
                return {"action": "error", "status": "missing_best_checkpoint", "profile_dir": str(profile_dir)}
            best_rec = read_json(best_latest)
            best_path = profile_dir / "best" / best_rec["path"]
            if not best_path.is_file() or digest(best_path) != best_rec["sha256"]:
                return {"action": "error", "status": "corrupt_best_checkpoint", "profile_dir": str(profile_dir)}
            return {
                "action": "skip",
                "status": "completed_verified",
                "profile_dir": str(profile_dir),
                "epoch": epoch,
                "latest_sha256": record["sha256"],
                "best_sha256": best_rec["sha256"],
            }
        if 0 < epoch < target_epochs:
            return {
                "action": "resume",
                "status": "in_progress_resumable",
                "profile_dir": str(profile_dir),
                "epoch": epoch,
                "latest_sha256": record["sha256"],
            }
        return {"action": "error", "status": "unexpected_epoch", "epoch": epoch, "profile_dir": str(profile_dir)}
    except Exception as exc:
        return {"action": "error", "status": f"inspection_failed: {exc}", "profile_dir": str(profile_dir)}


def build_resnet50_execution_plan(
    *,
    config_path: Path = ADAPTIVE_DEFAULT,
    run_dir: Path,
    repeat: int = 1,
    data_path: Path | None = None,
    bucket_bank_path: Path | None = None,
    noise_atlas_path: Path | None = None,
    approval_map_path: Path | None = None,
    device: str = "cuda:0",
    python_exe: str = sys.executable,
) -> dict[str, Any]:
    """Build the 5-run adaptive ResNet-50 plan (RESNET-E1..RESNET-E5)."""
    config = load_resnet50_config(config_path)
    max_repeats = config.get("max_supported_repeats", config["repeats"])
    if not 1 <= repeat <= max_repeats:
        raise ValueError(f"repeat {repeat} outside supported range 1..{max_repeats}")
    approval_map = read_json(approval_map_path) if (approval_map_path and approval_map_path.is_file()) else {}
    epochs_per_run = int(config["training"]["epochs"])
    init_path = Path(run_dir) / f"repeat-{repeat}" / "initialization.json"
    init_sha = read_json(init_path).get("sha256") if init_path.is_file() else None

    jobs = []
    for profile in ORDERED_RESNET_PROFILES:
        completion = inspect_resnet50_completion(run_dir, profile, repeat, config)
        appr_entry = approval_map.get(profile) if isinstance(approval_map, dict) else None
        cmd = [
            python_exe, "-B", str(ROOT / "scripts" / "resnet50.py"), "train",
            "--profile", profile,
            "--repeat", str(repeat),
            "--config", str(config_path),
            "--data", str(data_path) if data_path else "<STUDY_DATASET_JSON>",
            "--bucket-bank", str(bucket_bank_path) if bucket_bank_path else "<FROZEN_BUCKET_BANK_JSON>",
            "--run-dir", str(run_dir),
            "--device", device,
            "--authorize-training",
        ]
        if profile == "RESNET-E5" or noise_atlas_path is not None:
            cmd.extend(["--noise-atlas", str(noise_atlas_path) if noise_atlas_path else "<NOISE_ATLAS_MANIFEST_JSON>"])
        if isinstance(appr_entry, dict) and "path" in appr_entry and "sha256" in appr_entry:
            appr_file = Path(appr_entry["path"])
            if not appr_file.is_absolute() and approval_map_path is not None:
                appr_file = (approval_map_path.parent / appr_file).resolve()
            receipt_placeholder = str(data_path.parent / "dataset-receipt.json") if data_path else "<DATASET_RECEIPT_JSON>"
            cmd.extend(["--receipt", receipt_placeholder, "--approval", str(appr_file), "--approval-sha256", str(appr_entry["sha256"])])
        else:
            cmd.extend(["--receipt", "<DATASET_RECEIPT_JSON>", "--approval", f"<APPROVAL_{profile}_JSON>", "--approval-sha256", f"<SHA256_{profile}>"])
        if completion["action"] == "resume":
            cmd.append("--resume")
        jobs.append({
            "order": len(jobs) + 1,
            "profile": profile,
            "condition": DYNAMIC_PROFILES[profile],
            "repeat": repeat,
            "epochs": epochs_per_run,
            "stage_approval_id": f"train:{profile}",
            "completion": completion,
            "command": cmd,
        })

    return {
        "schema": 1,
        "orchestrator": "osr_unified_study_v2",
        "architecture": "resnet50",
        "execution_mode": "sequential_single_gpu",
        "concurrent_gpu_jobs_allowed": False,
        "primary_conditions": len(ORDERED_RESNET_PROFILES),
        "repeat": repeat,
        "initial_repeats_policy": config["repeats"],
        "planned_runs": len(jobs),
        "epochs_per_run": epochs_per_run,
        "total_model_epochs_for_repeat": len(jobs) * epochs_per_run,
        "seed_policy": repeat_policy(repeat, run_prefix="resnet50-dynamic-v2"),
        "shared_initialization_sha256": init_sha,
        "config_sha256": json_digest(config),
        "checkpoint_format": checkpoint_format_for(config),
        "jobs": jobs,
    }


def validate_all_pipelines() -> dict[str, Any]:
    """Validate canonical registry + all six finalized architecture configs."""
    registry = load_registry(REGISTRY_PATH)
    reg_check = validate_registry(registry)
    vit_profiles = load_vit_supcon_profiles()
    hiera_profiles = load_hiera_mae_profiles()
    dino_cfg = load_dinov3_config(ROOT / "configs" / "dinov3.json")
    cnx_cfg = load_convnextv2_config(ROOT / "configs" / "convnextv2.json")
    siglip_cfg = load_siglip2_config(ROOT / "configs" / "siglip2.json")
    resnet_cfg = load_resnet50_config(ADAPTIVE_DEFAULT)
    if registry != export_registry():
        raise ValueError("configs/experiment_registry.json is out of sync with src/experiments/study_registry.py")
    return {
        "valid": True,
        "registry": reg_check,
        "architectures_validated": {
            "vit": {"profiles": sorted(vit_profiles)},
            "hiera": {"profiles": sorted(hiera_profiles)},
            "dinov3": {"model_id": dino_cfg["model"]["model_id"]},
            "convnextv2": {
                "model": cnx_cfg["model"],
                "reconstruction_loss": cnx_cfg["fcmae"]["reconstruction_loss"],
                "background_weight": cnx_cfg["fcmae"]["background_weight"],
                "target_normalization": cnx_cfg["fcmae"]["target_normalization"],
            },
            "siglip2": {"model": siglip_cfg["model"], "checkpoint": siglip_cfg["checkpoint"], "repeats": siglip_cfg["repeats"]},
            "resnet50": {
                "model": resnet_cfg["model"],
                "batch_schedule_policy": resnet_cfg["batch_schedule"]["policy"],
                "repeats": resnet_cfg["repeats"],
                "checkpoint_format": checkpoint_format_for(resnet_cfg),
            },
        },
    }


def _execute_resnet50_experiment(args, entry: dict[str, Any]) -> dict[str, Any]:
    from check_resnet50_readiness import evaluate_readiness

    cfg_path = args.config or ADAPTIVE_DEFAULT
    readiness = evaluate_readiness(
        config_path=cfg_path,
        data_path=args.data,
        receipt_path=args.receipt,
        bucket_bank_path=args.bucket_bank,
        noise_atlas_path=args.noise_atlas,
        resource_report_path=args.resource_report,
        approval_map_path=args.approval_map,
        repeat=args.repeat,
    )
    if not readiness["ready_to_train"]:
        raise RuntimeError(f"ResNet-50 readiness gate blocked {entry['experiment_id']}: {readiness['blockers']}")
    cfg = load_resnet50_config(cfg_path)
    completion = inspect_resnet50_completion(args.run_dir, entry["experiment_id"], args.repeat, cfg)
    if completion["action"] == "error":
        raise RuntimeError(f"Run integrity check failed for {entry['experiment_id']}: {completion}")
    if completion["action"] == "skip":
        return {"experiment_id": entry["experiment_id"], "action": "skipped_completed_verified", "epoch": completion["epoch"]}
    approval_map = read_json(args.approval_map)
    appr_entry = approval_map[entry["experiment_id"]]
    appr_file = Path(appr_entry["path"])
    if not appr_file.is_absolute():
        appr_file = (args.approval_map.parent / appr_file).resolve()
    cmd = [
        sys.executable, "-B", str(ROOT / "scripts" / "resnet50.py"), "train",
        "--profile", entry["experiment_id"],
        "--repeat", str(args.repeat),
        "--config", str(cfg_path),
        "--data", str(args.data),
        "--bucket-bank", str(args.bucket_bank),
        "--run-dir", str(args.run_dir),
        "--device", args.device,
        "--receipt", str(args.receipt),
        "--approval", str(appr_file),
        "--approval-sha256", str(appr_entry["sha256"]),
        "--authorize-training",
    ]
    if entry["condition"] == "E5":
        cmd.extend(["--noise-atlas", str(args.noise_atlas)])
    if completion["action"] == "resume":
        cmd.append("--resume")
    started = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Training failed for {entry['experiment_id']} (exit={proc.returncode})")
    return {
        "experiment_id": entry["experiment_id"],
        "action": completion["action"],
        "returncode": proc.returncode,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def _execute_multistage_placeholder(args, entry: dict[str, Any]) -> dict[str, Any]:
    """Fail closed until architecture-specific E1-E5 production approvals and adapters are ready."""
    if entry["preprocessing_status"] == "pending_adapter_implementation":
        raise NotImplementedError(
            f"{entry['experiment_id']} preprocessing adapter is pending implementation: "
            f"{entry['preprocessing_dependency']}"
        )
    if not (args.data and args.receipt and args.approval_map and args.run_dir):
        raise RuntimeError(
            f"{entry['experiment_id']} requires verified --data, --receipt, --approval-map, and --run-dir "
            f"before running sequential stages {[s['stage_id'] for s in entry['stages']]}."
        )
    raise RuntimeError(
        f"{entry['experiment_id']} production execution awaits finalized dataset verification, "
        f"approved class partition/cohort, approved pilot hyperparameters ({entry['recipe_status']}), "
        f"and stage-specific researcher approvals for {[s['stage_id'] for s in entry['stages']]}."
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=tuple(ARCHITECTURES), help="Filter to one of the 6 architectures.")
    parser.add_argument("--condition", choices=CONDITIONS, help="Filter to one preprocessing condition (E1-E5).")
    parser.add_argument("--experiment", help="Select a single canonical experiment ID (superseded IDs fail closed).")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--allow-additional-repeat", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--bucket-bank", type=Path)
    parser.add_argument("--noise-atlas", type=Path)
    parser.add_argument("--resource-report", type=Path)
    parser.add_argument("--approval-map", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validate", action="store_true", help="Validate registry and all 6 finalized configs.")
    parser.add_argument("--plan", action="store_true", help="Read-only dry-run listing the resolved experiment matrix.")
    parser.add_argument("--execute", action="store_true", help="Execute planned experiments sequentially (fail-closed).")
    parser.add_argument("--output-log", type=Path)
    args = parser.parse_args(argv)

    if sum(bool(x) for x in (args.validate, args.plan, args.execute)) > 1:
        parser.error("Choose at most one of --validate, --plan, or --execute")
    if not (args.validate or args.plan or args.execute):
        args.plan = True

    if args.validate:
        out = validate_all_pipelines()
        if args.output_log:
            write_json(args.output_log, out)
        print(json.dumps(out, indent=2, allow_nan=False))
        return

    if args.repeat < 1:
        raise ValueError("--repeat must be >= 1")
    if args.repeat > 1 and args.execute and not args.allow_additional_repeat:
        raise PermissionError(
            f"Repeat {args.repeat} requires explicit researcher authorization via --allow-additional-repeat"
        )

    plan = plan_study(
        architecture=args.architecture,
        experiment=args.experiment,
        condition=args.condition,
        repeat=args.repeat,
    )
    if args.plan:
        if args.output_log:
            write_json(args.output_log, plan)
        print(json.dumps(plan, indent=2, allow_nan=False))
        return

    # Execute mode: fail closed before launching anything.
    if args.run_dir is None:
        raise ValueError("--execute requires --run-dir")
    lock_path = args.run_dir / f"repeat-{args.repeat}" / "study-orchestrator.lock"
    results = []
    with exclusive_writer(lock_path):
        for entry in plan["runs"]:
            if entry["preprocessing_status"] == "pending_adapter_implementation":
                raise NotImplementedError(
                    f"{entry['experiment_id']} cannot launch: {entry['preprocessing_dependency']}"
                )
            if entry["architecture"] == "resnet50":
                results.append(_execute_resnet50_experiment(args, entry))
            else:
                results.append(_execute_multistage_placeholder(args, entry))
    report = {"plan": plan, "execution_log": results, "completed_all": True}
    if args.output_log:
        write_json(args.output_log, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, PermissionError, NotImplementedError, FileNotFoundError) as exc:
        print(json.dumps({"error": str(exc)}, allow_nan=False), file=sys.stderr)
        raise SystemExit(2)
