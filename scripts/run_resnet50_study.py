"""Single-seed sequential orchestrator for the five approved ResNet-50 conditions (E1-E5 v2).

Default behavior plans or runs repeat 1 ONLY (5 runs x 90 epochs = 450 model-epochs).
Additional repeats (2 or 3, reserved seeds 43 and 44) require explicit researcher
authorization via ``--allow-additional-repeat`` and never repeat completed repeat 1.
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
for path in (str(SCRIPTS), str(SRC)):
    if path in sys.path:
        sys.path.remove(path)
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))

from check_resnet50_readiness import evaluate_readiness
from resnet50.config import ADAPTIVE_DEFAULT, DYNAMIC_PROFILES, load_config
from resnet50.trainer import checkpoint_format_for
from standard_vit.config import read_json
from standard_vit.repro import digest, exclusive_writer, json_digest, repeat_policy, write_json

ORDERED_PROFILES = ("RESNET-E1-v2", "RESNET-E2-v2", "RESNET-E3-v2", "RESNET-E4-v2", "RESNET-E5-v2")


def inspect_run_completion(run_dir: Path, profile: str, repeat: int, config: dict[str, Any]) -> dict[str, Any]:
    """Inspect a run directory without mutating state to decide skip vs resume vs train."""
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
            return {"action": "error", "status": "incompatible_checkpoint_format", "profile_dir": str(profile_dir),
                    "found": record.get("format"), "expected": expected_fmt}
        if record.get("config_sha256") not in (None, json_digest(config)):
            return {"action": "error", "status": "config_sha256_mismatch", "profile_dir": str(profile_dir)}
        import torch

        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if state.get("format") != expected_fmt:
            return {"action": "error", "status": "incompatible_checkpoint_format", "profile_dir": str(profile_dir),
                    "found": state.get("format"), "expected": expected_fmt}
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


def build_execution_plan(
    *,
    config_path: Path,
    run_dir: Path,
    repeat: int = 1,
    data_path: Path | None = None,
    bucket_bank_path: Path | None = None,
    noise_atlas_path: Path | None = None,
    approval_map_path: Path | None = None,
    device: str = "cuda:0",
    python_exe: str = sys.executable,
) -> dict[str, Any]:
    config = load_config(config_path)
    max_repeats = config.get("max_supported_repeats", config["repeats"])
    if not 1 <= repeat <= max_repeats:
        raise ValueError(f"repeat {repeat} outside supported range 1..{max_repeats}")
    approval_map = read_json(approval_map_path) if (approval_map_path and approval_map_path.is_file()) else {}
    epochs_per_run = int(config["training"]["epochs"])
    init_path = Path(run_dir) / f"repeat-{repeat}" / "initialization.json"
    init_sha = read_json(init_path).get("sha256") if init_path.is_file() else None

    jobs = []
    for profile in ORDERED_PROFILES:
        completion = inspect_run_completion(run_dir, profile, repeat, config)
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
        if profile == "RESNET-E5-v2" or noise_atlas_path is not None:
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
        "orchestrator": "resnet50_sequential_study_v1",
        "execution_mode": "sequential_single_gpu",
        "concurrent_gpu_jobs_allowed": False,
        "primary_conditions": len(ORDERED_PROFILES),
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


def _check_shared_init_fingerprint(run_dir: Path, repeat: int, expected: str | None) -> str | None:
    init_path = Path(run_dir) / f"repeat-{repeat}" / "initialization.json"
    if not init_path.is_file():
        return expected
    current = read_json(init_path).get("sha256")
    if expected is not None and current != expected:
        raise ValueError(f"Shared initialization fingerprint mismatch across conditions: {current} != {expected}")
    return current


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ADAPTIVE_DEFAULT)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--allow-additional-repeat", action="store_true",
                        help="Explicitly authorize executing repeat 2 or 3 (reserved seeds 43/44).")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--bucket-bank", type=Path)
    parser.add_argument("--noise-atlas", type=Path)
    parser.add_argument("--resource-report", type=Path)
    parser.add_argument("--approval-map", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plan", action="store_true", help="Read-only dry-run listing the resolved workload.")
    parser.add_argument("--execute", action="store_true", help="Execute sequentially after passing all readiness gates.")
    parser.add_argument("--output-log", type=Path)
    args = parser.parse_args(argv)

    if args.plan and args.execute:
        parser.error("Choose either --plan (read-only) or --execute")
    if not args.plan and not args.execute:
        args.plan = True

    if args.repeat > 1 and not args.allow_additional_repeat and args.execute:
        raise PermissionError(
            f"Repeat {args.repeat} requires explicit researcher authorization via --allow-additional-repeat"
        )

    plan = build_execution_plan(
        config_path=args.config,
        run_dir=args.run_dir,
        repeat=args.repeat,
        data_path=args.data,
        bucket_bank_path=args.bucket_bank,
        noise_atlas_path=args.noise_atlas,
        approval_map_path=args.approval_map,
        device=args.device,
    )
    readiness = evaluate_readiness(
        config_path=args.config,
        data_path=args.data,
        receipt_path=args.receipt,
        bucket_bank_path=args.bucket_bank,
        noise_atlas_path=args.noise_atlas,
        resource_report_path=args.resource_report,
        approval_map_path=args.approval_map,
        repeat=args.repeat,
    )
    output = {"plan": plan, "readiness": readiness}
    if args.plan:
        if args.output_log:
            write_json(args.output_log, output)
        print(json.dumps(output, indent=2, allow_nan=False))
        return

    # Fail closed before launching any optimization job.
    if not readiness["ready_to_train"]:
        print(json.dumps(output, indent=2, allow_nan=False))
        raise RuntimeError(f"ResNet-50 readiness gate blocked launch: {readiness['blockers']}")
    if any(job["completion"]["action"] == "error" for job in plan["jobs"]):
        raise RuntimeError("One or more run directories failed integrity inspection; refusing to overwrite or restart")

    approval_map = read_json(args.approval_map)
    log_entries: list[dict[str, Any]] = []
    expected_init = plan["shared_initialization_sha256"]
    lock_path = args.run_dir / f"repeat-{args.repeat}" / "orchestrator.lock"
    with exclusive_writer(lock_path):
        for job in plan["jobs"]:
            profile = job["profile"]
            action = job["completion"]["action"]
            if action == "skip":
                log_entries.append({"profile": profile, "action": "skipped_completed_verified",
                                    "epoch": job["completion"]["epoch"]})
                continue
            appr_entry = approval_map[profile]
            appr_file = Path(appr_entry["path"])
            if not appr_file.is_absolute():
                appr_file = (args.approval_map.parent / appr_file).resolve()
            cmd = [
                sys.executable, "-B", str(ROOT / "scripts" / "resnet50.py"), "train",
                "--profile", profile,
                "--repeat", str(args.repeat),
                "--config", str(args.config),
                "--data", str(args.data),
                "--bucket-bank", str(args.bucket_bank),
                "--run-dir", str(args.run_dir),
                "--device", args.device,
                "--receipt", str(args.receipt),
                "--approval", str(appr_file),
                "--approval-sha256", str(appr_entry["sha256"]),
                "--authorize-training",
            ]
            if profile == "RESNET-E5-v2":
                cmd.extend(["--noise-atlas", str(args.noise_atlas)])
            if action == "resume":
                cmd.append("--resume")
            started = time.perf_counter()
            proc = subprocess.run(cmd, check=False)
            elapsed = time.perf_counter() - started
            expected_init = _check_shared_init_fingerprint(args.run_dir, args.repeat, expected_init)
            entry = {
                "profile": profile,
                "action": action,
                "returncode": proc.returncode,
                "elapsed_seconds": round(elapsed, 3),
                "shared_initialization_sha256": expected_init,
            }
            log_entries.append(entry)
            if proc.returncode != 0:
                report = {**output, "execution_log": log_entries, "failed_profile": profile}
                if args.output_log:
                    write_json(args.output_log, report)
                raise RuntimeError(f"Training failed for {profile} (exit={proc.returncode})")
    report = {**output, "execution_log": log_entries, "completed_all": True}
    if args.output_log:
        write_json(args.output_log, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
