"""Unified single-command experiment lifecycle orchestrator for all 6 architectures (30 runs).

Enforces:
- Exactly 6 finalized architectures, 1 training pipeline each, 5 conditions (E1-E5) = 30 runs.
- One parent run per experiment executing all required internal stages sequentially via the
  existing verified architecture-specific CLIs (zero trainer rewrites).
- Full selection preflight before launching any training subprocess.
- Superseded IDs, inference-only references, and missing prerequisites fail closed.
- Strict checkpoint/provenance verification before skipping or registering completion (never
  trusts subprocess exit code 0 alone).
- Prevents concurrent writers, cross-condition checkpoint sharing, and automatic repeats > 1.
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
from hiera_mae.config import load_profiles as load_hiera_mae_profiles, validate_recipe as validate_hiera_mae_recipe
from resnet50.config import ADAPTIVE_DEFAULT, DYNAMIC_PROFILES, load_config as load_resnet50_config
from resnet50.trainer import checkpoint_format_for
from siglip2.config import load_config as load_siglip2_config
from standard_vit.config import read_json
from standard_vit.repro import digest, exclusive_writer, json_digest, repeat_policy, write_json
from vit_supcon.config import load_profiles as load_vit_supcon_profiles, validate_recipe as validate_vit_supcon_recipe

ORDERED_RESNET_PROFILES = tuple(f"RESNET-E{n}" for n in range(1, 6))


def _resolve_approval_entry(approval_map: dict[str, Any], approval_map_path: Path | None, keys: list[str]) -> tuple[dict[str, Any] | None, str | None]:
    for key in keys:
        entry = approval_map.get(key)
        if isinstance(entry, dict) and entry.get("path") and entry.get("sha256"):
            appr_file = Path(entry["path"])
            if not appr_file.is_absolute() and approval_map_path is not None:
                appr_file = (approval_map_path.parent / appr_file).resolve()
            return {"path": str(appr_file), "sha256": str(entry["sha256"])}, key
    return None, None


def _approval_lookup_keys(entry: dict[str, Any], stage_id: str) -> list[str]:
    exp_id = entry["experiment_id"]
    arch = entry["architecture"]
    if arch == "resnet50":
        return [f"train:{exp_id}", exp_id]
    if arch == "dinov3" and stage_id == "linear_probe":
        return [f"{exp_id}:linear:gram", f"{exp_id}:linear_probe", f"linear:gram:{exp_id}", exp_id]
    if arch == "siglip2" and stage_id == "finetune":
        return [f"{exp_id}:train", f"{exp_id}:finetune", exp_id]
    return [f"{exp_id}:{stage_id}", exp_id]


def experiment_root_dir(entry: dict[str, Any], run_dir: Path) -> Path:
    """Resolve the actual trainer checkpoint directory for a canonical experiment entry."""
    return Path(entry["checkpoint_dir_template"].format(run_root=str(Path(run_dir))))


def inspect_resnet50_completion(run_dir: Path, profile: str, repeat: int, config: dict[str, Any]) -> dict[str, Any]:
    """Inspect a ResNet-50 experiment directory without mutating state (skip/resume/train/error)."""
    profile_dir = Path(run_dir) / f"repeat-{repeat}" / profile
    if not (profile_dir / "latest.json").is_file():
        alt = Path(run_dir) / "resnet50" / f"repeat-{repeat}" / profile
        if (alt / "latest.json").is_file():
            profile_dir = alt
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
                "final_checkpoint": str(best_path),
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


def _inspect_registry_stage(stage_dir: Path, expected_stage: str, *, require_best: bool = False) -> dict[str, Any]:
    reg_path = stage_dir / "registry.json"
    prog_path = stage_dir / "progress.json"
    if not prog_path.is_file():
        return {"action": "train", "status": "not_started", "stage_dir": str(stage_dir), "epoch": 0}
    try:
        prog = read_json(prog_path)
        epoch = int(prog["epoch"])
        latest_path = stage_dir / f"epoch-{epoch:06}.pt"
        if not latest_path.is_file() or digest(latest_path) != prog["latest_sha256"]:
            return {"action": "error", "status": "corrupt_stage_checkpoint", "stage_dir": str(stage_dir)}
        if reg_path.is_file():
            reg = read_json(reg_path)
            if reg.get("stage") != expected_stage:
                return {"action": "error", "status": "stage_mismatch", "stage_dir": str(stage_dir)}
            if reg.get("status") in {"completed", "experimentally_verified"}:
                if reg.get("progress_sha256") != digest(prog_path):
                    return {"action": "error", "status": "progress_hash_mismatch", "stage_dir": str(stage_dir)}
                out: dict[str, Any] = {
                    "action": "skip",
                    "status": "completed_verified",
                    "stage_dir": str(stage_dir),
                    "epoch": epoch,
                    "latest_sha256": prog["latest_sha256"],
                }
                if require_best:
                    best_epoch = int(prog["best_epoch"])
                    best_path = stage_dir / f"epoch-{best_epoch:06}.pt"
                    if not best_path.is_file() or digest(best_path) != prog["best_sha256"]:
                        return {"action": "error", "status": "corrupt_best_checkpoint", "stage_dir": str(stage_dir)}
                    out["best_epoch"] = best_epoch
                    out["best_sha256"] = prog["best_sha256"]
                    out["final_checkpoint"] = str(best_path)
                return out
        return {
            "action": "resume",
            "status": "in_progress_resumable",
            "stage_dir": str(stage_dir),
            "epoch": epoch,
            "latest_sha256": prog["latest_sha256"],
        }
    except Exception as exc:
        return {"action": "error", "status": f"inspection_failed: {exc}", "stage_dir": str(stage_dir)}


def _inspect_dinov3_stage(stage_dir: Path, stage_id: str, config: dict[str, Any] | None) -> dict[str, Any]:
    ckpt_path = stage_dir / "latest.pt"
    if not ckpt_path.is_file():
        return {"action": "train", "status": "not_started", "stage_dir": str(stage_dir)}
    try:
        import torch

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if state.get("format") != "osr-dinov3-v1":
            return {"action": "error", "status": "incompatible_checkpoint_format", "stage_dir": str(stage_dir)}
        progress = state["progress"]
        if config is None:
            return {"action": "resume", "status": "in_progress_config_unverified", "stage_dir": str(stage_dir), "progress": progress}
        if stage_id in {"ssl", "gram"}:
            target = int(config["gram"]["steps"] if stage_id == "gram" else config["optimizer"]["steps"])
            done = int(progress["step"]) == target
        else:
            target = int(config["linear"]["epochs"])
            done = int(progress["epoch"]) == target
        sha = digest(ckpt_path)
        if done:
            return {
                "action": "skip",
                "status": "completed_verified",
                "stage_dir": str(stage_dir),
                "progress": progress,
                "latest_sha256": sha,
                "final_checkpoint": str(ckpt_path),
            }
        return {
            "action": "resume",
            "status": "in_progress_resumable",
            "stage_dir": str(stage_dir),
            "progress": progress,
            "latest_sha256": sha,
        }
    except Exception as exc:
        return {"action": "error", "status": f"inspection_failed: {exc}", "stage_dir": str(stage_dir)}


def _inspect_convnextv2_stage(stage_dir: Path, stage_id: str, config: dict[str, Any] | None) -> dict[str, Any]:
    latest_path = stage_dir / "latest.json"
    if not latest_path.is_file():
        return {"action": "train", "status": "not_started", "stage_dir": str(stage_dir)}
    try:
        rec = read_json(latest_path)
        slot = rec["slot"]
        ckpt_path = stage_dir / f"state-{slot}.pt"
        if not ckpt_path.is_file() or digest(ckpt_path) != rec["sha256"]:
            return {"action": "error", "status": "corrupt_checkpoint", "stage_dir": str(stage_dir)}
        import torch

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if state.get("format") != "osr-convnextv2-v2":
            return {"action": "error", "status": "incompatible_checkpoint_format", "stage_dir": str(stage_dir)}
        key = "pretrain" if stage_id == "fcmae_pretrain" else "finetune"
        target_steps = None if config is None else config[key]["steps"]
        done_steps = int(state["progress"]["optimizer_steps"])
        if target_steps is not None and done_steps == int(target_steps):
            return {
                "action": "skip",
                "status": "completed_verified",
                "stage_dir": str(stage_dir),
                "optimizer_steps": done_steps,
                "latest_sha256": rec["sha256"],
                "final_checkpoint": str(ckpt_path),
            }
        return {
            "action": "resume",
            "status": "in_progress_resumable",
            "stage_dir": str(stage_dir),
            "optimizer_steps": done_steps,
            "latest_sha256": rec["sha256"],
        }
    except Exception as exc:
        return {"action": "error", "status": f"inspection_failed: {exc}", "stage_dir": str(stage_dir)}


def _inspect_siglip2_stage(exp_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    latest_path = exp_dir / "latest.json"
    if not latest_path.is_file():
        return {"action": "train", "status": "not_started", "stage_dir": str(exp_dir)}
    try:
        rec = read_json(latest_path)
        ckpt_path = exp_dir / f"state-{rec['slot']}.pt"
        if not ckpt_path.is_file() or digest(ckpt_path) != rec["sha256"]:
            return {"action": "error", "status": "corrupt_checkpoint", "stage_dir": str(exp_dir)}
        import torch

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if state.get("format") != "osr-siglip2-v1":
            return {"action": "error", "status": "incompatible_checkpoint_format", "stage_dir": str(exp_dir)}
        epoch = int(state["epoch"])
        target = int(config["training"]["epochs"])
        if epoch == target:
            best_ptr = exp_dir / "best" / "latest.json"
            if not best_ptr.is_file():
                return {"action": "error", "status": "missing_best_checkpoint", "stage_dir": str(exp_dir)}
            best_rec = read_json(best_ptr)
            best_path = exp_dir / "best" / f"state-{best_rec['slot']}.pt"
            if not best_path.is_file() or digest(best_path) != best_rec["sha256"]:
                return {"action": "error", "status": "corrupt_best_checkpoint", "stage_dir": str(exp_dir)}
            return {
                "action": "skip",
                "status": "completed_verified",
                "stage_dir": str(exp_dir),
                "epoch": epoch,
                "latest_sha256": rec["sha256"],
                "best_sha256": best_rec["sha256"],
                "final_checkpoint": str(best_path),
            }
        return {
            "action": "resume",
            "status": "in_progress_resumable",
            "stage_dir": str(exp_dir),
            "epoch": epoch,
            "latest_sha256": rec["sha256"],
        }
    except Exception as exc:
        return {"action": "error", "status": f"inspection_failed: {exc}", "stage_dir": str(exp_dir)}


def inspect_experiment_completion(
    entry: dict[str, Any],
    run_dir: Path,
    *,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Inspect all stages of any canonical experiment without mutating state."""
    arch = entry["architecture"]
    exp_dir = experiment_root_dir(entry, run_dir)
    if arch == "resnet50":
        cfg = load_resnet50_config(config_path or (ROOT / entry["config_path"]))
        st = inspect_resnet50_completion(run_dir, entry["experiment_id"], entry["repeat"], cfg)
        return {"experiment_id": entry["experiment_id"], "architecture": arch, "exp_dir": str(exp_dir),
                "stages": {"train": st}, "action": st["action"], "completed_verified": st["action"] == "skip",
                "final_checkpoint": st.get("final_checkpoint"), "best_sha256": st.get("best_sha256")}
    if arch == "vit":
        s1 = _inspect_registry_stage(exp_dir / "stage1", "stage1_supcon", require_best=False)
        s2 = _inspect_registry_stage(exp_dir / "stage2", "stage2_linear_probe", require_best=True)
        stages = {"supcon_stage1": s1, "linear_probe": s2}
        overall = "error" if any(s["action"] == "error" for s in stages.values()) else (
            "skip" if all(s["action"] == "skip" for s in stages.values()) else (
                "resume" if any(s["action"] == "resume" for s in stages.values()) else "train"
            )
        )
        return {"experiment_id": entry["experiment_id"], "architecture": arch, "exp_dir": str(exp_dir),
                "stages": stages, "action": overall, "completed_verified": overall == "skip",
                "final_checkpoint": s2.get("final_checkpoint"), "best_sha256": s2.get("best_sha256")}
    if arch == "hiera":
        s1 = _inspect_registry_stage(exp_dir / "stage1", "stage1_mae", require_best=False)
        s2 = _inspect_registry_stage(exp_dir / "stage2", "stage2_finetune", require_best=True)
        stages = {"mae_pretrain": s1, "finetune": s2}
        overall = "error" if any(s["action"] == "error" for s in stages.values()) else (
            "skip" if all(s["action"] == "skip" for s in stages.values()) else (
                "resume" if any(s["action"] == "resume" for s in stages.values()) else "train"
            )
        )
        return {"experiment_id": entry["experiment_id"], "architecture": arch, "exp_dir": str(exp_dir),
                "stages": stages, "action": overall, "completed_verified": overall == "skip",
                "final_checkpoint": s2.get("final_checkpoint"), "best_sha256": s2.get("best_sha256")}
    if arch == "dinov3":
        cfg = load_dinov3_config(config_path or (ROOT / entry["config_path"]))
        s1 = _inspect_dinov3_stage(exp_dir / "ssl", "ssl", cfg)
        s2 = _inspect_dinov3_stage(exp_dir / "gram", "gram", cfg)
        s3 = _inspect_dinov3_stage(exp_dir / "linear" / "gram", "linear_probe", cfg)
        stages = {"ssl": s1, "gram": s2, "linear_probe": s3}
        overall = "error" if any(s["action"] == "error" for s in stages.values()) else (
            "skip" if all(s["action"] == "skip" for s in stages.values()) else (
                "resume" if any(s["action"] == "resume" for s in stages.values()) else "train"
            )
        )
        return {"experiment_id": entry["experiment_id"], "architecture": arch, "exp_dir": str(exp_dir),
                "stages": stages, "action": overall, "completed_verified": overall == "skip",
                "final_checkpoint": s3.get("final_checkpoint"), "latest_sha256": s3.get("latest_sha256")}
    if arch == "convnextv2":
        cfg = load_convnextv2_config(config_path) if (config_path and config_path.is_file()) else None
        s1 = _inspect_convnextv2_stage(exp_dir / "pretrain", "fcmae_pretrain", cfg)
        s2 = _inspect_convnextv2_stage(exp_dir / "finetune", "finetune", cfg)
        stages = {"fcmae_pretrain": s1, "finetune": s2}
        overall = "error" if any(s["action"] == "error" for s in stages.values()) else (
            "skip" if all(s["action"] == "skip" for s in stages.values()) else (
                "resume" if any(s["action"] == "resume" for s in stages.values()) else "train"
            )
        )
        return {"experiment_id": entry["experiment_id"], "architecture": arch, "exp_dir": str(exp_dir),
                "stages": stages, "action": overall, "completed_verified": overall == "skip",
                "final_checkpoint": s2.get("final_checkpoint"), "latest_sha256": s2.get("latest_sha256")}
    if arch == "siglip2":
        cfg = load_siglip2_config(config_path or (ROOT / entry["config_path"]))
        st = _inspect_siglip2_stage(exp_dir, cfg)
        return {
            "experiment_id": entry["experiment_id"], "architecture": arch, "exp_dir": str(exp_dir),
            "stages": {"cache_text": {"action": "shared_artifact", "status": "reusable_frozen_text_cache"}, "finetune": st},
            "action": st["action"], "completed_verified": st["action"] == "skip",
            "final_checkpoint": st.get("final_checkpoint"), "best_sha256": st.get("best_sha256"),
        }
    raise ValueError(f"Unsupported architecture {arch!r}")


def build_experiment_stage_plan(
    entry: dict[str, Any],
    *,
    run_dir: Path | None = None,
    config_path: Path | None = None,
    data_path: Path | None = None,
    receipt_path: Path | None = None,
    bucket_bank_path: Path | None = None,
    noise_atlas_path: Path | None = None,
    resource_report_path: Path | None = None,
    annotation_policy_path: Path | None = None,
    approval_map_path: Path | None = None,
    cache_dir: Path | None = None,
    class_split_path: Path | None = None,
    class_mapping_path: Path | None = None,
    device: str = "cuda:0",
    python_exe: str = sys.executable,
) -> dict[str, Any]:
    """Build exact sequential stage commands and completion inspection for any of the 30 runs."""
    arch = entry["architecture"]
    exp_id = entry["experiment_id"]
    cond = entry["condition"]
    repeat = int(entry["repeat"])
    trial = repeat - 1
    root_run = Path(run_dir) if run_dir else Path("<RUN_ROOT>")
    exp_dir = experiment_root_dir(entry, root_run)
    data_arg = str(data_path) if data_path else "<STUDY_DATASET_JSON>"
    receipt_arg = str(receipt_path) if receipt_path else "<DATASET_RECEIPT_JSON>"
    bank_arg = str(bucket_bank_path) if bucket_bank_path else "<FROZEN_BUCKET_BANK_JSON>"
    atlas_arg = str(noise_atlas_path) if noise_atlas_path else "<NOISE_ATLAS_MANIFEST_JSON>"
    res_arg = str(resource_report_path) if resource_report_path else "<RESOURCE_REPORT_JSON>"
    ann_arg = str(annotation_policy_path) if annotation_policy_path else "<ANNOTATION_POLICY_MD>"
    cfg_arg = str(config_path) if config_path else str(ROOT / entry["recipe_path"])
    approval_map = read_json(approval_map_path) if (approval_map_path and approval_map_path.is_file()) else {}

    completion = (
        inspect_experiment_completion(entry, Path(run_dir), config_path=config_path)
        if run_dir is not None and isinstance(run_dir, Path) and run_dir.exists()
        else None
    )

    def appr_args(stage_id: str) -> tuple[list[str], str]:
        resolved, key = _resolve_approval_entry(approval_map, approval_map_path, _approval_lookup_keys(entry, stage_id))
        if resolved is not None:
            return ["--receipt", receipt_arg, "--approval", resolved["path"], "--approval-sha256", resolved["sha256"]], key or stage_id
        return ["--receipt", receipt_arg, "--approval", f"<APPROVAL_{exp_id}_{stage_id}_JSON>", "--approval-sha256", f"<SHA256_{exp_id}_{stage_id}>"], _approval_lookup_keys(entry, stage_id)[0]

    stage_cmds: list[dict[str, Any]] = []
    if arch in {"vit", "hiera"}:
        script = str(ROOT / entry["runner_cli"])
        pair_dir = root_run / ("vit_supcon" if arch == "vit" else "hiera_mae") / "scratch" / f"trial-{trial:03}"
        s1_init_sha = "<INITIAL_STAGE1_SHA256>"
        s2_init_sha = "<INITIAL_CLASSIFIER_SHA256>"
        common_dyn = []
        if cond != "E1":
            common_dyn.extend(["--bucket-bank", bank_arg])
        if cond == "E5":
            common_dyn.extend(["--noise-atlas", atlas_arg])
        init_cmd = [
            python_exe, "-B", script, "initialize",
            "--data", data_arg, "--receipt", receipt_arg,
            "--profile", exp_id, "--trial", str(trial), "--run-root", str(root_run), "--recipe", cfg_arg,
        ]
        stage_cmds.append({"stage_id": "initialize", "role": "shared_initialization_once_per_trial", "command": init_cmd})
        for stage_spec in entry["stages"]:
            sid = stage_spec["stage_id"]
            st_comp = completion["stages"][sid] if completion else {"action": "train"}
            sub = "stage1" if sid in {"supcon_stage1", "mae_pretrain"} else "stage2"
            act = ("resume-" if st_comp["action"] == "resume" else "train-") + sub
            ap_args, ap_key = appr_args(sid)
            cmd = [
                python_exe, "-B", script, act,
                "--data", data_arg, "--profile", exp_id, "--trial", str(trial),
                "--run-root", str(root_run), "--device", device, "--recipe", cfg_arg,
                "--resources", res_arg, "--annotation-policy", ann_arg,
                "--initial-stage1-sha256", s1_init_sha,
                *ap_args, *common_dyn, "--authorize-training",
            ]
            if arch == "vit":
                cmd.extend(["--initial-classifier-sha256", s2_init_sha])
            stage_cmds.append({
                "stage_id": sid, "approval_key": ap_key, "action": st_comp["action"],
                "checkpoint_dir": str(exp_dir / sub), "command": cmd,
                "pair_dir": str(pair_dir),
            })
    elif arch == "dinov3":
        script = str(ROOT / "scripts" / "dinov3.py")
        common_dyn = (["--bucket-bank", bank_arg] if cond != "E1" else []) + (["--noise-atlas", atlas_arg] if cond == "E5" else [])
        for stage_spec in entry["stages"]:
            sid = stage_spec["stage_id"]
            st_comp = completion["stages"][sid] if completion else {"action": "train"}
            act = "linear" if sid == "linear_probe" else sid
            ap_args, ap_key = appr_args(sid)
            cmd = [
                python_exe, "-B", script, act,
                "--profile", exp_id, "--data", data_arg, "--run-dir", str(exp_dir),
                "--config", cfg_arg, "--device", device,
                "--pair-root", str(root_run / "dinov3" / f"repeat-{repeat}"),
                *ap_args, *common_dyn, "--authorize-training",
            ]
            if sid == "linear_probe":
                cmd.extend(["--source-stage", "gram"])
            if st_comp["action"] == "resume":
                cmd.append("--resume")
            stage_cmds.append({
                "stage_id": sid, "approval_key": ap_key, "action": st_comp["action"],
                "checkpoint_dir": str(exp_dir / stage_spec["checkpoint_subdir"]), "command": cmd,
            })
    elif arch == "convnextv2":
        script = str(ROOT / "scripts" / "convnextv2.py")
        common_dyn = (["--bucket-bank", bank_arg] if cond != "E1" else []) + (["--noise-atlas", atlas_arg] if cond == "E5" else [])
        for stage_spec in entry["stages"]:
            sid = stage_spec["stage_id"]
            st_comp = completion["stages"][sid] if completion else {"action": "train"}
            act = "pretrain" if sid == "fcmae_pretrain" else "finetune"
            ap_args, ap_key = appr_args(sid)
            cmd = [
                python_exe, "-B", script, act,
                "--profile", exp_id, "--data", data_arg,
                "--run-dir", str(root_run / "convnextv2" / f"repeat-{repeat}"),
                "--config", cfg_arg, "--device", device,
                *ap_args, *common_dyn, "--authorize-training",
            ]
            if st_comp["action"] == "resume":
                cmd.append("--resume")
            stage_cmds.append({
                "stage_id": sid, "approval_key": ap_key, "action": st_comp["action"],
                "checkpoint_dir": str(exp_dir / stage_spec["checkpoint_subdir"]), "command": cmd,
            })
    elif arch == "siglip2":
        script = str(ROOT / "scripts" / "siglip2.py")
        cache_arg = str(cache_dir) if cache_dir else str(ROOT / ".cache" / "siglip2")
        split_arg = str(class_split_path) if class_split_path else "<CLASS_SPLIT_JSON>"
        map_arg = str(class_mapping_path) if class_mapping_path else "<CLASS_MAPPING_JSON>"
        common_dyn = (["--bucket-bank", bank_arg] if cond != "E1" else []) + (["--noise-atlas", atlas_arg] if cond == "E5" else [])
        stage_cmds.append({
            "stage_id": "cache_text",
            "role": "shared_frozen_text_cache_not_a_training_experiment",
            "action": "shared_artifact",
            "command": [
                python_exe, "-B", script, "cache-text", "--config", cfg_arg,
                "--cache-dir", cache_arg, "--class-split", split_arg, "--class-mapping", map_arg,
            ],
        })
        ap_args, ap_key = appr_args("finetune")
        st_comp = completion["stages"]["finetune"] if completion else {"action": "train"}
        cmd = [
            python_exe, "-B", script, "train",
            "--config", cfg_arg, "--cache-dir", cache_arg,
            "--profile", exp_id, "--repeat", str(repeat),
            "--data", data_arg, "--run-dir", str(root_run / "siglip2"),
            "--device", device, *ap_args, *common_dyn, "--authorize-training",
        ]
        if st_comp["action"] == "resume":
            cmd.append("--resume")
        stage_cmds.append({
            "stage_id": "finetune", "approval_key": ap_key, "action": st_comp["action"],
            "checkpoint_dir": str(exp_dir), "command": cmd,
        })
    elif arch == "resnet50":
        script = str(ROOT / "scripts" / "resnet50.py")
        ap_args, ap_key = appr_args("train")
        st_comp = completion["stages"]["train"] if completion else {"action": "train"}
        cmd = [
            python_exe, "-B", script, "train",
            "--profile", exp_id, "--repeat", str(repeat),
            "--config", cfg_arg, "--data", data_arg,
            "--bucket-bank", bank_arg, "--run-dir", str(root_run / "resnet50"),
            "--device", device, *ap_args, "--authorize-training",
        ]
        if cond == "E5" or noise_atlas_path is not None:
            cmd.extend(["--noise-atlas", atlas_arg])
        if st_comp["action"] == "resume":
            cmd.append("--resume")
        stage_cmds.append({
            "stage_id": "train", "approval_key": ap_key, "action": st_comp["action"],
            "checkpoint_dir": str(exp_dir), "command": cmd,
        })

    return {
        "experiment_id": exp_id,
        "architecture": arch,
        "condition": cond,
        "repeat": repeat,
        "shared_initialization_group": entry["shared_initialization_group"],
        "derived_global_seed": entry["seed_policy"]["derived_global_seed"],
        "checkpoint_dir": str(exp_dir),
        "completion": completion,
        "stage_commands": stage_cmds,
    }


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
            "--profile", profile, "--repeat", str(repeat), "--config", str(config_path),
            "--data", str(data_path) if data_path else "<STUDY_DATASET_JSON>",
            "--bucket-bank", str(bucket_bank_path) if bucket_bank_path else "<FROZEN_BUCKET_BANK_JSON>",
            "--run-dir", str(run_dir), "--device", device, "--authorize-training",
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
            "order": len(jobs) + 1, "profile": profile, "condition": DYNAMIC_PROFILES[profile],
            "repeat": repeat, "epochs": epochs_per_run, "stage_approval_id": f"train:{profile}",
            "completion": completion, "command": cmd,
        })

    return {
        "schema": 1, "orchestrator": "osr_unified_study_v2", "architecture": "resnet50",
        "execution_mode": "sequential_single_gpu", "concurrent_gpu_jobs_allowed": False,
        "primary_conditions": len(ORDERED_RESNET_PROFILES), "repeat": repeat,
        "initial_repeats_policy": config["repeats"], "planned_runs": len(jobs),
        "epochs_per_run": epochs_per_run, "total_model_epochs_for_repeat": len(jobs) * epochs_per_run,
        "seed_policy": repeat_policy(repeat, run_prefix="resnet50-dynamic-v2"),
        "shared_initialization_sha256": init_sha, "config_sha256": json_digest(config),
        "checkpoint_format": checkpoint_format_for(config), "jobs": jobs,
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


def preflight_selection(args, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Fail-closed full preflight across ALL selected experiments before launching ANY training."""
    blockers: list[str] = []
    if not args.run_dir:
        blockers.append("Missing --run-dir")
    if not (args.data and args.data.is_file()):
        blockers.append("Missing verified --data study JSON")
    if not (args.receipt and args.receipt.is_file()):
        blockers.append("Missing --receipt dataset receipt JSON")
    approval_map: dict[str, Any] = {}
    if not (args.approval_map and args.approval_map.is_file()):
        blockers.append("Missing --approval-map JSON")
    else:
        approval_map = read_json(args.approval_map)

    for entry in entries:
        exp_id = entry["experiment_id"]
        arch = entry["architecture"]
        cond = entry["condition"]
        if entry["preprocessing_status"] == "pending_adapter_implementation":
            blockers.append(f"{exp_id}: preprocessing adapter pending ({entry['preprocessing_dependency']})")
        if cond in {"E2", "E3", "E4", "E5"} and not (args.bucket_bank and args.bucket_bank.is_file()):
            blockers.append(f"{exp_id}: missing --bucket-bank")
        if cond == "E5" and not (args.noise_atlas and args.noise_atlas.is_file()):
            blockers.append(f"{exp_id}: missing --noise-atlas")
        if arch in {"vit", "hiera"}:
            if not (args.resource_report and args.resource_report.is_file()):
                blockers.append(f"{exp_id}: missing --resource-report")
            if not (args.annotation_policy and args.annotation_policy.is_file()):
                blockers.append(f"{exp_id}: missing --annotation-policy")
        if arch == "siglip2" and not args.cache_dir:
            pass  # defaults to .cache/siglip2
        for stage_spec in entry["stages"]:
            sid = stage_spec["stage_id"]
            if sid == "cache_text":
                continue
            resolved, _ = _resolve_approval_entry(approval_map, args.approval_map, _approval_lookup_keys(entry, sid))
            if resolved is None:
                blockers.append(f"{exp_id}:{sid}: missing approval entry in --approval-map")
    return {"passed": not blockers, "blockers": blockers, "checked_experiments": [e["experiment_id"] for e in entries]}


def _run_subprocess(cmd: list[str], label: str) -> float:
    started = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    elapsed = round(time.perf_counter() - started, 3)
    if proc.returncode != 0:
        raise RuntimeError(f"Stage {label} failed (exit={proc.returncode})")
    return elapsed


def _register_final_model(entry: dict[str, Any], run_dir: Path, post_check: dict[str, Any], stage_logs: list[dict[str, Any]]) -> Path:
    if not post_check["completed_verified"] or not post_check.get("final_checkpoint"):
        raise RuntimeError(
            f"Refusing to mark {entry['experiment_id']} complete: final checkpoint failed verification: {post_check}"
        )
    exp_dir = experiment_root_dir(entry, run_dir)
    reg_path = exp_dir / "final-model-registry.json"
    write_json(reg_path, {
        "schema": 1,
        "experiment_id": entry["experiment_id"],
        "architecture": entry["architecture"],
        "condition": entry["condition"],
        "repeat": entry["repeat"],
        "shared_initialization_group": entry["shared_initialization_group"],
        "derived_global_seed": entry["seed_policy"]["derived_global_seed"],
        "final_checkpoint": post_check["final_checkpoint"],
        "final_checkpoint_sha256": post_check.get("best_sha256") or post_check.get("latest_sha256"),
        "stage_logs": stage_logs,
        "completed_verified": True,
    })
    return reg_path


def _execute_experiment(args, entry: dict[str, Any]) -> dict[str, Any]:
    """Unified real execution handler covering ALL 6 finalized architectures."""
    arch = entry["architecture"]
    exp_id = entry["experiment_id"]
    if arch == "resnet50":
        return _execute_resnet50_experiment(args, entry)

    cfg_path = args.config or (ROOT / entry["recipe_path"])
    pre = inspect_experiment_completion(entry, args.run_dir, config_path=cfg_path)
    if pre["action"] == "error":
        raise RuntimeError(f"Integrity check failed for {exp_id}: {pre}")
    if pre["completed_verified"]:
        return {"experiment_id": exp_id, "architecture": arch, "action": "skipped_completed_verified", "stages": []}

    stage_plan = build_experiment_stage_plan(
        entry,
        run_dir=args.run_dir,
        config_path=cfg_path,
        data_path=args.data,
        receipt_path=args.receipt,
        bucket_bank_path=args.bucket_bank,
        noise_atlas_path=args.noise_atlas,
        resource_report_path=args.resource_report,
        annotation_policy_path=args.annotation_policy,
        approval_map_path=args.approval_map,
        cache_dir=args.cache_dir,
        class_split_path=args.class_split,
        class_mapping_path=args.class_mapping,
        device=args.device,
    )
    stage_logs: list[dict[str, Any]] = []
    s1_sha = s2_sha = None
    for step in stage_plan["stage_commands"]:
        sid = step["stage_id"]
        if step.get("action") == "skip":
            stage_logs.append({"stage_id": sid, "action": "skipped_completed_verified"})
            continue
        cmd = list(step["command"])
        if arch in {"vit", "hiera"} and sid == "initialize":
            pair_dir = Path(stage_plan["stage_commands"][1]["pair_dir"])
            s1_init = pair_dir / "initial_stage1.pt"
            s2_init = pair_dir / "initial_classifier.pt"
            if not s1_init.is_file() or (arch == "vit" and not s2_init.is_file()):
                _run_subprocess(cmd, f"{exp_id}:initialize")
            s1_sha = digest(s1_init)
            if arch == "vit":
                s2_sha = digest(s2_init)
            stage_logs.append({"stage_id": "initialize", "action": "verified_shared_init", "initial_stage1_sha256": s1_sha})
            continue
        if arch in {"vit", "hiera"}:
            cmd = [s1_sha if tok == "<INITIAL_STAGE1_SHA256>" else (s2_sha if tok == "<INITIAL_CLASSIFIER_SHA256>" else tok) for tok in cmd]
        if arch == "siglip2" and sid == "cache_text":
            if not (args.class_split and args.class_mapping):
                stage_logs.append({"stage_id": "cache_text", "action": "deferred_to_train_auto_cache"})
                continue
        elapsed = _run_subprocess(cmd, f"{exp_id}:{sid}")
        stage_logs.append({"stage_id": sid, "action": step.get("action", "run"), "elapsed_seconds": elapsed})

    post = inspect_experiment_completion(entry, args.run_dir, config_path=cfg_path)
    reg_path = _register_final_model(entry, args.run_dir, post, stage_logs)
    return {
        "experiment_id": exp_id,
        "architecture": arch,
        "action": "completed_verified",
        "final_model_registry": str(reg_path),
        "stages": stage_logs,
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
    resnet_run_dir = args.run_dir / "resnet50"
    cfg = load_resnet50_config(cfg_path)
    completion = inspect_resnet50_completion(resnet_run_dir, entry["experiment_id"], args.repeat, cfg)
    if completion["action"] == "error":
        raise RuntimeError(f"Run integrity check failed for {entry['experiment_id']}: {completion}")
    if completion["action"] == "skip":
        return {"experiment_id": entry["experiment_id"], "architecture": "resnet50", "action": "skipped_completed_verified", "epoch": completion["epoch"]}
    approval_map = read_json(args.approval_map)
    appr_entry, _ = _resolve_approval_entry(approval_map, args.approval_map, _approval_lookup_keys(entry, "train"))
    if appr_entry is None:
        raise RuntimeError(f"Missing approval entry for {entry['experiment_id']}")
    cmd = [
        sys.executable, "-B", str(ROOT / "scripts" / "resnet50.py"), "train",
        "--profile", entry["experiment_id"], "--repeat", str(args.repeat),
        "--config", str(cfg_path), "--data", str(args.data),
        "--bucket-bank", str(args.bucket_bank), "--run-dir", str(resnet_run_dir),
        "--device", args.device, "--receipt", str(args.receipt),
        "--approval", appr_entry["path"], "--approval-sha256", appr_entry["sha256"],
        "--authorize-training",
    ]
    if entry["condition"] == "E5":
        cmd.extend(["--noise-atlas", str(args.noise_atlas)])
    if completion["action"] == "resume":
        cmd.append("--resume")
    elapsed = _run_subprocess(cmd, entry["experiment_id"])
    post = inspect_experiment_completion(entry, args.run_dir, config_path=cfg_path)
    reg_path = _register_final_model(entry, args.run_dir, post, [{"stage_id": "train", "elapsed_seconds": elapsed}])
    return {
        "experiment_id": entry["experiment_id"], "architecture": "resnet50",
        "action": completion["action"], "elapsed_seconds": elapsed,
        "final_model_registry": str(reg_path),
    }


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
    parser.add_argument("--annotation-policy", type=Path)
    parser.add_argument("--approval-map", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--class-split", type=Path)
    parser.add_argument("--class-mapping", type=Path)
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
    stage_plans = [
        build_experiment_stage_plan(
            entry,
            run_dir=args.run_dir,
            config_path=args.config,
            data_path=args.data,
            receipt_path=args.receipt,
            bucket_bank_path=args.bucket_bank,
            noise_atlas_path=args.noise_atlas,
            resource_report_path=args.resource_report,
            annotation_policy_path=args.annotation_policy,
            approval_map_path=args.approval_map,
            cache_dir=args.cache_dir,
            class_split_path=args.class_split,
            class_mapping_path=args.class_mapping,
            device=args.device,
        )
        for entry in plan["runs"]
    ]
    plan["stage_plans"] = stage_plans
    plan["handlers_registered"] = sorted(ARCHITECTURES.keys())
    if args.plan:
        if args.output_log:
            write_json(args.output_log, plan)
        print(json.dumps(plan, indent=2, allow_nan=False))
        return

    # Full selection preflight BEFORE launching ANY training subprocess.
    preflight = preflight_selection(args, plan["runs"])
    if not preflight["passed"]:
        raise RuntimeError(f"Selection preflight blocked execution: {preflight['blockers']}")

    lock_path = args.run_dir / f"repeat-{args.repeat}" / "study-orchestrator.lock"
    results = []
    with exclusive_writer(lock_path):
        for entry in plan["runs"]:
            results.append(_execute_experiment(args, entry))
    report = {"plan": plan, "preflight": preflight, "execution_log": results, "completed_all": True}
    if args.output_log:
        write_json(args.output_log, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, PermissionError, NotImplementedError, FileNotFoundError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, allow_nan=False), file=sys.stderr)
        raise SystemExit(2)
