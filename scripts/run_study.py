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
from experiments.q8 import completed, early_only, horizon, stage_options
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
from workspace import live_path
from standard_vit.config import read_json
from standard_vit.repro import digest, exclusive_writer, json_digest, repeat_policy, write_json
from vit_supcon.config import load_profiles as load_vit_supcon_profiles, validate_recipe as validate_vit_supcon_recipe

ORDERED_RESNET_PROFILES = tuple(f"RESNET-E{n}" for n in range(1, 6))


def _resolve_approval_entry(approval_map: dict[str, Any], approval_map_path: Path | None, keys: list[str]) -> tuple[dict[str, Any] | None, str | None]:
    for key in keys:
        entry = approval_map.get(key)
        if isinstance(entry, dict) and entry.get("path") and entry.get("sha256"):
            appr_file = live_path(entry["path"]) if Path(entry["path"]).is_absolute() else Path(entry["path"])
            if not appr_file.is_absolute() and approval_map_path is not None:
                appr_file = live_path(approval_map_path.parent / appr_file)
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


def selection_summary(state, directory):
    selection = state.get("selection")
    if not selection:
        return None
    history = selection["history"]
    return {**{key: value for key, value in selection.items() if key != "history"},
            "stopped_epoch": history[-1]["epoch"], "total_completed_epochs": len(history),
            "best_checkpoint": str(directory / "best.pt"), "resume_checkpoint": str(directory / "last.pt")}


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
        if state.get("identity", {}).get("recipe", config) != config:
            raise ValueError("Checkpoint recipe mismatch")
        epoch = int(state["epoch"])
        options = config["training"]
        if completed(options, state, epoch, "epochs"):
            best_latest = profile_dir / "best" / "latest.json"
            if not best_latest.is_file():
                return {"action": "error", "status": "missing_best_checkpoint", "profile_dir": str(profile_dir)}
            best_rec = state["best_checkpoint"]
            best_path = profile_dir / "best.pt"
            if not best_path.is_file() or digest(best_path) != best_rec["sha256"]:
                return {"action": "error", "status": "corrupt_best_checkpoint", "profile_dir": str(profile_dir)}
            return {
                "action": "skip",
                "status": "completed_verified",
                "profile_dir": str(profile_dir),
                "epoch": epoch,
                "latest_sha256": record["sha256"],
                "best_sha256": best_rec["sha256"],
                "selection": selection_summary(state, profile_dir),
                "final_checkpoint": str(best_path),
            }
        if epoch > 0 and (early_only(options) or epoch < options["epochs"]):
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


def _load_architecture_config(entry: dict[str, Any], config_path: Path | None = None) -> tuple[Path, dict[str, Any]]:
    arch = entry["architecture"]
    resolved = Path(config_path) if config_path is not None else (ROOT / entry["recipe_path"])
    if not resolved.is_file():
        raise FileNotFoundError(f"Resolved recipe/config file missing for {entry['experiment_id']}: {resolved}")
    if arch == "vit":
        return resolved, validate_vit_supcon_recipe(resolved)
    if arch == "hiera":
        return resolved, validate_hiera_mae_recipe(resolved)
    if arch == "dinov3":
        return resolved, load_dinov3_config(resolved)
    if arch == "convnextv2":
        return resolved, load_convnextv2_config(resolved)
    if arch == "siglip2":
        return resolved, load_siglip2_config(resolved)
    if arch == "resnet50":
        return resolved, load_resnet50_config(resolved)
    raise ValueError(f"Unsupported architecture {arch!r}")


def load_registered_recipe(
    entry: dict[str, Any],
    run_dir: Path,
    *,
    explicit_config: Path | None = None,
) -> tuple[Path, dict[str, Any], str, dict[str, Any] | None]:
    """Load the approved recipe recorded in final-model-registry.json (never silently fall back to pilot).

    If ``final-model-registry.json`` exists, its recorded ``recipe_path`` and ``recipe_sha256``
    are authoritative; passing a mismatched ``explicit_config`` fails closed.
    """
    exp_dir = experiment_root_dir(entry, run_dir)
    reg_path = exp_dir / "final-model-registry.json"
    if reg_path.is_file():
        reg = read_json(reg_path)
        if (
            reg.get("experiment_id") != entry["experiment_id"]
            or reg.get("architecture") != entry["architecture"]
            or reg.get("completed_verified") is not True
        ):
            raise ValueError(f"Invalid final-model-registry.json for {entry['experiment_id']}: {reg_path}")
        rec_path_raw = reg.get("recipe_path") or reg.get("config_path")
        rec_sha = reg.get("recipe_sha256") or reg.get("config_sha256")
        if explicit_config is not None:
            resolved, cfg = _load_architecture_config(entry, explicit_config)
            if rec_sha and json_digest(cfg) != rec_sha:
                raise ValueError(
                    f"Explicit config {resolved} SHA-256 {json_digest(cfg)} disagrees with "
                    f"registered production recipe SHA-256 {rec_sha} for {entry['experiment_id']}"
                )
            return resolved, cfg, json_digest(cfg), reg
        if not rec_path_raw or not rec_sha:
            raise ValueError(
                f"final-model-registry.json for {entry['experiment_id']} lacks recorded recipe_path/recipe_sha256; "
                "refusing to silently fall back to a historical pilot recipe"
            )
        rec_path = Path(rec_path_raw)
        if not rec_path.is_file():
            raise FileNotFoundError(
                f"Registered production recipe for {entry['experiment_id']} is missing: {rec_path}"
            )
        resolved, cfg = _load_architecture_config(entry, rec_path)
        actual_sha = json_digest(cfg)
        if actual_sha != rec_sha:
            raise ValueError(
                f"Registered recipe digest mismatch for {entry['experiment_id']}: "
                f"expected {rec_sha}, got {actual_sha}"
            )
        return resolved, cfg, actual_sha, reg

    if explicit_config is not None:
        resolved, cfg = _load_architecture_config(entry, explicit_config)
        return resolved, cfg, json_digest(cfg), None
    raise FileNotFoundError(
        f"Missing final-model-registry.json for {entry['experiment_id']} at {reg_path} "
        "and no explicit --config provided; refusing to silently substitute a pilot recipe"
    )


def _inspect_registry_stage(
    stage_dir: Path,
    expected_stage: str,
    *,
    require_best: bool = False,
    expected_recipe_sha256: str | None = None,
    parent_stage1_sha256: str | None = None,
) -> dict[str, Any]:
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
            run_rec = reg.get("run") or {}
            if expected_recipe_sha256 and run_rec.get("recipe_sha256") != expected_recipe_sha256:
                return {
                    "action": "error",
                    "status": "recipe_sha256_mismatch",
                    "stage_dir": str(stage_dir),
                    "expected": expected_recipe_sha256,
                    "found": run_rec.get("recipe_sha256"),
                }
            if reg.get("status") in {"completed", "experimentally_verified"}:
                section = "stage1" if expected_stage.startswith("stage1") else "stage2"
                options = run_rec.get("recipe", {}).get(section)
                if options and early_only(options) and not completed(options, prog, epoch, "epochs"):
                    raise ValueError("Incomplete early-stopping stage marked completed")
                if reg.get("progress_sha256") != digest(prog_path):
                    return {"action": "error", "status": "progress_hash_mismatch", "stage_dir": str(stage_dir)}
                out: dict[str, Any] = {
                    "action": "skip",
                    "status": "completed_verified",
                    "stage_dir": str(stage_dir),
                    "epoch": epoch,
                    "latest_sha256": prog["latest_sha256"],
                    "recipe_sha256": run_rec.get("recipe_sha256"),
                }
                if require_best:
                    best_epoch = int(prog["best_epoch"])
                    best_path = stage_dir / "best.pt"
                    if not best_path.is_file() or digest(best_path) != prog["best_sha256"]:
                        return {"action": "error", "status": "corrupt_best_checkpoint", "stage_dir": str(stage_dir)}
                    if parent_stage1_sha256:
                        import torch

                        state = torch.load(best_path, map_location="cpu", weights_only=False)
                        found_parent = (state.get("parent_stage1") or {}).get("checkpoint_sha256")
                        if found_parent != parent_stage1_sha256:
                            return {
                                "action": "error",
                                "status": "parent_stage_sha256_mismatch",
                                "stage_dir": str(stage_dir),
                                "expected": parent_stage1_sha256,
                                "found": found_parent,
                            }
                    out["selection"] = selection_summary(prog, stage_dir)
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


def _inspect_dinov3_stage(
    stage_dir: Path,
    stage_id: str,
    config: dict[str, Any] | None,
    *,
    expected_parent_sha256: str | None = None,
) -> dict[str, Any]:
    ckpt_path = stage_dir / "latest.pt"
    if not ckpt_path.is_file():
        return {"action": "train", "status": "not_started", "stage_dir": str(stage_dir)}
    try:
        import torch

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if state.get("format") != "osr-dinov3-v1":
            return {"action": "error", "status": "incompatible_checkpoint_format", "stage_dir": str(stage_dir)}
        identity = state.get("identity") or {}
        if config is not None:
            expected_cfg_sha = json_digest(config)
            if "recipe" in identity and json_digest(identity["recipe"]) != expected_cfg_sha:
                raise ValueError("Checkpoint recipe mismatch")
            found_cfg_sha = identity.get("config_sha256") or identity.get("recipe_sha256")
            if found_cfg_sha is not None and found_cfg_sha != expected_cfg_sha:
                return {
                    "action": "error",
                    "status": "config_sha256_mismatch",
                    "stage_dir": str(stage_dir),
                    "expected": expected_cfg_sha,
                    "found": found_cfg_sha,
                }
        if expected_parent_sha256 and identity.get("pretrain_sha256", identity.get("parent_sha256")) != expected_parent_sha256:
            return {
                "action": "error",
                "status": "parent_stage_sha256_mismatch",
                "stage_dir": str(stage_dir),
                "expected": expected_parent_sha256,
                "found": identity.get("parent_sha256"),
            }
        progress = state["progress"]
        if config is None:
            return {"action": "resume", "status": "in_progress_config_unverified", "stage_dir": str(stage_dir), "progress": progress}
        if stage_id in {"ssl", "gram"}:
            done = completed(stage_options(config, "dinov3:" + stage_id), state, progress["step"], "steps")
        else:
            done = completed(config["linear"], state, progress["epoch"], "epochs")
        sha = digest(ckpt_path)
        if done:
            selected = stage_dir / "best.pt"
            best_sha = state.get("best_sha256")
            if not best_sha or not selected.is_file() or digest(selected) != best_sha:
                raise ValueError(f"Missing or corrupt DINOv3 best checkpoint for {stage_id}: {selected}")
            return {
                "action": "skip",
                "status": "completed_verified",
                "stage_dir": str(stage_dir),
                "progress": progress,
                "latest_sha256": sha,
                "parent_sha256": identity.get("parent_sha256"),
                "final_checkpoint": str(selected),
                "best_sha256": best_sha,
                "selection": selection_summary(state, stage_dir),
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


def _inspect_convnextv2_stage(
    stage_dir: Path,
    stage_id: str,
    config: dict[str, Any] | None,
    *,
    expected_parent_sha256: str | None = None,
) -> dict[str, Any]:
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
        identity = state.get("identity") or {}
        if config is not None:
            expected_cfg_sha = json_digest(config)
            if "recipe" in identity and json_digest(identity["recipe"]) != expected_cfg_sha:
                raise ValueError("Checkpoint recipe mismatch")
            found_cfg_sha = identity.get("config_sha256")
            if found_cfg_sha is not None and found_cfg_sha != expected_cfg_sha:
                return {
                    "action": "error",
                    "status": "config_sha256_mismatch",
                    "stage_dir": str(stage_dir),
                    "expected": expected_cfg_sha,
                    "found": found_cfg_sha,
                }
        if expected_parent_sha256 and identity.get("pretrain_sha256", identity.get("parent_sha256")) != expected_parent_sha256:
            return {
                "action": "error",
                "status": "parent_stage_sha256_mismatch",
                "stage_dir": str(stage_dir),
                "expected": expected_parent_sha256,
                "found": identity.get("parent_sha256"),
            }
        key = "pretrain" if stage_id == "fcmae_pretrain" else "finetune"
        done_steps = int(state["progress"]["optimizer_steps"])
        if config is not None and completed(config[key], state, done_steps, "steps"):
            best = state["best_checkpoint"]
            best_path = stage_dir / "best.pt"
            if not best_path.is_file() or digest(best_path) != best["sha256"]:
                raise ValueError("Missing or corrupt ConvNeXt best checkpoint")
            return {
                "action": "skip",
                "status": "completed_verified",
                "stage_dir": str(stage_dir),
                "optimizer_steps": done_steps,
                "best_sha256": best["sha256"],
                "selection": selection_summary(state, stage_dir),
                "latest_sha256": rec["sha256"],
                "parent_sha256": identity.get("parent_sha256"),
                "final_checkpoint": str(best_path),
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
        expected_cfg_sha = json_digest(config)
        if rec.get("config_sha256") not in (None, expected_cfg_sha):
            return {
                "action": "error",
                "status": "config_sha256_mismatch",
                "stage_dir": str(exp_dir),
                "expected": expected_cfg_sha,
                "found": rec.get("config_sha256"),
            }
        ckpt_path = exp_dir / f"state-{rec['slot']}.pt"
        if not ckpt_path.is_file() or digest(ckpt_path) != rec["sha256"]:
            return {"action": "error", "status": "corrupt_checkpoint", "stage_dir": str(exp_dir)}
        import torch

        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if state.get("format") != "osr-siglip2-v1":
            return {"action": "error", "status": "incompatible_checkpoint_format", "stage_dir": str(exp_dir)}
        if state.get("identity", {}).get("recipe", config) != config:
            raise ValueError("Checkpoint recipe mismatch")
        epoch = int(state["epoch"])
        if completed(config["training"], state, epoch, "epochs"):
            best_ptr = exp_dir / "best" / "latest.json"
            if not best_ptr.is_file():
                return {"action": "error", "status": "missing_best_checkpoint", "stage_dir": str(exp_dir)}
            best_rec = state["best_checkpoint"]
            if best_rec.get("config_sha256") not in (None, expected_cfg_sha):
                return {"action": "error", "status": "best_config_sha256_mismatch", "stage_dir": str(exp_dir)}
            best_path = exp_dir / "best.pt"
            if not best_path.is_file() or digest(best_path) != best_rec["sha256"]:
                return {"action": "error", "status": "corrupt_best_checkpoint", "stage_dir": str(exp_dir)}
            return {
                "action": "skip",
                "status": "completed_verified",
                "stage_dir": str(exp_dir),
                "epoch": epoch,
                "latest_sha256": rec["sha256"],
                "best_sha256": best_rec["sha256"],
                "selection": selection_summary(state, exp_dir),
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
        cfg_sha = json_digest(_load_architecture_config(entry, config_path)[1]) if (config_path and config_path.is_file()) else None
        s1 = _inspect_registry_stage(exp_dir / "stage1", "stage1_supcon", require_best=True, expected_recipe_sha256=cfg_sha)
        s2 = _inspect_registry_stage(
            exp_dir / "stage2", "stage2_linear_probe", require_best=True,
            expected_recipe_sha256=cfg_sha,
            parent_stage1_sha256=s1.get("best_sha256") if s1["action"] == "skip" else None,
        )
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
        cfg_sha = json_digest(_load_architecture_config(entry, config_path)[1]) if (config_path and config_path.is_file()) else None
        s1 = _inspect_registry_stage(exp_dir / "stage1", "stage1_mae", require_best=True, expected_recipe_sha256=cfg_sha)
        s2 = _inspect_registry_stage(
            exp_dir / "stage2", "stage2_finetune", require_best=True,
            expected_recipe_sha256=cfg_sha,
            parent_stage1_sha256=s1.get("best_sha256") if s1["action"] == "skip" else None,
        )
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
        s2 = _inspect_dinov3_stage(
            exp_dir / "gram", "gram", cfg,
            expected_parent_sha256=s1.get("best_sha256") if s1["action"] == "skip" else None,
        )
        s3 = _inspect_dinov3_stage(
            exp_dir / "linear" / "gram", "linear_probe", cfg,
            expected_parent_sha256=s2.get("best_sha256") if s2["action"] == "skip" else None,
        )
        stages = {"ssl": s1, "gram": s2, "linear_probe": s3}
        overall = "error" if any(s["action"] == "error" for s in stages.values()) else (
            "skip" if all(s["action"] == "skip" for s in stages.values()) else (
                "resume" if any(s["action"] == "resume" for s in stages.values()) else "train"
            )
        )
        return {"experiment_id": entry["experiment_id"], "architecture": arch, "exp_dir": str(exp_dir),
                "stages": stages, "action": overall, "completed_verified": overall == "skip",
                "final_checkpoint": s3.get("final_checkpoint"), "best_sha256": s3.get("best_sha256")}
    if arch == "convnextv2":
        cfg = load_convnextv2_config(config_path) if (config_path and config_path.is_file()) else None
        s1 = _inspect_convnextv2_stage(exp_dir / "pretrain", "fcmae_pretrain", cfg)
        s2 = _inspect_convnextv2_stage(
            exp_dir / "finetune", "finetune", cfg,
            expected_parent_sha256=s1.get("best_sha256") if s1["action"] == "skip" else None,
        )
        stages = {"fcmae_pretrain": s1, "finetune": s2}
        overall = "error" if any(s["action"] == "error" for s in stages.values()) else (
            "skip" if all(s["action"] == "skip" for s in stages.values()) else (
                "resume" if any(s["action"] == "resume" for s in stages.values()) else "train"
            )
        )
        return {"experiment_id": entry["experiment_id"], "architecture": arch, "exp_dir": str(exp_dir),
                "stages": stages, "action": overall, "completed_verified": overall == "skip",
                "final_checkpoint": s2.get("final_checkpoint"), "best_sha256": s2.get("best_sha256")}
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
    options = config["training"]
    epochs_per_run = None if early_only(options) else options["epochs"]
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
                appr_file = live_path(approval_map_path.parent / appr_file)
            receipt_placeholder = str(data_path.parent / "dataset-receipt.json") if data_path else "<DATASET_RECEIPT_JSON>"
            cmd.extend(["--receipt", receipt_placeholder, "--approval", str(appr_file), "--approval-sha256", str(appr_entry["sha256"])])
        else:
            cmd.extend(["--receipt", "<DATASET_RECEIPT_JSON>", "--approval", f"<APPROVAL_{profile}_JSON>", "--approval-sha256", f"<SHA256_{profile}>"])
        if completion["action"] == "resume":
            cmd.append("--resume")
        jobs.append({
            "order": len(jobs) + 1, "profile": profile, "condition": DYNAMIC_PROFILES[profile],
            "repeat": repeat, "epochs": epochs_per_run, "schedule_epochs": horizon(options, "epochs"),
            "stopping_mode": options.get("stopping_mode", "finite"), "stage_approval_id": f"train:{profile}",
            "completion": completion, "command": cmd,
        })

    return {
        "schema": 1, "orchestrator": "osr_unified_study_v2", "architecture": "resnet50",
        "execution_mode": "sequential_single_gpu", "concurrent_gpu_jobs_allowed": False,
        "primary_conditions": len(ORDERED_RESNET_PROFILES), "repeat": repeat,
        "initial_repeats_policy": config["repeats"], "planned_runs": len(jobs),
        "epochs_per_run": epochs_per_run, "total_model_epochs_for_repeat": (
            len(jobs) * epochs_per_run if epochs_per_run is not None else None),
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


def _stage_approval_stage_name(entry: dict[str, Any], stage_id: str) -> str:
    arch = entry["architecture"]
    exp_id = entry["experiment_id"]
    if arch == "resnet50":
        return f"train:{exp_id}"
    if arch == "dinov3" and stage_id == "linear_probe":
        return "linear:gram"
    if arch == "convnextv2":
        return "pretrain" if stage_id == "fcmae_pretrain" else "finetune"
    if arch == "siglip2":
        return "train"
    return stage_id


def _expected_stage_approval(
    entry: dict[str, Any],
    stage_id: str,
    *,
    cfg: dict[str, Any],
    commit: str,
    cohort_identity: dict[str, Any],
    receipt_sha: str,
    resource_report_path: Path | None,
    annotation_policy_path: Path | None,
) -> dict[str, Any]:
    arch = entry["architecture"]
    recipe_sha = json_digest(cfg)
    if arch in {"vit", "hiera"}:
        from standard_vit.config import HIERA_MODEL, VIT_MODEL

        expected: dict[str, Any] = {
            "schema": 1,
            "model": VIT_MODEL if arch == "vit" else HIERA_MODEL,
            "training_strategy": entry["training_pipeline"],
            "dataset": cohort_identity,
            "dataset_receipt_sha256": receipt_sha,
            "recipe_sha256": recipe_sha,
            "initialization": "scratch",
            "repository_commit": commit,
            "resource_evidence_sha256": digest(resource_report_path) if resource_report_path else None,
            "annotation_policy_sha256": digest(annotation_policy_path) if annotation_policy_path else None,
            "sampling": cfg["sampler"]["mode"] if arch == "vit" else "matched_instance_exposures",
            "input_policy": {
                "layout": "letterbox",
                "size": 224,
                "resampling": cfg["resampling"],
                "mean": cfg["mean"],
                "std": cfg["std"],
                **({"augmentation_policy": cfg["augmentation_policy"]} if arch == "vit" else {}),
            },
            "calibration_policy": {
                "cohort": "known_validation",
                "transfer": "training_matched",
                "known_acceptance": cfg["known_acceptance"],
            },
        }
        return expected

    if arch == "dinov3":
        initialization: Any = "scratch" if stage_id == "ssl" else (
            "completed_ssl" if stage_id == "gram" else "frozen_ema_teacher:gram"
        )
    elif arch == "convnextv2":
        initialization = "scratch" if stage_id == "fcmae_pretrain" else "completed_fcmae"
    elif arch == "siglip2":
        initialization = {
            "checkpoint": entry["initialization"]["checkpoint"],
            "revision": entry["initialization"]["revision"],
            "weights_sha256": entry["initialization"]["weights_sha256"],
        }
    else:
        initialization = "scratch"

    return {
        "schema": 1,
        "model": entry["model_id"],
        "stage": _stage_approval_stage_name(entry, stage_id),
        "initialization": initialization,
        "repository_commit": commit,
        "recipe_sha256": recipe_sha,
        "dataset": cohort_identity,
        "dataset_receipt_sha256": receipt_sha,
        "sampling": cohort_identity.get("sampling"),
    }


def _load_arch_path_map(map_path: Path | None) -> dict[str, Path]:
    """Load an ``{architecture: path}`` JSON mapping resolving relative paths beside the map."""
    if map_path is None:
        return {}
    if not map_path.is_file():
        raise FileNotFoundError(f"Architecture path map not found: {map_path}")
    raw = read_json(map_path)
    if not isinstance(raw, dict):
        raise ValueError(f"Architecture path map must be a JSON object: {map_path}")
    resolved: dict[str, Path] = {}
    for arch, val in raw.items():
        if arch not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture {arch!r} in {map_path}")
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Invalid path value for {arch!r} in {map_path}")
        p = Path(val)
        if not p.is_absolute():
            p = (map_path.parent / p).resolve()
        resolved[arch] = live_path(p)
    return resolved


def _verify_siglip2_assets(
    cfg: dict[str, Any],
    *,
    cache_dir: Path | None,
    class_split_path: Path | None,
    class_mapping_path: Path | None,
    cohort_classes=None,
    cohort_split_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify SigLIP 2 pinned pretrained weights, class split/mapping, and frozen text cache (no network)."""
    from huggingface_hub import hf_hub_download
    from siglip2.pretrained import Pretrained, WEIGHTS_SHA256, prompt_rows
    from standard_vit.data import ClassSplit

    if class_split_path is None or not class_split_path.is_file():
        raise ValueError("siglip2: missing --class-split JSON required for frozen text-cache workflow")
    if class_mapping_path is None or not class_mapping_path.is_file():
        raise ValueError("siglip2: missing --class-mapping JSON required for frozen text-cache workflow")
    if cache_dir is None or not cache_dir.is_dir():
        raise ValueError(f"siglip2: missing --cache-dir directory containing verified text cache: {cache_dir}")

    split_sha = digest(class_split_path)
    if cohort_split_sha256 is not None and split_sha != cohort_split_sha256:
        raise ValueError(
            f"siglip2: --class-split SHA-256 {split_sha} disagrees with study dataset class_split {cohort_split_sha256}"
        )
    classes = ClassSplit.from_json(class_split_path)
    mapping = read_json(class_mapping_path)
    if cohort_classes is not None and classes.classes != cohort_classes.classes:
        raise ValueError("siglip2: --class-split class indices disagree with study cohort")

    weights_path = Path(
        hf_hub_download(
            cfg["checkpoint"],
            "model.safetensors",
            revision=cfg["revision"],
            local_files_only=True,
        )
    )
    actual_weights_sha = digest(weights_path)
    if actual_weights_sha != WEIGHTS_SHA256:
        raise ValueError(
            f"siglip2: pinned pretrained weights SHA-256 mismatch: expected {WEIGHTS_SHA256}, got {actual_weights_sha}"
        )

    assets = Pretrained(cfg, download=False)
    prompts = prompt_rows(classes.classes, mapping, cfg["prompt_template"])
    metadata = assets.cache_metadata(prompts, split_sha)
    fingerprint = json_digest(metadata)
    cache_file = cache_dir / f"{fingerprint}.safetensors"
    if not cache_file.is_file():
        raise FileNotFoundError(
            f"siglip2: verified text cache missing at {cache_file} (run scripts/siglip2.py cache-text first)"
        )
    from safetensors import safe_open
    import hashlib as _hashlib

    with safe_open(cache_file, framework="pt", device="cpu") as fh:
        stored = json.loads(fh.metadata()["osr"])
        emb = fh.get_tensor("text_embeddings").clone()
    vec_sha = _hashlib.sha256(emb.numpy().tobytes()).hexdigest()
    if stored != {"metadata": metadata, "fingerprint": fingerprint, "vectors_sha256": vec_sha}:
        raise ValueError(f"siglip2: text cache metadata or vectors checksum mismatch: {cache_file}")
    if tuple(emb.shape) != tuple(metadata["dimensions"]):
        raise ValueError(f"siglip2: text cache tensor shape {tuple(emb.shape)} != {tuple(metadata['dimensions'])}")
    return {
        "weights_path": str(weights_path),
        "weights_sha256": actual_weights_sha,
        "text_cache_path": str(cache_file),
        "text_cache_fingerprint": fingerprint,
        "text_cache_vectors_sha256": vec_sha,
        "text_cache_file_sha256": digest(cache_file),
        "class_split_sha256": split_sha,
        "class_mapping_sha256": digest(class_mapping_path),
    }


def _verify_resource_report(path: Path | None, cfg: dict[str, Any], arch: str, exp_id: str) -> str | None:
    if path is None or not path.is_file():
        raise ValueError(f"{exp_id}: missing approved resource report JSON for architecture {arch!r}")
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{exp_id}: invalid resource report: {path}")
    expected_sha = json_digest(cfg)
    actual_sha = data.get("recipe_sha256")
    if actual_sha != expected_sha:
        raise ValueError(
            f"{exp_id}: resource report recipe_sha256 ({actual_sha}) disagrees with "
            f"resolved {arch} recipe ({expected_sha})"
        )
    if data.get("approved") is not True:
        raise ValueError(f"{exp_id}: resource report lacks approved=true: {path}")
    if arch == "resnet50":
        from check_resnet50_readiness import _check_hardware_budget

        chk = _check_hardware_budget(path, cfg, require_adaptive_transitions=("batch_schedule" in cfg))
        if chk["status"] != "PASS":
            raise ValueError(f"{exp_id}: {chk['detail']}")
    return digest(path)


def preflight_selection(args, entries: list[dict[str, Any]], *, allow_dirty_repo: bool = False,
                        reuse_verified_receipt: bool = False) -> dict[str, Any]:
    """Fail-closed full preflight across ALL selected experiments before launching ANY training."""
    from experiments.adapters import load_atlas_for_bank, load_bucket_bank_dict
    from experiments.partition import validate_partition_manifest
    from resnet50.buckets import load_bank as load_resnet_bank, validate_bank_training_budget
    from standard_vit.evidence import git_commit, validate_approval
    from standard_vit.study import check_receipt, load_cohort, verified_study_metadata

    blockers: list[str] = []
    verified: dict[str, Any] = {"experiments": {}}
    for value in vars(args).values():
        if isinstance(value, Path):
            live_path(value)
    if not args.run_dir:
        blockers.append("Missing --run-dir")
    if not (args.data and args.data.is_file()):
        blockers.append("Missing verified --data study JSON")
    if not (args.receipt and args.receipt.is_file()):
        blockers.append("Missing --receipt dataset receipt JSON")

    commit: str | None = None
    try:
        commit = git_commit(require_clean=not allow_dirty_repo)
        verified["repository_commit"] = commit
    except Exception as exc:
        blockers.append(f"Repository check failed: {exc}")

    cohort = None
    receipt_sha: str | None = None
    split_sha: str | None = None
    if args.data and args.data.is_file():
        spec = read_json(args.data)
        split_path = (
            live_path(args.data.parent / spec["class_split"])
            if isinstance(spec, dict) and isinstance(spec.get("class_split"), str)
            else None
        )
        if split_path is None or not split_path.is_file():
            blockers.append("Missing approved class partition manifest referenced by --data")
        else:
            try:
                split_info = validate_partition_manifest(split_path, require_approved=True)
                candidate = read_json(ROOT / "docs" / "cand_700k_100uv_200u.json")
                if (read_json(split_path).get("partition_name") != candidate["partition_name"]
                        or split_info["class_lists_sha256"] != candidate["class_lists_sha256"]):
                    raise ValueError("Class partition differs from the researcher-selected candidate awaiting identity approval")
                split_sha = digest(split_path)
                verified["class_split_sha256"] = split_sha
                verified["class_split"] = split_info
            except Exception as exc:
                blockers.append(f"Class partition check failed: {exc}")
        try:
            if reuse_verified_receipt:
                cohort = verified_study_metadata(args.data, args.receipt)
                verified["receipt_check"] = "verified_receipt_and_live_metadata"
            else:
                cohort = load_cohort(args.data, paired_options=True)
            verified["dataset_identity_sha256"] = json_digest(cohort.identity)
            if "relocated_dataset_root" in cohort.identity:
                verified["relocated_dataset_root"] = cohort.identity["relocated_dataset_root"]
                verified["relocation_evidence_sha256"] = cohort.identity["relocation_evidence_sha256"]
        except Exception as exc:
            blockers.append(f"Dataset/relocation gate failed: {exc}")
        if cohort is not None and args.receipt and args.receipt.is_file():
            try:
                if not reuse_verified_receipt:
                    check_receipt(cohort, args.receipt)
                receipt_sha = digest(args.receipt)
                verified["dataset_receipt_sha256"] = receipt_sha
            except Exception as exc:
                blockers.append(f"Dataset receipt check failed: {exc}")

    approval_map: dict[str, Any] = {}
    if not (args.approval_map and args.approval_map.is_file()):
        blockers.append("Missing --approval-map JSON")
    else:
        raw_map = read_json(args.approval_map)
        if not isinstance(raw_map, dict):
            blockers.append("--approval-map must be a JSON object")
        else:
            approval_map = raw_map
            verified["approval_map_sha256"] = digest(args.approval_map)

    recipes_map: dict[str, Path] = {}
    if getattr(args, "recipes_map", None) is not None:
        try:
            recipes_map = _load_arch_path_map(args.recipes_map)
        except Exception as exc:
            blockers.append(f"Invalid --recipes-map: {exc}")

    resource_reports_map: dict[str, Path] = {}
    if getattr(args, "resource_reports_map", None) is not None:
        try:
            resource_reports_map = _load_arch_path_map(args.resource_reports_map)
        except Exception as exc:
            blockers.append(f"Invalid --resource-reports-map: {exc}")

    verified["resolved_recipes"] = {}
    verified["resource_reports"] = {}
    siglip2_checked: dict[str, Any] | None = None
    bank_cache: dict[str, dict[str, Any]] = {}
    atlas_checks = set()
    for entry in entries:
        exp_id = entry["experiment_id"]
        arch = entry["architecture"]
        cond = entry["condition"]
        exp_info: dict[str, Any] = {"approvals": {}}
        if entry["preprocessing_status"] == "pending_adapter_implementation":
            blockers.append(f"{exp_id}: preprocessing adapter pending ({entry['preprocessing_dependency']})")
            continue

        cfg_path = recipes_map.get(arch) or getattr(args, "config", None) or (ROOT / entry["recipe_path"])
        res_report_path = resource_reports_map.get(arch) or getattr(args, "resource_report", None)
        cfg: dict[str, Any] | None = None
        try:
            cfg_path, cfg = _load_architecture_config(entry, cfg_path)
            exp_info["recipe_path"] = str(cfg_path.resolve())
            exp_info["recipe_sha256"] = json_digest(cfg)
            if cohort is not None and cohort.identity.get("selection_condition") != "foreground":
                raise ValueError("Study selection requires foreground validation")
            verified["resolved_recipes"][arch] = {
                "path": str(cfg_path.resolve()),
                "recipe_sha256": exp_info["recipe_sha256"],
                "file_sha256": digest(cfg_path),
            }
            if arch == "convnextv2":
                from convnextv2.config import require_budget

                require_budget(cfg, "pretrain")
                require_budget(cfg, "finetune")
        except Exception as exc:
            blockers.append(f"{exp_id}: invalid resolved recipe/config: {exc}")

        if cond in {"E2", "E3", "E4", "E5"} or arch == "resnet50":
            if not (args.bucket_bank and args.bucket_bank.is_file()):
                blockers.append(f"{exp_id}: missing --bucket-bank")
            else:
                try:
                    if arch == "resnet50" and cfg is not None and cohort is not None:
                        bank = load_resnet_bank(args.bucket_bank, cfg["dynamic"]["bucket_bank_sha256"], cohort.identity)
                        validate_bank_training_budget(bank, cfg)
                    else:
                        bank = load_bucket_bank_dict(args.bucket_bank, None, arch)
                    bank_cache[arch] = bank
                    exp_info["bucket_bank_sha256"] = digest(args.bucket_bank)
                except Exception as exc:
                    blockers.append(f"{exp_id}: bucket bank validation failed: {exc}")

        if cond == "E5":
            if not (args.noise_atlas and args.noise_atlas.is_file()):
                blockers.append(f"{exp_id}: missing --noise-atlas")
            elif cohort is not None and arch in bank_cache:
                try:
                    if arch == "resnet50" and cfg is not None:
                        if digest(args.noise_atlas) != cfg["dynamic"]["noise_atlas_sha256"]:
                            raise ValueError("Noise atlas SHA-256 differs from recipe dynamic.noise_atlas_sha256")
                    bank = bank_cache[arch]
                    atlas_key = (digest(args.noise_atlas), json_digest(bank))
                    if atlas_key not in atlas_checks:
                        load_atlas_for_bank(args.noise_atlas, args.bucket_bank, bank,
                                            cohort.classes.classes, cohort.manifest.parent / "class_mapping.json")
                        atlas_checks.add(atlas_key)
                    exp_info["noise_atlas_sha256"] = digest(args.noise_atlas)
                except Exception as exc:
                    blockers.append(f"{exp_id}: noise atlas verification failed: {exc}")

        if cfg is not None:
            try:
                res_sha = _verify_resource_report(res_report_path, cfg, arch, exp_id)
                exp_info["resource_report_path"] = str(res_report_path.resolve()) if res_report_path else None
                exp_info["resource_report_sha256"] = res_sha
                if res_report_path is not None:
                    verified["resource_reports"][arch] = {
                        "path": str(res_report_path.resolve()),
                        "sha256": res_sha,
                        "recipe_sha256": exp_info["recipe_sha256"],
                    }
            except Exception as exc:
                blockers.append(str(exc))
                if res_report_path and res_report_path.is_file():
                    verified["resource_reports"][arch] = {
                        "path": str(res_report_path.resolve()), "sha256": digest(res_report_path),
                        "recipe_sha256": exp_info["recipe_sha256"], "approved": False,
                    }

        if arch == "siglip2" and cfg is not None:
            if siglip2_checked is None:
                try:
                    siglip2_checked = _verify_siglip2_assets(
                        cfg,
                        cache_dir=getattr(args, "cache_dir", None),
                        class_split_path=getattr(args, "class_split", None),
                        class_mapping_path=getattr(args, "class_mapping", None),
                        cohort_classes=cohort.classes if cohort is not None else None,
                        cohort_split_sha256=split_sha,
                    )
                    verified["siglip2_assets"] = siglip2_checked
                except Exception as exc:
                    siglip2_checked = {"error": str(exc)}
                    blockers.append(str(exc))
            if "error" not in siglip2_checked:
                exp_info["siglip2_text_cache_fingerprint"] = siglip2_checked["text_cache_fingerprint"]
                exp_info["siglip2_weights_sha256"] = siglip2_checked["weights_sha256"]

        if arch in {"vit", "hiera"}:
            if not (args.annotation_policy and args.annotation_policy.is_file() and args.annotation_policy.read_text(encoding="utf-8-sig").strip()):
                blockers.append(f"{exp_id}: missing or empty --annotation-policy")
            else:
                verified["annotation_policy_sha256"] = digest(args.annotation_policy)

        if args.run_dir and arch in {"vit", "hiera"}:
            trial = int(entry["repeat"]) - 1
            pair_dir = Path(args.run_dir) / ("vit_supcon" if arch == "vit" else "hiera_mae") / "scratch" / f"trial-{trial:03}"
            pair_json = pair_dir / "pair.json"
            if pair_json.is_file() and cohort is not None and cfg is not None:
                pair_data = read_json(pair_json)
                if pair_data.get("dataset") != cohort.identity or pair_data.get("recipe_sha256") != json_digest(cfg):
                    blockers.append(f"{exp_id}: existing paired initialization pair.json disagrees with cohort or recipe")
                exp_info["initial_stage1_sha256"] = pair_data.get("stage1_initial_sha256")

        for stage_spec in entry["stages"]:
            sid = stage_spec["stage_id"]
            if sid == "cache_text":
                continue
            resolved, key = _resolve_approval_entry(approval_map, args.approval_map, _approval_lookup_keys(entry, sid))
            if resolved is None:
                blockers.append(f"{exp_id}:{sid}: missing approval entry in --approval-map")
                continue
            appr_file = live_path(resolved["path"])
            if cfg is not None and early_only(stage_options(cfg, f"{arch}:{sid}")):
                approval = approval_map[key]
                if (approval.get("recipe_sha256") != json_digest(cfg)
                        or approval.get("stage_options_sha256") != json_digest(stage_options(cfg, f"{arch}:{sid}"))
                        or approval.get("checkpoint_policy_sha256") != digest(ROOT / "configs/checkpoint_policy.json")):
                    blockers.append(f"{exp_id}:{sid}: stale stage approval policy binding")
                    continue
                if approval.get("approved") is not True and appr_file.is_file():
                    blockers.append(f"{exp_id}:{sid}: stage approval lacks approved=true")
                    continue
            if not appr_file.is_file():
                blockers.append(f"{exp_id}:{sid}: approval file does not exist: {appr_file}")
                continue
            if commit is None or cohort is None or receipt_sha is None or cfg is None:
                blockers.append(f"{exp_id}:{sid}: cannot verify approval payload without clean commit, cohort, receipt, and recipe")
                continue
            try:
                expected = _expected_stage_approval(
                    entry, sid, cfg=cfg, commit=commit, cohort_identity=cohort.identity,
                    receipt_sha=receipt_sha, resource_report_path=res_report_path,
                    annotation_policy_path=args.annotation_policy,
                )
                validate_approval(appr_file, resolved["sha256"], expected)
                exp_info["approvals"][sid] = {"key": key, "path": str(appr_file), "sha256": resolved["sha256"]}
            except Exception as exc:
                blockers.append(f"{exp_id}:{sid}: approval verification failed: {exc}")

        verified["experiments"][exp_id] = exp_info

    return {
        "passed": not blockers,
        "blockers": blockers,
        "checked_experiments": [e["experiment_id"] for e in entries],
        "verified": verified,
    }


def _run_subprocess(cmd: list[str], label: str) -> float:
    started = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    elapsed = round(time.perf_counter() - started, 3)
    if proc.returncode != 0:
        raise RuntimeError(f"Stage {label} failed (exit={proc.returncode})")
    return elapsed


def _register_final_model(
    entry: dict[str, Any],
    run_dir: Path,
    post_check: dict[str, Any],
    stage_logs: list[dict[str, Any]],
    *,
    recipe_path: Path | None = None,
    recipe_sha256: str | None = None,
    preflight_info: dict[str, Any] | None = None,
) -> Path:
    if not post_check["completed_verified"] or not post_check.get("final_checkpoint"):
        raise RuntimeError(
            f"Refusing to mark {entry['experiment_id']} complete: final checkpoint failed verification: {post_check}"
        )
    exp_dir = experiment_root_dir(entry, run_dir)
    reg_path = exp_dir / "final-model-registry.json"
    exp_pf = (preflight_info or {}).get("verified", {}).get("experiments", {}).get(entry["experiment_id"], {})
    global_pf = (preflight_info or {}).get("verified", {})
    resolved_recipe = str(Path(recipe_path).resolve()) if recipe_path is not None else exp_pf.get("recipe_path")
    resolved_sha = recipe_sha256 or exp_pf.get("recipe_sha256")
    stage_digests = {
        sid: s.get("best_sha256") or s.get("latest_sha256")
        for sid, s in (post_check.get("stages") or {}).items()
        if isinstance(s, dict) and (s.get("best_sha256") or s.get("latest_sha256"))
    }
    write_json(reg_path, {
        "schema": 2,
        "experiment_id": entry["experiment_id"],
        "architecture": entry["architecture"],
        "condition": entry["condition"],
        "repeat": entry["repeat"],
        "shared_initialization_group": entry["shared_initialization_group"],
        "derived_global_seed": entry["seed_policy"]["derived_global_seed"],
        "recipe_path": resolved_recipe,
        "recipe_sha256": resolved_sha,
        "config_path": resolved_recipe,
        "config_sha256": resolved_sha,
        "repository_commit": global_pf.get("repository_commit"),
        "dataset_identity_sha256": global_pf.get("dataset_identity_sha256"),
        "dataset_receipt_sha256": global_pf.get("dataset_receipt_sha256"),
        "class_split_sha256": global_pf.get("class_split_sha256"),
        "relocation_evidence_sha256": global_pf.get("relocation_evidence_sha256"),
        "bucket_bank_sha256": exp_pf.get("bucket_bank_sha256"),
        "noise_atlas_sha256": exp_pf.get("noise_atlas_sha256"),
        "resource_report_sha256": exp_pf.get("resource_report_sha256"),
        "approval_sha256_by_stage": {k: v["sha256"] for k, v in exp_pf.get("approvals", {}).items()},
        "stage_checkpoints": stage_digests,
        "final_checkpoint": post_check["final_checkpoint"],
        "final_checkpoint_sha256": post_check.get("best_sha256") or post_check.get("latest_sha256"),
        "stage_logs": stage_logs,
        "completed_verified": True,
        "stage_selection": {sid: record.get("selection") for sid, record in (post_check.get("stages") or {}).items() if record.get("selection")},
    })
    return reg_path


def _execute_experiment(args, entry: dict[str, Any], *, preflight_info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Unified real execution handler covering ALL 6 finalized architectures."""
    arch = entry["architecture"]
    exp_id = entry["experiment_id"]
    if arch == "resnet50":
        return _execute_resnet50_experiment(args, entry, preflight_info=preflight_info)

    recipes_map = _load_arch_path_map(getattr(args, "recipes_map", None))
    resource_reports_map = _load_arch_path_map(getattr(args, "resource_reports_map", None))
    cfg_path, cfg = _load_architecture_config(entry, recipes_map.get(arch) or args.config or (ROOT / entry["recipe_path"]))
    res_report_path = resource_reports_map.get(arch) or args.resource_report
    cfg_sha = json_digest(cfg)
    pre = inspect_experiment_completion(entry, args.run_dir, config_path=cfg_path)
    if pre["action"] == "error":
        raise RuntimeError(f"Integrity check failed for {exp_id}: {pre}")
    if pre["completed_verified"]:
        reg_path = _register_final_model(
            entry, args.run_dir, pre, [{"stage_id": "resume_check", "action": "skipped_completed_verified"}],
            recipe_path=cfg_path, recipe_sha256=cfg_sha, preflight_info=preflight_info,
        )
        return {"experiment_id": exp_id, "architecture": arch, "action": "skipped_completed_verified",
                "final_model_registry": str(reg_path), "stages": []}

    stage_plan = build_experiment_stage_plan(
        entry,
        run_dir=args.run_dir,
        config_path=cfg_path,
        data_path=args.data,
        receipt_path=args.receipt,
        bucket_bank_path=args.bucket_bank,
        noise_atlas_path=args.noise_atlas,
        resource_report_path=res_report_path,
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
    reg_path = _register_final_model(
        entry, args.run_dir, post, stage_logs,
        recipe_path=cfg_path, recipe_sha256=cfg_sha, preflight_info=preflight_info,
    )
    return {
        "experiment_id": exp_id,
        "architecture": arch,
        "action": "completed_verified",
        "final_model_registry": str(reg_path),
        "stages": stage_logs,
    }


def _execute_resnet50_experiment(args, entry: dict[str, Any], *, preflight_info: dict[str, Any] | None = None) -> dict[str, Any]:
    from check_resnet50_readiness import evaluate_readiness

    recipes_map = _load_arch_path_map(getattr(args, "recipes_map", None))
    resource_reports_map = _load_arch_path_map(getattr(args, "resource_reports_map", None))
    cfg_path = recipes_map.get("resnet50") or args.config or ADAPTIVE_DEFAULT
    res_report_path = resource_reports_map.get("resnet50") or args.resource_report
    readiness = evaluate_readiness(
        config_path=cfg_path,
        data_path=args.data,
        receipt_path=args.receipt,
        bucket_bank_path=args.bucket_bank,
        noise_atlas_path=args.noise_atlas,
        resource_report_path=res_report_path,
        approval_map_path=args.approval_map,
        repeat=args.repeat,
    )
    if not readiness["ready_to_train"]:
        raise RuntimeError(f"ResNet-50 readiness gate blocked {entry['experiment_id']}: {readiness['blockers']}")
    resnet_run_dir = args.run_dir / "resnet50"
    cfg = load_resnet50_config(cfg_path)
    cfg_sha = json_digest(cfg)
    completion = inspect_resnet50_completion(resnet_run_dir, entry["experiment_id"], args.repeat, cfg)
    if completion["action"] == "error":
        raise RuntimeError(f"Run integrity check failed for {entry['experiment_id']}: {completion}")
    if completion["action"] == "skip":
        post = inspect_experiment_completion(entry, args.run_dir, config_path=cfg_path)
        reg_path = _register_final_model(
            entry, args.run_dir, post, [{"stage_id": "resume_check", "action": "skipped_completed_verified"}],
            recipe_path=cfg_path, recipe_sha256=cfg_sha, preflight_info=preflight_info,
        )
        return {"experiment_id": entry["experiment_id"], "architecture": "resnet50",
                "action": "skipped_completed_verified", "epoch": completion["epoch"],
                "final_model_registry": str(reg_path)}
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
    reg_path = _register_final_model(
        entry, args.run_dir, post, [{"stage_id": "train", "elapsed_seconds": elapsed}],
        recipe_path=cfg_path, recipe_sha256=cfg_sha, preflight_info=preflight_info,
    )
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
    parser.add_argument("--recipes-map", type=Path, help="JSON mapping {architecture: resolved_recipe_path}.")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--bucket-bank", type=Path)
    parser.add_argument("--noise-atlas", type=Path)
    parser.add_argument("--resource-report", type=Path)
    parser.add_argument("--resource-reports-map", type=Path, help="JSON mapping {architecture: resource_report_path}.")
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
    recipes_map = _load_arch_path_map(args.recipes_map)
    resource_reports_map = _load_arch_path_map(args.resource_reports_map)
    stage_plans = [
        build_experiment_stage_plan(
            entry,
            run_dir=args.run_dir,
            config_path=recipes_map.get(entry["architecture"]) or args.config,
            data_path=args.data,
            receipt_path=args.receipt,
            bucket_bank_path=args.bucket_bank,
            noise_atlas_path=args.noise_atlas,
            resource_report_path=resource_reports_map.get(entry["architecture"]) or args.resource_report,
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
            results.append(_execute_experiment(args, entry, preflight_info=preflight))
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
