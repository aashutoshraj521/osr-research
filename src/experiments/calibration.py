"""Reusable 11-stage real-data GPU batch-size and DataLoader calibration engine.

Covers all six finalized OSR architectures and their eleven internal training stages
with actual model builders, loss functions, optimizer states, precision modes, and
gradient accumulation schedules. Reuses ``standard_vit.resources``, ``dinov3``,
``convnextv2``, ``resnet50``, ``vit_supcon``, ``hiera_mae``, and ``siglip2`` directly.

Two strictly separated modes:
- ``provisional``: Bounded read-only diagnostic against a separately designated local dataset
  ``known_train`` samples. Always writes ``provisional: true, approved: false``. Refuses to
  read or benchmark ``C:/OSR-Training/``.
- ``final``: Fail-closed gate requiring verified ``dataset.json``, ``dataset-receipt.json``,
  approved ``RD-016`` class manifest, frozen bucket bank, and ``E5`` noise atlas.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
from workspace import live_path
import platform
from statistics import median
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageOps
import psutil
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

from convnextv2.config import load_config as load_convnextv2_config
from convnextv2.data import aligned_mask, unpack_record
from convnextv2.fcmae import patch_grid, patchify, random_mask, transfer_encoder, weighted_reconstruction_terms
from convnextv2.trainer import build_model as build_convnextv2_model
from dinov3.config import load_config as load_dinov3_config
from dinov3.data import DynamicMultiCrop, MultiCrop, make_masks
from dinov3.trainer import build_optimizer as build_dinov3_optimizer, make_model as make_dinov3_model, optimizer_step as dinov3_optimizer_step, precision as dinov3_precision, schedules as dinov3_schedules
from hiera_mae.config import validate_recipe as validate_hiera_mae_recipe
from hiera_mae.data import letterbox_with_validity
from hiera_mae.masking import compute_padding_aware_mae_loss, generate_mask_unit_mask
from hiera_mae.model import build_hiera_mae, transfer_encoder_to_classifier
from models import DinoLinearClassifier, build_dinov3, build_resnet50
from models.dinov3 import PATCH_SIZE as DINOV3_PATCH_SIZE
from models.siglip2 import class_aware_loss
from resnet50.config import load_config as load_resnet50_config
from resnet50.schedule import build_adaptive_plan, validate_batch_schedule
from resnet50.trainer import amp_precision, tail_batchnorm
from siglip2.config import load_config as load_siglip2_config
from siglip2.pretrained import Pretrained, prompt_rows, text_cache
from standard_vit.engine import optimizer_and_scheduler, precision as vit_precision
from standard_vit.repro import initialize_rng, json_digest, seed, write_json
from standard_vit.resources import free_gpu_bytes, runtime as collect_runtime
from timm.optim import param_groups_weight_decay
from vit_supcon.config import validate_recipe as validate_vit_supcon_recipe
from vit_supcon.loss import supcon_loss
from vit_supcon.model import build_stage1_model, build_stage2_probe

from ablation import letterbox

PROVISIONAL_MEASUREMENT = "provisional_local_calibration"
FINAL_MEASUREMENT = "final_real_data_nvme_bucketed_calibration"
DEFAULT_PROVISIONAL_KNOWN_TRAIN_COUNT = 412_594  # Historical provisional report baseline (pre-14 near-dup exclusion).
POST_EXCLUSION_PROVISIONAL_KNOWN_TRAIN_COUNT = 412_580  # Post-BUG-024 + post-14-confirmed-near-dup provisional count.
NVME_WORKER_SWEEP: tuple[int, ...] = (0, 2, 4, 8, 12, 16)
APPROVED_PROVISIONAL_CANDIDATES: dict[str, dict[str, Any]] = {
    "vit:supcon_stage1": {"physical_candidates": (32,), "accumulation": (4,), "effective_batch": (128,), "constraint": "8_classes_x_4_samples_per_batch"},
    "vit:linear_probe": {"physical_candidates": (64, 128), "accumulation": (2, 1), "effective_batch": (128,), "constraint": "frozen_encoder"},
    "hiera:mae_pretrain": {"physical_candidates": (128,), "accumulation": (1,), "effective_batch": (128,), "constraint": "sparse_mae"},
    "hiera:finetune": {"physical_candidates": (64,), "accumulation": (2,), "effective_batch": (128,), "constraint": "end_to_end"},
    "dinov3:ssl": {"physical_candidates": (4, 16), "accumulation": (8, 2), "effective_batch": (32,), "constraint": "compare_b4_vs_b16_for_koleo"},
    "dinov3:gram": {"physical_candidates": (4, 16), "accumulation": (8, 2), "effective_batch": (32,), "constraint": "compare_b4_vs_b16_for_koleo"},
    "dinov3:linear_probe": {"physical_candidates": (16,), "accumulation": (1,), "effective_batch": (16,), "constraint": "no_grad_accum_in_loop"},
    "convnextv2:fcmae_pretrain": {"physical_candidates": (16,), "accumulation": (8,), "effective_batch": (128,), "constraint": "shares_runtime_keys_with_finetune"},
    "convnextv2:finetune": {"physical_candidates": (16,), "accumulation": (8,), "effective_batch": (128,), "constraint": "shares_runtime_keys_with_pretrain"},
    "siglip2:finetune": {"physical_candidates": (32,), "accumulation": (1,), "effective_batch": (32,), "constraint": "frozen_text_cache"},
    "resnet50:train": {"physical_candidates": (32,), "accumulation": (8, 16, 32), "effective_batch": (256, 512, 1024), "constraint": "adaptive_progressive_sgd"},
}
_CANDIDATE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ROOT = _CANDIDATE_ROOT if (_CANDIDATE_ROOT / "configs" / "experiment_registry.json").is_file() else Path.cwd()
RELOCATED_TRAINING_ROOT = Path("C:/OSR-Training")

# All 11 internal training stages across the 6 finalized OSR architectures.
STAGE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "stage_key": "resnet50:train",
        "architecture": "resnet50",
        "stage_id": "train",
        "config_relpath": "configs/resnet50_adaptive.json",
        "stride": 1,
        "min_side": 33,
        "dynamic_supported": True,
        "requires_min_batch": 1,
        "notes": "4-phase adaptive progressive SGD (B=256->512->1024); BatchNorm stats vary with physical b.",
    },
    {
        "stage_key": "vit:supcon_stage1",
        "architecture": "vit",
        "stage_id": "supcon_stage1",
        "config_relpath": "configs/recipes/vit_supcon_pilot.json",
        "stride": 16,
        "min_side": 16,
        "dynamic_supported": True,
        "requires_min_batch": 2,
        "notes": "Two-view canonical SupCon (FP32 loss); 2b x 2b similarity matrix is NOT expanded by accumulation.",
    },
    {
        "stage_key": "vit:linear_probe",
        "architecture": "vit",
        "stage_id": "linear_probe",
        "config_relpath": "configs/recipes/vit_supcon_pilot.json",
        "stride": 16,
        "min_side": 16,
        "dynamic_supported": True,
        "requires_min_batch": 1,
        "notes": "Frozen ViT-B/16 encoder (.eval) + trainable Linear(768, K) head.",
    },
    {
        "stage_key": "hiera:mae_pretrain",
        "architecture": "hiera",
        "stage_id": "mae_pretrain",
        "config_relpath": "configs/recipes/hiera_mae_pilot.json",
        "stride": 32,
        "min_side": 32,
        "dynamic_supported": True,
        "requires_min_batch": 1,
        "notes": "Sparse hierarchical MAE (q_pool=3, mask_ratio=0.60, padding-aware FP32 MSE).",
    },
    {
        "stage_key": "hiera:finetune",
        "architecture": "hiera",
        "stage_id": "finetune",
        "config_relpath": "configs/recipes/hiera_mae_pilot.json",
        "stride": 32,
        "min_side": 32,
        "dynamic_supported": True,
        "requires_min_batch": 1,
        "notes": "Strict MAE encoder transfer + end-to-end fine-tuning.",
    },
    {
        "stage_key": "dinov3:ssl",
        "architecture": "dinov3",
        "stage_id": "ssl",
        "config_relpath": "configs/dinov3.json",
        "stride": 16,
        "min_side": 16,
        "dynamic_supported": True,
        "requires_min_batch": 2,
        "notes": "DINO+iBOT+KoLeo (FP32, 2 global 224 + 4 local 96); KoLeo requires physical b >= 2.",
    },
    {
        "stage_key": "dinov3:gram",
        "architecture": "dinov3",
        "stage_id": "gram",
        "config_relpath": "configs/dinov3.json",
        "stride": 16,
        "min_side": 16,
        "dynamic_supported": True,
        "requires_min_batch": 2,
        "notes": "Gram anchoring (FP32, adds 2 anchor views at 448x448); KoLeo requires physical b >= 2.",
    },
    {
        "stage_key": "dinov3:linear_probe",
        "architecture": "dinov3",
        "stage_id": "linear_probe",
        "config_relpath": "configs/dinov3.json",
        "stride": 16,
        "min_side": 16,
        "dynamic_supported": True,
        "requires_min_batch": 1,
        "notes": "Frozen EMA teacher (retains input-grad graph) + Linear(768, K); current loop has NO accumulation.",
    },
    {
        "stage_key": "convnextv2:fcmae_pretrain",
        "architecture": "convnextv2",
        "stage_id": "fcmae_pretrain",
        "config_relpath": "configs/recipes/convnextv2_pilot.json",
        "stride": 32,
        "min_side": 64,
        "dynamic_supported": True,
        "requires_min_batch": 1,
        "notes": "Foreground-weighted FCMAE (bg_weight=0.0, fg norm); shares runtime keys with convnextv2:finetune.",
    },
    {
        "stage_key": "convnextv2:finetune",
        "architecture": "convnextv2",
        "stage_id": "finetune",
        "config_relpath": "configs/recipes/convnextv2_pilot.json",
        "stride": 32,
        "min_side": 64,
        "dynamic_supported": True,
        "requires_min_batch": 1,
        "notes": "Strict FCMAE encoder transfer + end-to-end fine-tuning; shares runtime keys with fcmae_pretrain.",
    },
    {
        "stage_key": "siglip2:finetune",
        "architecture": "siglip2",
        "stage_id": "finetune",
        "config_relpath": "configs/siglip2.json",
        "stride": 16,
        "min_side": 16,
        "dynamic_supported": True,
        "requires_min_batch": 1,
        "notes": "Pinned pretrained SigLIP 2 vision tower + frozen K-class text cache + class-aware sigmoid BCE.",
    },
)

STAGE_SPEC_BY_KEY: dict[str, dict[str, Any]] = {s["stage_key"]: s for s in STAGE_SPECS}


def load_stage_config(stage_key: str, repo_root: Path = DEFAULT_REPO_ROOT) -> tuple[Path, dict[str, Any]]:
    spec = STAGE_SPEC_BY_KEY[stage_key]
    path = Path(repo_root) / spec["config_relpath"]
    arch = spec["architecture"]
    if arch == "resnet50":
        return path, load_resnet50_config(path)
    if arch == "vit":
        return path, validate_vit_supcon_recipe(path)
    if arch == "hiera":
        return path, validate_hiera_mae_recipe(path)
    if arch == "dinov3":
        return path, load_dinov3_config(path)
    if arch == "convnextv2":
        return path, load_convnextv2_config(path)
    if arch == "siglip2":
        return path, load_siglip2_config(path)
    raise ValueError(f"Unsupported architecture {arch!r}")


def stage_baseline(stage_key: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract canonical baseline (b, a, B, precision, effective_targets) for one stage."""
    if stage_key == "resnet50:train":
        rt = config["runtime"]
        phases = config["batch_schedule"]["phases"]
        targets = tuple(sorted({int(p["effective_batch_size"]) for p in phases}))
        return {
            "micro_batch_size": int(rt["micro_batch_size"]),
            "accumulation": int(rt["accumulation"]),
            "effective_batch_size": int(phases[0]["effective_batch_size"]),
            "effective_targets": targets,
            "precision": str(rt["precision"]),
            "workers": int(rt["workers"]),
            "pin_memory": bool(rt["pin_memory"]),
            "budget_kind": "epochs",
            "budget_value": int(config["training"]["epochs"]),
            "phase_schedule": [dict(p) for p in phases],
        }
    if stage_key == "vit:supcon_stage1":
        sc, s1 = config["sampler"], config["stage1"]
        b = int(sc["classes_per_batch"]) * int(sc["samples_per_class"])
        a = int(s1["accumulation"])
        return {
            "micro_batch_size": b,
            "accumulation": a,
            "effective_batch_size": b * a,
            "effective_targets": (b * a,),
            "precision": str(s1["precision"]),
            "workers": int(s1["workers"]),
            "pin_memory": bool(s1["pin_memory"]),
            "budget_kind": "epochs",
            "budget_value": int(s1["epochs"]),
            "sampler_classes_per_batch": int(sc["classes_per_batch"]),
            "sampler_samples_per_class": int(sc["samples_per_class"]),
        }
    if stage_key == "vit:linear_probe":
        s2 = config["stage2"]
        b, a = int(s2["micro_batch_size"]), int(s2["accumulation"])
        return {
            "micro_batch_size": b,
            "accumulation": a,
            "effective_batch_size": b * a,
            "effective_targets": (b * a,),
            "precision": str(s2["precision"]),
            "workers": int(s2["workers"]),
            "pin_memory": bool(s2["pin_memory"]),
            "budget_kind": "epochs",
            "budget_value": int(s2["epochs"]),
        }
    if stage_key in {"hiera:mae_pretrain", "hiera:finetune"}:
        sec = config["stage1"] if stage_key == "hiera:mae_pretrain" else config["stage2"]
        b, a = int(sec["micro_batch_size"]), int(sec["accumulation"])
        return {
            "micro_batch_size": b,
            "accumulation": a,
            "effective_batch_size": b * a,
            "effective_targets": (b * a,),
            "precision": str(sec["precision"]),
            "workers": int(sec["workers"]),
            "pin_memory": bool(sec["pin_memory"]),
            "budget_kind": "epochs",
            "budget_value": int(sec["epochs"]),
        }
    if stage_key in {"dinov3:ssl", "dinov3:gram"}:
        rt = config["runtime"]
        b, a = int(rt["micro_batch_size"]), int(rt["accumulation"])
        steps = int(config["gram"]["steps"] if stage_key == "dinov3:gram" else config["optimizer"]["steps"])
        return {
            "micro_batch_size": b,
            "accumulation": a,
            "effective_batch_size": b * a,
            "effective_targets": (b * a,),
            "precision": str(rt["precision"]),
            "workers": int(rt["workers"]),
            "pin_memory": bool(rt["pin_memory"]),
            "budget_kind": "steps",
            "budget_value": steps,
        }
    if stage_key == "dinov3:linear_probe":
        lin, rt = config["linear"], config["runtime"]
        b = int(lin["batch_size"])
        return {
            "micro_batch_size": b,
            "accumulation": 1,
            "effective_batch_size": b,
            "effective_targets": (b,),
            "precision": "fp32",
            "workers": int(rt["workers"]),
            "pin_memory": bool(rt["pin_memory"]),
            "budget_kind": "epochs",
            "budget_value": int(lin["epochs"]),
        }
    if stage_key in {"convnextv2:fcmae_pretrain", "convnextv2:finetune"}:
        rt = config["runtime"]
        sec = config["pretrain"] if stage_key == "convnextv2:fcmae_pretrain" else config["finetune"]
        b, a = int(rt["micro_batch_size"]), int(rt["accumulation"])
        return {
            "micro_batch_size": b,
            "accumulation": a,
            "effective_batch_size": b * a,
            "effective_targets": (b * a,),
            "precision": str(rt["precision"]),
            "workers": int(rt["workers"]),
            "pin_memory": bool(rt["pin_memory"]),
            "budget_kind": "steps",
            "budget_value": int(sec["steps"]),
        }
    if stage_key == "siglip2:finetune":
        rt = config["runtime"]
        b, a = int(rt["micro_batch_size"]), int(rt["accumulation"])
        return {
            "micro_batch_size": b,
            "accumulation": a,
            "effective_batch_size": b * a,
            "effective_targets": (b * a,),
            "precision": str(rt["precision"]),
            "workers": int(rt["workers"]),
            "pin_memory": bool(rt["pin_memory"]),
            "budget_kind": "epochs",
            "budget_value": int(config["training"]["epochs"]),
        }
    raise ValueError(f"Unknown stage_key {stage_key!r}")


def candidate_batch_sizes(
    stage_key: str,
    config: Mapping[str, Any],
    *,
    max_candidate: int = 128,
    allow_linear_accumulation: bool = False,
) -> dict[str, Any]:
    """Return feasible ascending powers-of-two candidates augmented with baseline."""
    if max_candidate < 1:
        raise ValueError("max_candidate must be >= 1")
    spec = STAGE_SPEC_BY_KEY[stage_key]
    base = stage_baseline(stage_key, config)
    baseline_b = base["micro_batch_size"]
    targets = base["effective_targets"]
    min_b = int(spec["requires_min_batch"])
    if stage_key == "dinov3:linear_probe" and not allow_linear_accumulation:
        return {
            "candidates": [baseline_b],
            "baseline": baseline_b,
            "effective_targets": list(targets),
            "rejected": {
                "other_values": "Current dinov3/linear.py loop has no gradient accumulation; pass allow_linear_accumulation=True only for exploratory non-approved runs."
            },
        }
    raw = []
    val = 1
    while val <= max_candidate:
        raw.append(val)
        val *= 2
    if baseline_b not in raw and baseline_b <= max(targets):
        raw.append(baseline_b)
    raw = sorted(set(raw))
    candidates: list[int] = []
    rejected: dict[str, str] = {}
    for b in raw:
        if b < min_b:
            rejected[str(b)] = f"below minimum feasible physical batch {min_b} ({spec['stage_key']})"
            continue
        bad_targets = [t for t in targets if t % b != 0]
        if bad_targets:
            rejected[str(b)] = f"does not divide effective target(s) {bad_targets}"
            continue
        candidates.append(b)
    if baseline_b not in candidates:
        raise ValueError(f"Baseline physical batch {baseline_b} failed feasibility for {stage_key}: {rejected}")
    return {
        "candidates": candidates,
        "baseline": baseline_b,
        "effective_targets": list(targets),
        "rejected": rejected,
    }


def validate_shape_for_stage(stage_key: str, hw: tuple[int, int]) -> tuple[int, int]:
    spec = STAGE_SPEC_BY_KEY[stage_key]
    h, w = int(hw[0]), int(hw[1])
    stride = int(spec["stride"])
    min_side = int(spec["min_side"])
    if h < min_side or w < min_side:
        raise ValueError(f"{stage_key} shape {(h, w)} violates min_side={min_side}")
    if stride > 1 and (h % stride or w % stride):
        raise ValueError(f"{stage_key} shape {(h, w)} is not divisible by stride={stride}")
    if stage_key == "hiera:mae_pretrain" and (h // 32) * (w // 32) < 2:
        raise ValueError(f"{stage_key} requires >= 2 mask units, got {(h, w)}")
    return (h, w)


def accumulation_for(stage_key: str, config: Mapping[str, Any], physical_b: int) -> dict[str, Any]:
    base = stage_baseline(stage_key, config)
    targets = base["effective_targets"]
    if any(t % physical_b != 0 for t in targets):
        raise ValueError(f"{stage_key}: physical batch {physical_b} does not divide {targets}")
    if stage_key == "resnet50:train":
        phase_accums = [int(t) // physical_b for t in targets]
        return {"primary_accumulation": int(base["effective_batch_size"]) // physical_b, "phase_accumulations": dict(zip([str(t) for t in targets], phase_accums))}
    return {"primary_accumulation": int(base["effective_batch_size"]) // physical_b, "phase_accumulations": {str(base["effective_batch_size"]): int(base["effective_batch_size"]) // physical_b}}


def review_flags_for(stage_key: str, candidate_b: int, baseline_b: int, *, provisional: bool) -> list[str]:
    flags: list[str] = []
    if provisional:
        flags.append("provisional_not_for_approval")
    if stage_key == "resnet50:train" and candidate_b != baseline_b:
        flags.append("batchnorm_statistics_change_with_physical_b")
    if stage_key == "vit:supcon_stage1" and candidate_b != baseline_b:
        flags.append("supcon_2b_x_2b_similarity_matrix_and_grouping_change_requires_objective_review")
    if stage_key in {"dinov3:ssl", "dinov3:gram"}:
        flags.append("koleo_compare_b4_vs_b16_required_before_final_approval")
        if candidate_b != baseline_b:
            flags.append("koleo_nearest_neighbor_distribution_varies_with_physical_b")
    if stage_key == "dinov3:linear_probe" and candidate_b != baseline_b:
        flags.append("dinov3_linear_loop_requires_accumulation_integration_or_effective_batch_change")
    if stage_key in {"convnextv2:fcmae_pretrain", "convnextv2:finetune"}:
        flags.append("convnextv2_shares_runtime_keys_between_pretrain_and_finetune")
    return flags


def select_candidate(
    rows: Sequence[Mapping[str, Any]],
    *,
    baseline_b: int,
    stage_key: str,
    provisional: bool = True,
    min_headroom: float = 0.15,
    target_headroom: float = 0.20,
    tie_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Select smallest stable candidate within 5% of peak throughput preserving >=15% headroom."""
    eligible = [
        r for r in rows
        if r.get("status") == "ok"
        and r.get("finite_loss") is True
        and r.get("finite_grads") is True
        and int(r.get("amp_overflows", 0)) == 0
        and isinstance(r.get("images_per_second"), (int, float))
        and math.isfinite(r["images_per_second"])
        and r["images_per_second"] > 0
        and (
            r.get("headroom_fraction_total") is None
            or (
                r["headroom_fraction_total"] >= min_headroom
                and (r.get("remaining_vram_bytes") is None or r["remaining_vram_bytes"] > 0)
            )
        )
    ]
    baseline_row = next((r for r in rows if r.get("micro_batch_size") == baseline_b and r.get("status") == "ok"), None)
    if not eligible:
        return {
            "selected_micro_batch_size": None,
            "selected_accumulation": None,
            "selected_images_per_second": None,
            "baseline_micro_batch_size": baseline_b,
            "baseline_images_per_second": baseline_row["images_per_second"] if baseline_row else None,
            "speedup_vs_baseline_pct": None,
            "headroom_band": "none_eligible",
            "reason": "No stable candidate satisfied finiteness, zero overflow, and VRAM headroom constraints.",
            "review_flags": review_flags_for(stage_key, baseline_b, baseline_b, provisional=provisional),
        }
    best_row = max(eligible, key=lambda r: r["images_per_second"])
    threshold = best_row["images_per_second"] * (1.0 - tie_tolerance)
    near_best = [r for r in eligible if r["images_per_second"] >= threshold]
    chosen = min(near_best, key=lambda r: r["micro_batch_size"])
    base_tps = baseline_row["images_per_second"] if baseline_row else None
    speedup_pct = ((chosen["images_per_second"] / base_tps) - 1.0) * 100.0 if base_tps else None
    hr = chosen.get("headroom_fraction_total")
    if hr is None:
        band = "cpu_unbounded"
    elif hr >= target_headroom:
        band = "above_20pct_headroom"
    else:
        band = "within_15_to_20pct_headroom"
    return {
        "selected_micro_batch_size": int(chosen["micro_batch_size"]),
        "selected_accumulation": int(chosen["accumulation"]),
        "selected_effective_batch_size": int(chosen["effective_batch_size"]),
        "selected_images_per_second": float(chosen["images_per_second"]),
        "selected_peak_reserved_bytes": chosen.get("peak_reserved_bytes"),
        "selected_headroom_fraction_total": hr,
        "headroom_band": band,
        "fastest_eligible_micro_batch_size": int(best_row["micro_batch_size"]),
        "fastest_eligible_images_per_second": float(best_row["images_per_second"]),
        "baseline_micro_batch_size": baseline_b,
        "baseline_images_per_second": float(base_tps) if base_tps is not None else None,
        "speedup_vs_baseline_pct": float(speedup_pct) if speedup_pct is not None else None,
        "preferred_smaller_within_5pct": chosen["micro_batch_size"] < best_row["micro_batch_size"],
        "review_flags": review_flags_for(stage_key, int(chosen["micro_batch_size"]), baseline_b, provisional=provisional),
    }


def _assert_not_relocated_root(dataset_root: Path) -> None:
    resolved = live_path(dataset_root)
    reloc = RELOCATED_TRAINING_ROOT.resolve()
    if resolved == reloc or reloc in resolved.parents:
        raise ValueError(
            f"Refusing provisional access under relocated C: root {reloc}; "
            "wait for Codex migration verification to pass and use --mode final."
        )


def validate_final_gate(
    *,
    dataset_json: Path | None,
    dataset_receipt: Path | None,
    class_manifest: Path | None,
    bucket_bank: Path | None,
    noise_atlas: Path | None,
) -> dict[str, str]:
    """Fail-closed gate verifying every artifact required for final calibration."""
    missing: list[str] = []
    digests: dict[str, str] = {}
    for label, path in (
        ("dataset_json", dataset_json),
        ("dataset_receipt", dataset_receipt),
        ("class_manifest", class_manifest),
        ("bucket_bank", bucket_bank),
        ("noise_atlas", noise_atlas),
    ):
        if path is None or not live_path(path).is_file():
            missing.append(label)
            continue
        p = Path(path)
        with p.open("rb") as fh:
            sha = hashlib.file_digest(fh, "sha256").hexdigest()
        digests[label] = sha
    if missing:
        raise ValueError(f"Final calibration gate blocked; missing required inputs: {missing}")
    manifest = json.loads(Path(class_manifest).read_text(encoding="utf-8"))
    if manifest.get("approved") is not True:
        raise ValueError(
            f"Final calibration gate blocked; class manifest {class_manifest} is not approved (approved={manifest.get('approved')!r})."
        )
    receipt = json.loads(Path(dataset_receipt).read_text(encoding="utf-8-sig"))
    if receipt.get("status") in {"verified", "PASS", "complete_verified"} or receipt.get("verified") is True:
        digests["receipt_kind"] = "dataset_receipt_verified"
    elif receipt.get("kind") == "osr_verified_dataset_relocation_v1":
        import yaml
        from experiments.relocation import validate_relocation_evidence

        ds_path = live_path(dataset_json)
        ds_spec = json.loads(ds_path.read_text(encoding="utf-8-sig"))
        prod_cfg_path = live_path(ds_path.parent / ds_spec["production_config"])
        bbox_root = live_path(ds_path.parent / ds_spec["bbox_root"])
        fg_root = live_path(ds_path.parent / ds_spec["foreground_root"])
        production = yaml.safe_load(prod_cfg_path.read_text(encoding="utf-8-sig"))
        repro_manifest = json.loads((fg_root / "reports" / "REPRODUCIBILITY_MANIFEST.json").read_text(encoding="utf-8-sig"))
        integrity_report = fg_root / "reports" / "DATASET_INTEGRITY_REPORT.md"
        rel_info = validate_relocation_evidence(
            dataset_receipt,
            trusted_sha256=digests["dataset_receipt"],
            production_config_path=prod_cfg_path,
            production=production,
            bbox_root=bbox_root,
            foreground_root=fg_root,
            repro_manifest=repro_manifest,
            integrity_report_path=integrity_report,
            deep=False,
        )
        digests["receipt_kind"] = "relocation_receipt_verified_full_validate_training_data_pending"
        digests["relocation_snapshot_sha256"] = rel_info["snapshot_sha256"]
        digests["relocation_deep_verified_on_receipt"] = str(bool(receipt.get("deep_verified"))).lower()
    else:
        raise ValueError(f"Final calibration gate blocked; dataset receipt lacks verified status: {dataset_receipt}")
    bank = json.loads(Path(bucket_bank).read_text(encoding="utf-8"))
    if not isinstance(bank.get("buckets"), list) or not bank["buckets"]:
        raise ValueError(f"Final calibration gate blocked; bucket bank lacks non-empty buckets: {bucket_bank}")
    return digests


def validate_for_production_approval(report: Mapping[str, Any]) -> None:
    """Strictly reject provisional, unapproved, or incomplete reports for production approval."""
    if not isinstance(report, Mapping):
        raise ValueError("Calibration report must be a mapping")
    if report.get("provisional") is True:
        raise ValueError("Provisional calibration reports cannot satisfy production resource approval")
    if report.get("measurement") != FINAL_MEASUREMENT:
        raise ValueError(f"Production approval requires measurement={FINAL_MEASUREMENT!r}, got {report.get('measurement')!r}")
    if report.get("approved") is not True:
        raise ValueError("Calibration report lacks researcher approved=true")
    stages = report.get("stages")
    if not isinstance(stages, Mapping):
        raise ValueError("Calibration report missing stages map")
    expected = {s["stage_key"] for s in STAGE_SPECS}
    absent = sorted(expected - set(stages.keys()))
    if absent:
        raise ValueError(f"Calibration report missing required stages: {absent}")
    for key in sorted(expected):
        entry = stages[key]
        sel = entry.get("selection", {})
        if sel.get("selected_micro_batch_size") is None:
            raise ValueError(f"Stage {key} has no eligible selected micro-batch")
        if sel.get("headroom_band") not in {"above_20pct_headroom", "within_15_to_20pct_headroom"}:
            raise ValueError(f"Stage {key} lacks safe CUDA VRAM headroom ({sel.get('headroom_band')!r})")


def estimate_training_durations(
    stage_summaries: Mapping[str, Mapping[str, Any]],
    *,
    known_train_count: int = DEFAULT_PROVISIONAL_KNOWN_TRAIN_COUNT,
    conditions_per_arch: int = 5,
    provisional: bool = True,
) -> dict[str, Any]:
    """Estimate single-run configured budget and epoch-scaled training durations from measured TPS."""
    rows: dict[str, Any] = {}
    arch_configured_hours: dict[str, float] = defaultdict(float)
    total_configured_single_hours = 0.0
    for spec in STAGE_SPECS:
        key = spec["stage_key"]
        entry = stage_summaries.get(key)
        if not entry:
            rows[key] = {"status": "unmeasured"}
            continue
        sel = entry.get("selection", {})
        tps = sel.get("selected_images_per_second") or sel.get("baseline_images_per_second")
        base_tps = sel.get("baseline_images_per_second")
        budget = entry.get("baseline", {})
        b_kind = budget.get("budget_kind")
        b_val = int(budget.get("budget_value", 0))
        eff_b = int(budget.get("effective_batch_size", 1))
        if not tps or tps <= 0:
            rows[key] = {"status": "no_throughput"}
            continue
        exposures = (known_train_count * b_val) if b_kind == "epochs" else (b_val * eff_b)
        sel_sec = exposures / tps
        base_sec = (exposures / base_tps) if (base_tps and base_tps > 0) else None
        rows[key] = {
            "status": "estimated",
            "provisional": provisional,
            "budget_kind": b_kind,
            "budget_value": b_val,
            "configured_exposures": exposures,
            "basis_known_train_count": known_train_count if b_kind == "epochs" else None,
            "selected_images_per_second": float(tps),
            "baseline_images_per_second": float(base_tps) if base_tps else None,
            "selected_single_condition_hours": sel_sec / 3600.0,
            "baseline_single_condition_hours": (base_sec / 3600.0) if base_sec is not None else None,
            "selected_5_conditions_hours": (sel_sec * conditions_per_arch) / 3600.0,
            "note": (
                "Pilot step count (not full ImageNet epoch budget)."
                if b_kind == "steps" else "Full configured epoch count scaled to post-BUG-024 provisional known_train."
            ),
        }
        arch_configured_hours[spec["architecture"]] += sel_sec / 3600.0
        total_configured_single_hours += sel_sec / 3600.0
    return {
        "provisional": provisional,
        "basis_known_train_count": known_train_count,
        "conditions_per_architecture": conditions_per_arch,
        "note": "Training compute time only (excludes validation, checkpoint I/O, OSR feature export, and storage variance).",
        "stages": rows,
        "single_condition_hours_by_architecture": {k: round(v, 3) for k, v in sorted(arch_configured_hours.items())},
        "total_30_runs_configured_budget_hours": round(total_configured_single_hours * conditions_per_arch, 2),
    }


def _sample_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        line = out.splitlines()[0]
        parts = [float(x.strip()) for x in line.split(",")]
        return {
            "total_mib": parts[0],
            "used_mib": parts[1],
            "free_mib": parts[2],
            "gpu_util_pct": parts[3],
            "mem_util_pct": parts[4],
            "power_w": parts[5],
        }
    except Exception as exc:
        return {"error": str(exc)}


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def load_provisional_d_samples(
    dataset_root: Path,
    class_manifest: Path,
    *,
    num_classes: int = 32,
    samples_per_class: int = 4,
) -> dict[str, Any]:
    """Read a bounded active known_train slice sequentially into RAM (read-only, zero recursion)."""
    import pyarrow.parquet as pq

    _assert_not_relocated_root(dataset_root)
    dataset_root = live_path(dataset_root)
    fg_root = dataset_root / "ImageNet-Instance-Foreground"
    bb_root = dataset_root / "ImageNet-BBox"
    cand = json.loads(Path(class_manifest).read_text(encoding="utf-8"))
    known_wnids = list(cand["known_train"])
    class_to_idx = {w: i for i, w in enumerate(known_wnids)}
    known_set = set(known_wnids)

    # Sequential read of splits/train.csv to select balanced distinct classes & sources.
    train_csv = fg_root / "splits" / "train.csv"
    selected_by_wnid: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_sources: set[str] = set()
    target_total = num_classes * samples_per_class
    chosen_wnids: list[str] = []
    with train_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            wnid = row["wnid"]
            if wnid not in known_set:
                continue
            if wnid not in selected_by_wnid:
                if len(chosen_wnids) >= num_classes:
                    continue
                chosen_wnids.append(wnid)
            if len(selected_by_wnid[wnid]) >= samples_per_class:
                continue
            iid = row["instance_id"]
            sid = iid.split("__box_", 1)[0]
            if sid in seen_sources:
                continue
            seen_sources.add(sid)
            selected_by_wnid[wnid].append({"instance_id": iid, "source_id": sid, "wnid": wnid, "fg_rel": row["image"]})
            if len(chosen_wnids) == num_classes and all(len(selected_by_wnid[w]) == samples_per_class for w in chosen_wnids):
                break

    if len(chosen_wnids) < num_classes or sum(len(selected_by_wnid[w]) for w in chosen_wnids) < target_total:
        raise ValueError(f"Could not collect {num_classes}x{samples_per_class} distinct known_train samples from {train_csv}")

    # Interleave round-robin across classes so any slice length >= 2 contains distinct classes.
    ordered_meta: list[dict[str, str]] = []
    for slot in range(samples_per_class):
        for w in chosen_wnids:
            ordered_meta.append(selected_by_wnid[w][slot])
    target_ids = {m["instance_id"] for m in ordered_meta}

    # Bounded single-pass Parquet lookup stopping as soon as all target_ids are found.
    meta_path = fg_root / "annotations" / "metadata.parquet"
    cols = [
        "instance_id", "source_image_id", "wnid", "final_image_path",
        "mask_packed", "mask_height", "mask_width", "mask_bit_order",
        "mask_encoding_version", "mask_packed_sha256", "foreground_pixel_count",
        "crop_x0", "crop_y0", "crop_w", "crop_h", "pad_left", "pad_top",
        "orig_width", "orig_height", "storage_layout", "stored_height", "stored_width",
    ]
    records: dict[str, dict[str, Any]] = {}
    with pq.ParquetFile(meta_path) as pf:
        available = [c for c in cols if c in pf.schema_arrow.names]
        for rg in range(pf.num_row_groups):
            if len(records) == len(target_ids):
                break
            ids_col = pf.read_row_group(rg, columns=["instance_id"]).column("instance_id").to_pylist()
            hits = [i for i, iid in enumerate(ids_col) if iid in target_ids]
            if not hits:
                continue
            tbl = pf.read_row_group(rg, columns=available).take(hits)
            for rec in tbl.to_pylist():
                records[rec["instance_id"]] = rec
    if len(records) != len(target_ids):
        raise ValueError(f"Missing Parquet metadata for {len(target_ids) - len(records)} sampled instances")

    items: list[dict[str, Any]] = []
    for m in ordered_meta:
        rec = records[m["instance_id"]]
        fg_path = fg_root / rec["final_image_path"]
        # ImageNet-BBox original JPEG path mirrors train/<wnid>/<source_id>.JPEG
        orig_path = bb_root / "images" / "train" / rec["wnid"] / f"{rec['source_image_id']}.JPEG"
        if not orig_path.is_file():
            alt = bb_root / "images" / "train" / rec["wnid"] / f"{rec['source_image_id']}.jpg"
            if alt.is_file():
                orig_path = alt
            else:
                raise FileNotFoundError(f"Original ImageNet-BBox JPEG missing for {rec['instance_id']}: {orig_path}")
        with Image.open(orig_path) as im:
            orig_rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        with Image.open(fg_path) as im:
            fg_rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        mask_native = unpack_record(rec)
        # Reconstruct full-frame foreground bool mask on original canvas for FCMAE/Hiera diagnostics.
        oh, ow = int(rec["orig_height"]), int(rec["orig_width"])
        if mask_native.shape == (oh, ow):
            full_mask = mask_native.astype(bool)
        else:
            full_mask = np.zeros((oh, ow), dtype=bool)
            x0, y0 = int(rec["crop_x0"]), int(rec["crop_y0"])
            mh, mw = mask_native.shape
            y1, x1 = min(oh, y0 + mh), min(ow, x0 + mw)
            full_mask[y0:y1, x0:x1] = mask_native[: y1 - y0, : x1 - x0].astype(bool)
        items.append({
            "instance_id": rec["instance_id"],
            "source_id": rec["source_image_id"],
            "wnid": rec["wnid"],
            "label": class_to_idx[rec["wnid"]],
            "orig_path": str(orig_path),
            "fg_path": str(fg_path),
            "orig_rgb": orig_rgb,
            "fg_rgb": fg_rgb,
            "full_mask": full_mask,
            "orig_hw": (orig_rgb.shape[0], orig_rgb.shape[1]),
        })
    return {
        "dataset_root": str(dataset_root),
        "class_manifest": str(class_manifest),
        "class_manifest_approved": bool(cand.get("approved")),
        "known_classes_count": len(known_wnids),
        "known_wnids": known_wnids,
        "sampled_classes": num_classes,
        "samples_per_class": samples_per_class,
        "items": items,
    }


class _PathLetterboxDataset(Dataset):
    """Top-level picklable Dataset for Windows DataLoader spawn benchmarking."""

    def __init__(self, paths: Sequence[str], labels: Sequence[int], hw: tuple[int, int] = (224, 224)):
        self.paths = list(paths)
        self.labels = list(labels)
        self.hw = (int(hw[1]), int(hw[0]))  # letterbox takes (W, H)
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        with Image.open(self.paths[idx]) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        fitted = letterbox(rgb, self.hw, resample=Image.Resampling.BICUBIC)
        tensor = torch.from_numpy(fitted).permute(2, 0, 1).to(torch.float32).div_(255.0)
        tensor = (tensor - self.mean) / self.std
        return {"image": tensor, "label": self.labels[idx]}


def benchmark_dataloader(
    items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 32,
    worker_counts: Sequence[int] = (0, 2, 4),
    pin_options: Sequence[bool] = (False, True),
    persistent_options: Sequence[bool] = (False, True),
    prefetch_options: Sequence[int] = (2, 4),
    non_blocking_options: Sequence[bool] = (True,),
    hw: tuple[int, int] = (224, 224),
    max_batches: int = 4,
    compact_sweep: bool = False,
) -> list[dict[str, Any]]:
    """Sweep DataLoader knobs on real on-disk known_train images (Windows spawn-safe)."""
    ds = _PathLetterboxDataset([it["orig_path"] for it in items], [it["label"] for it in items], hw=hw)
    results: list[dict[str, Any]] = []
    proc = psutil.Process()
    combos: list[tuple[int, bool, bool, int | None, bool]] = []
    if compact_sweep:
        # Always sweep every requested worker count with optimal persistent+pinned settings,
        # plus targeted pin_memory=False and persistent_workers=False ablations at nw=4.
        for nw in [int(x) for x in worker_counts]:
            if nw == 0:
                combos.append((0, False, False, None, False))
                combos.append((0, True, False, None, True))
            else:
                for pf in prefetch_options:
                    combos.append((nw, True, True, int(pf), True))
                if nw == 4:
                    combos.append((4, False, True, int(prefetch_options[-1]), True))
                    combos.append((4, True, False, int(prefetch_options[0]), True))
    else:
        for nw in [int(x) for x in worker_counts]:
            p_opts = (False,) if nw == 0 else persistent_options
            pf_opts = (None,) if nw == 0 else prefetch_options
            for pin in pin_options:
                for persist in p_opts:
                    for pf in pf_opts:
                        for nb in non_blocking_options:
                            combos.append((nw, bool(pin), bool(persist), int(pf) if pf is not None else None, bool(nb)))
    for nw, pin, persist, pf, nb in combos:
        kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "shuffle": False,
            "num_workers": nw,
            "pin_memory": bool(pin),
            "drop_last": False,
        }
        if nw > 0:
            kwargs["persistent_workers"] = bool(persist)
            kwargs["prefetch_factor"] = int(pf)
        row: dict[str, Any] = {
            "num_workers": nw,
            "pin_memory": bool(pin),
            "persistent_workers": bool(persist),
            "prefetch_factor": int(pf) if pf is not None else None,
            "non_blocking": bool(nb),
            "batch_size": batch_size,
            "hw": list(hw),
        }
        try:
            loader = DataLoader(ds, **kwargs)
            psutil.cpu_percent(interval=None)
            t_all0 = time.perf_counter()
            wait_times: list[float] = []
            h2d_times: list[float] = []
            seen = 0
            it = iter(loader)
            for _ in range(max_batches):
                t_w0 = time.perf_counter()
                try:
                    batch = next(it)
                except StopIteration:
                    break
                wait_times.append(time.perf_counter() - t_w0)
                t_h0 = time.perf_counter()
                img = batch["image"].to(device, non_blocking=bool(nb))
                _lbl = batch["label"].to(device, non_blocking=bool(nb))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                h2d_times.append(time.perf_counter() - t_h0)
                seen += int(img.shape[0])
                del img, _lbl, batch
            total_s = max(time.perf_counter() - t_all0, 1e-12)
            cpu_pct = psutil.cpu_percent(interval=None)
            row.update(
                status="ok",
                samples=seen,
                batches=len(wait_times),
                total_seconds=total_s,
                images_per_second=seen / total_s,
                cold_first_batch_wait_seconds=wait_times[0] if wait_times else None,
                steady_median_wait_seconds=median(wait_times[1:]) if len(wait_times) > 1 else (wait_times[0] if wait_times else None),
                median_h2d_transfer_seconds=median(h2d_times) if h2d_times else None,
                cpu_percent=cpu_pct,
                host_rss_bytes=int(proc.memory_info().rss),
            )
            del it, loader
        except Exception as exc:
            row.update(status="error", error_message=f"{type(exc).__name__}: {exc}")
        print(
            f"[dl] nw={nw} pin={pin} persist={persist} pf={pf} status={row['status']} "
            f"tps={row.get('images_per_second')} wait_ms={None if row.get('steady_median_wait_seconds') is None else round(row['steady_median_wait_seconds']*1000, 2)}",
            flush=True,
        )
        results.append(row)
    return results


def _prep_image_tensor(rgb: np.ndarray, hw: tuple[int, int], mean: Sequence[float], std: Sequence[float], resampling: str = "bicubic") -> torch.Tensor:
    mode = {"bicubic": Image.Resampling.BICUBIC, "bilinear": Image.Resampling.BILINEAR}[resampling]
    fitted = letterbox(rgb, (int(hw[1]), int(hw[0])), resample=mode)
    t = torch.from_numpy(fitted).permute(2, 0, 1).to(torch.float32).div_(255.0)
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (t - m) / s


def _build_stage_microbatch(
    stage_key: str,
    config: Mapping[str, Any],
    items: Sequence[Mapping[str, Any]],
    *,
    physical_b: int,
    hw: tuple[int, int],
    step_idx: int,
    cache: dict[str, Any],
) -> dict[str, Any]:
    """Build one real-data CPU microbatch tensor dict reusing production transforms/masks."""
    n = len(items)
    if stage_key == "vit:supcon_stage1":
        # Pick balanced class x sample slice when physical_b == 32 (8x4 baseline) or round-robin otherwise.
        key = f"supcon_pool_{hw[0]}x{hw[1]}"
        if key not in cache:
            imgs = [_prep_image_tensor(it["orig_rgb"], hw, config["mean"], config["std"], config["resampling"]) for it in items]
            cache[key] = imgs
        imgs = cache[key]
        if physical_b == 32:
            # Explicit 8 classes x 4 samples (matching baseline recipe).
            by_cls: dict[int, list[int]] = defaultdict(list)
            for i, it in enumerate(items):
                by_cls[it["label"]].append(i)
            chosen_cls = sorted(by_cls)[:8]
            idxs = [by_cls[c][s] for c in chosen_cls for s in range(4)]
        else:
            start = (step_idx * physical_b) % n
            idxs = [(start + j) % n for j in range(physical_b)]
        v1 = torch.stack([imgs[i] for i in idxs])
        v2 = torch.stack([torch.flip(imgs[i], dims=[-1]) if (j + step_idx) % 2 else imgs[i] for j, i in enumerate(idxs)])
        lbl = torch.tensor([items[i]["label"] for i in idxs], dtype=torch.long)
        return {"view1": v1, "view2": v2, "label": lbl, "distinct_classes": int(lbl.unique().numel())}

    if stage_key in {"dinov3:ssl", "dinov3:gram"}:
        gram = stage_key == "dinov3:gram"
        key = f"dino_pool_{'g' if gram else 's'}_{hw[0]}x{hw[1]}"
        if key not in cache:
            crops_cfg = dict(config["crops"])
            anchor_sz = int(config["gram"]["crop_size"]) if gram else None
            if hw[0] != hw[1]:
                dmc = DynamicMultiCrop(crops_cfg, anchor_size=anchor_sz, nearly_empty=float(config["runtime"]["nearly_empty_fraction"]))
                rendered = []
                for idx, it in enumerate(items[: min(len(items), 32)]):
                    fitted, valid, fg_out = letterbox_with_validity(it["orig_rgb"], (hw[1], hw[0]), resample=Image.Resampling.BICUBIC, fg_mask=it["full_mask"])
                    rendered.append(dmc(fitted, valid, fg_out, seed("cal_dino", source=it["source_id"], instance=it["instance_id"], run="cal", epoch=0, stream=str(idx))))
            else:
                crops_cfg["global_size"] = int(hw[0])
                mc = MultiCrop(crops_cfg, anchor_size=anchor_sz, nearly_empty=float(config["runtime"]["nearly_empty_fraction"]))
                rendered = []
                for idx, it in enumerate(items[: min(len(items), 32)]):
                    pil = Image.fromarray(it["orig_rgb"], mode="RGB")
                    rendered.append(mc(pil, it["full_mask"], seed("cal_dino", source=it["source_id"], instance=it["instance_id"], run="cal", epoch=0, stream=str(idx))))
            cache[key] = rendered
        pool = cache[key]
        start = (step_idx * physical_b) % len(pool)
        picks = [pool[(start + j) % len(pool)] for j in range(physical_b)]
        g = torch.stack([p["global"] for p in picks]).transpose(0, 1).contiguous()
        loc = torch.stack([p["local"] for p in picks]).transpose(0, 1).contiguous()
        anc = torch.stack([p["anchor"] for p in picks]).transpose(0, 1).contiguous() if gram else None
        grid = (hw[0] // DINOV3_PATCH_SIZE, hw[1] // DINOV3_PATCH_SIZE)
        lc = config["loss"]
        masks = make_masks(g.shape[0] * g.shape[1], grid, lc["mask_probability"], lc["mask_ratio"], seed("dinov3_mask", run="cal", epoch=0, stream=str(step_idx)))
        return {"global": g, "local": loc, "anchor": anc, "masks": masks}

    if stage_key == "hiera:mae_pretrain":
        key = f"hiera_mae_{hw[0]}x{hw[1]}"
        if key not in cache:
            mean_t = torch.tensor(config["mean"], dtype=torch.float32).view(3, 1, 1)
            std_t = torch.tensor(config["std"], dtype=torch.float32).view(3, 1, 1)
            num_units = (hw[0] // int(config["mask_unit_pixels"])) * (hw[1] // int(config["mask_unit_pixels"]))
            rows = []
            for it in items:
                fitted, valid, fg_out = letterbox_with_validity(it["orig_rgb"], (hw[1], hw[0]), resample=Image.Resampling.BICUBIC, fg_mask=it["full_mask"])
                img = (torch.from_numpy(fitted).permute(2, 0, 1).float().div_(255.0) - mean_t) / std_t
                km = generate_mask_unit_mask(num_units=num_units, mask_ratio=float(config["mask_ratio"]), source_id=it["source_id"], instance_id=it["instance_id"], run="cal", epoch=1)
                rows.append((img, torch.from_numpy(valid), km, torch.from_numpy(fg_out)))
            cache[key] = rows
        pool = cache[key]
        start = (step_idx * physical_b) % n
        picks = [pool[(start + j) % n] for j in range(physical_b)]
        return {
            "image": torch.stack([p[0] for p in picks]),
            "valid_mask": torch.stack([p[1] for p in picks]),
            "keep_mask": torch.stack([p[2] for p in picks]),
            "fg_mask": torch.stack([p[3] for p in picks]),
        }

    if stage_key == "convnextv2:fcmae_pretrain":
        key = f"cnx_mae_{hw[0]}x{hw[1]}"
        if key not in cache:
            inp = config["input"]
            mean_t = torch.tensor(inp["mean"], dtype=torch.float32).view(3, 1, 1)
            std_t = torch.tensor(inp["std"], dtype=torch.float32).view(3, 1, 1)
            rows = []
            for it in items:
                fitted, valid, fg_out = letterbox_with_validity(it["orig_rgb"], (hw[1], hw[0]), resample=Image.Resampling.BICUBIC, fg_mask=it["full_mask"])
                img = (torch.from_numpy(fitted).permute(2, 0, 1).float().div_(255.0) - mean_t) / std_t
                # Ensure every calibration sample has at least 1 foreground pixel inside fitted canvas.
                v_t = torch.from_numpy(valid).unsqueeze(0)
                fg_t = torch.from_numpy(fg_out).unsqueeze(0)
                if not fg_t.any():
                    fg_t = v_t.clone()
                rows.append((img, v_t, fg_t, it["source_id"], it["instance_id"]))
            cache[key] = rows
        pool = cache[key]
        start = (step_idx * physical_b) % n
        picks = [pool[(start + j) % n] for j in range(physical_b)]
        valid = torch.stack([p[1] for p in picks])
        gh, gw = patch_grid(*hw)
        eligible = patchify(valid).any(-1).reshape(physical_b, gh, gw)
        hidden = torch.cat([
            random_mask(eligible[i:i + 1], float(config["fcmae"]["mask_ratio"]), generator=torch.Generator().manual_seed(seed("convnextv2_mask", source=picks[i][3], instance=picks[i][4], epoch=0, stream="cal")))
            for i in range(physical_b)
        ])
        return {
            "image": torch.stack([p[0] for p in picks]),
            "valid": valid,
            "foreground_mask": torch.stack([p[2] for p in picks]),
            "hidden": hidden,
        }

    # Standard supervised / linear / SigLIP 2 image+label batch.
    if stage_key == "siglip2:finetune":
        mean, std, resamp = config["input"]["mean"], config["input"]["std"], config["input"]["resampling"]
    elif stage_key in {"resnet50:train", "convnextv2:finetune"}:
        mean, std, resamp = config["input"]["mean"], config["input"]["std"], config["input"]["resampling"]
    elif stage_key == "dinov3:linear_probe":
        mean, std, resamp = config["crops"]["mean"], config["crops"]["std"], config["linear"]["resampling"]
    else:
        mean, std, resamp = config["mean"], config["std"], config["resampling"]
    key = f"img_{stage_key}_{hw[0]}x{hw[1]}"
    if key not in cache:
        cache[key] = [_prep_image_tensor(it["orig_rgb"], hw, mean, std, resamp) for it in items]
    pool = cache[key]
    start = (step_idx * physical_b) % n
    idxs = [(start + j) % n for j in range(physical_b)]
    return {"image": torch.stack([pool[i] for i in idxs]), "label": torch.tensor([items[i]["label"] for i in idxs], dtype=torch.long)}


def prepare_siglip2_text_cache(
    config: Mapping[str, Any],
    *,
    class_mapping_path: Path,
    known_wnids: Sequence[str],
    cache_dir: Path,
) -> dict[str, Any]:
    """Load verified offline SigLIP 2 weights and compute/reuse real K-class frozen text cache."""
    pt = Pretrained(dict(config), download=False)
    native = pt.load()
    mapping = json.loads(Path(class_mapping_path).read_text(encoding="utf-8"))
    class_to_index = {w: i for i, w in enumerate(known_wnids)}
    rows = prompt_rows(class_to_index, mapping, config["prompt_template"])
    split_sha = json_digest({"known_train": list(known_wnids)})
    meta = pt.cache_metadata(rows, split_sha)
    embeddings, cache_info = text_cache(cache_dir, meta, lambda: pt.encode(native, rows))
    return {"pretrained": pt, "native": native, "embeddings": embeddings, "cache_info": cache_info, "num_classes": len(rows)}


def _build_model_and_opt(
    stage_key: str,
    config: Mapping[str, Any],
    num_classes: int,
    device: torch.device,
    hw: tuple[int, int],
    *,
    siglip_bundle: Mapping[str, Any] | None = None,
) -> tuple[torch.nn.Module, torch.optim.Optimizer, torch.dtype | None, Any, dict[str, Any]]:
    dynamic = hw != (224, 224)
    extra: dict[str, Any] = {}
    if stage_key == "resnet50:train":
        model = build_resnet50(num_classes).to(device).train()
        opt = torch.optim.SGD(model.parameters(), lr=float(config["training"]["reference_lr"]), momentum=float(config["training"]["momentum"]), weight_decay=float(config["training"]["weight_decay"]), foreach=False)
        dtype = amp_precision(device, config["runtime"]["precision"])
        scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
        return model, opt, dtype, scaler, extra

    if stage_key == "vit:supcon_stage1":
        s1 = config["stage1"]
        model = build_stage1_model(
            projection_hidden_dim=int(config["projection_hidden_dim"]),
            projection_dim=int(config["projection_dim"]),
            drop_path_rate=float(s1["drop_path_rate"]),
            gradient_checkpointing=bool(s1["gradient_checkpointing"]),
            dynamic_img_size=dynamic,
        ).to(device).train()
        opt, _ = optimizer_and_scheduler(model, {**s1, "warmup_updates": 0}, 10)
        dtype, scaler = vit_precision(device, s1["precision"])
        return model, opt, dtype, scaler, extra

    if stage_key == "vit:linear_probe":
        s2 = config["stage2"]
        enc = build_stage1_model(
            projection_hidden_dim=int(config["projection_hidden_dim"]),
            projection_dim=int(config["projection_dim"]),
            gradient_checkpointing=False,
            dynamic_img_size=dynamic,
        ).encoder
        model = build_stage2_probe(enc, num_classes).to(device).train()
        opt, _ = optimizer_and_scheduler(model.head, {**s2, "warmup_updates": 0}, 10)
        dtype, scaler = vit_precision(device, s2["precision"])
        return model, opt, dtype, scaler, extra

    if stage_key == "hiera:mae_pretrain":
        s1 = config["stage1"]
        model = build_hiera_mae(
            q_pool=int(config["q_pool"]),
            decoder_embed_dim=int(config["decoder_embed_dim"]),
            decoder_depth=int(config["decoder_depth"]),
            decoder_num_heads=int(config["decoder_num_heads"]),
            decoder_mlp_ratio=float(config["decoder_mlp_ratio"]),
        ).to(device).train()
        opt, _ = optimizer_and_scheduler(model, {**s1, "warmup_updates": 0}, 10)
        dtype, scaler = vit_precision(device, s1["precision"])
        return model, opt, dtype, scaler, extra

    if stage_key == "hiera:finetune":
        s2 = config["stage2"]
        mae = build_hiera_mae(
            q_pool=int(config["q_pool"]),
            decoder_embed_dim=int(config["decoder_embed_dim"]),
            decoder_depth=int(config["decoder_depth"]),
            decoder_num_heads=int(config["decoder_num_heads"]),
            decoder_mlp_ratio=float(config["decoder_mlp_ratio"]),
        )
        norm_state = {f"encoder_norm.{sfx}": getattr(mae.encoder_norm, sfx).detach().cpu() for sfx in ("weight", "bias")}
        model, _ = transfer_encoder_to_classifier(
            mae.encoder_state_dict(), num_classes,
            encoder_norm_state=norm_state, transfer_encoder_norm=bool(config["transfer_encoder_norm"]),
            allow_rectangular=dynamic,
        )
        del mae
        model = model.to(device).train()
        opt, _ = optimizer_and_scheduler(model, {**s2, "warmup_updates": 0}, 10)
        dtype, scaler = vit_precision(device, s2["precision"])
        return model, opt, dtype, scaler, extra

    if stage_key in {"dinov3:ssl", "dinov3:gram"}:
        gram = stage_key == "dinov3:gram"
        model = make_dinov3_model(dict(config), gram=gram).to(device).train()
        if gram:
            model.refresh_anchor()
        opt = build_dinov3_optimizer(model, dict(config))
        dtype = dinov3_precision(device, config["runtime"]["precision"])
        scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
        extra["dino_sched"] = dinov3_schedules(dict(config), 0, int(config["gram"]["steps"] if gram else config["optimizer"]["steps"]))
        return model, opt, dtype, scaler, extra

    if stage_key == "dinov3:linear_probe":
        backbone = build_dinov3(**config["model"])
        model = DinoLinearClassifier(backbone, num_classes).to(device).train()
        opt = torch.optim.AdamW(model.head.parameters(), lr=float(config["linear"]["lr"]), weight_decay=0, foreach=False)
        return model, opt, None, None, extra

    if stage_key == "convnextv2:fcmae_pretrain":
        model = build_convnextv2_model(dict(config), num_classes, "pretrain").to(device).train()
        opt = torch.optim.AdamW(param_groups_weight_decay(model, float(config["pretrain"]["weight_decay"])), lr=float(config["pretrain"]["lr"]), betas=(0.9, 0.95), foreach=False)
        dtype = dinov3_precision(device, config["runtime"]["precision"])
        scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
        return model, opt, dtype, scaler, extra

    if stage_key == "convnextv2:finetune":
        parent = build_convnextv2_model(dict(config), num_classes, "pretrain").cpu()
        model = build_convnextv2_model(dict(config), num_classes, "finetune").cpu()
        transfer_encoder(model, parent.state_dict())
        del parent
        model = model.to(device).train()
        opt = torch.optim.AdamW(param_groups_weight_decay(model, float(config["finetune"]["weight_decay"])), lr=float(config["finetune"]["lr"]), betas=(0.9, 0.999), foreach=False)
        dtype = dinov3_precision(device, config["runtime"]["precision"])
        scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
        return model, opt, dtype, scaler, extra

    if stage_key == "siglip2:finetune":
        if siglip_bundle is None:
            raise ValueError("siglip2:finetune requires offline Pretrained + text cache bundle")
        model = siglip_bundle["pretrained"].classifier(siglip_bundle["embeddings"], siglip_bundle["native"], allow_rectangular=dynamic)
        # Keep a fresh copy of vision params without mutating cached native model weights across candidates.
        import copy
        model = copy.deepcopy(model).to(device).train()
        opt = torch.optim.AdamW(param_groups_weight_decay(model, float(config["training"]["weight_decay"])), lr=float(config["training"]["lr"]), foreach=False)
        dtype = amp_precision(device, config["runtime"]["precision"])
        scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
        extra["text_cache_fingerprint"] = siglip_bundle["cache_info"]["fingerprint"]
        return model, opt, dtype, scaler, extra

    raise ValueError(f"Unsupported stage_key {stage_key!r}")


def _check_all_grads_finite(params: Sequence[torch.nn.Parameter]) -> bool:
    checks = [p.grad.isfinite().all() for p in params if p.grad is not None]
    return bool(checks) and bool(torch.stack(checks).all())


def measure_stage_candidate(
    stage_key: str,
    config: Mapping[str, Any],
    items: Sequence[Mapping[str, Any]],
    *,
    num_classes: int,
    physical_b: int,
    hw: tuple[int, int],
    device: torch.device,
    warmup: int = 2,
    timed: int = 3,
    batch_cache: dict[str, Any] | None = None,
    siglip_bundle: Mapping[str, Any] | None = None,
    provisional: bool = True,
    min_free_guard_bytes: int = 2 * 1024**3,
) -> dict[str, Any]:
    """Measure one fresh disposable candidate across full accumulated optimizer updates."""
    validate_shape_for_stage(stage_key, hw)
    base = stage_baseline(stage_key, config)
    acc_info = accumulation_for(stage_key, config, physical_b)
    accum = int(acc_info["primary_accumulation"])
    effective_b = physical_b * accum
    cache = batch_cache if batch_cache is not None else {}

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    total_vram = free_before = None
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        sync()
        free_before, total_vram = torch.cuda.mem_get_info(device)
        if free_before < min_free_guard_bytes:
            raise InterruptedError(f"Free CUDA VRAM ({free_before} B) fell below safety guard ({min_free_guard_bytes} B)")

    row: dict[str, Any] = {
        "stage_key": stage_key,
        "micro_batch_size": physical_b,
        "accumulation": accum,
        "phase_accumulations": acc_info["phase_accumulations"],
        "effective_batch_size": effective_b,
        "input_hw": list(hw),
        "precision": base["precision"],
        "warmup_updates": warmup,
        "timed_updates": timed,
        "total_vram_bytes": total_vram,
        "free_before_bytes": free_before,
        "provisional": provisional,
        "amp_overflows": 0,
        "oom": False,
        "flags": review_flags_for(stage_key, physical_b, base["micro_batch_size"], provisional=provisional),
    }

    model = opt = scaler = None
    proc = psutil.Process()
    try:
        initialize_rng(f"batch-cal:{stage_key}:{physical_b}:{hw[0]}x{hw[1]}", device)
        model, opt, dtype, scaler, extra = _build_model_and_opt(
            stage_key, config, num_classes, device, hw, siglip_bundle=siglip_bundle,
        )
        row["resolved_precision_dtype"] = str(dtype or torch.float32)
        row["parameters"] = sum(p.numel() for p in model.parameters())
        row["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if "text_cache_fingerprint" in extra:
            row["text_cache_fingerprint"] = extra["text_cache_fingerprint"]

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        update_records: list[dict[str, Any]] = []
        gpu_samples: list[dict[str, Any]] = []
        cpu_samples: list[float] = []
        ram_samples: list[int] = []
        finite_loss_all = True
        finite_grads_all = True
        overflows = 0
        micro_cursor = 0

        for it in range(warmup + timed):
            if it == warmup:
                sync()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                psutil.cpu_percent(interval=None)
                row["model_and_opt_allocated_bytes"] = torch.cuda.memory_allocated(device) if device.type == "cuda" else None

            opt.zero_grad(set_to_none=True)
            t_wait = t_h2d = t_fwd = t_bwd = 0.0
            pending_den = 0.0
            loss_val = 0.0
            sync()
            t_upd_start = time.perf_counter()

            # Pre-build microbatches cleanly and measure fetch/transfer/fwd/bwd.
            microbatches = []
            for _ in range(accum):
                tw0 = time.perf_counter()
                mb = _build_stage_microbatch(stage_key, config, items, physical_b=physical_b, hw=hw, step_idx=micro_cursor, cache=cache)
                micro_cursor += 1
                t_wait += time.perf_counter() - tw0
                microbatches.append(mb)

            if stage_key == "convnextv2:fcmae_pretrain":
                total_den = sum(
                    float((patchify(mb["valid"]) & mb["hidden"].flatten(1)[..., None] & patchify(mb["foreground_mask"])).sum().item())
                    for mb in microbatches
                )
                pending_den = max(total_den, 1.0)
            elif stage_key == "hiera:mae_pretrain":
                pending_den = 0.0

            for mb in microbatches:
                th0 = time.perf_counter()
                if stage_key == "vit:supcon_stage1":
                    v1 = mb["view1"].to(device, non_blocking=True)
                    v2 = mb["view2"].to(device, non_blocking=True)
                    lbl = mb["label"].to(device, non_blocking=True)
                elif stage_key in {"dinov3:ssl", "dinov3:gram"}:
                    g = mb["global"].to(device, non_blocking=True)
                    loc = mb["local"].to(device, non_blocking=True)
                    anc = mb["anchor"].to(device, non_blocking=True) if mb["anchor"] is not None else None
                    masks = mb["masks"].to(device, non_blocking=True)
                elif stage_key == "hiera:mae_pretrain":
                    img = mb["image"].to(device, non_blocking=True)
                    vm = mb["valid_mask"].to(device, non_blocking=True)
                    km = mb["keep_mask"].to(device, non_blocking=True)
                    fg = mb["fg_mask"].to(device, non_blocking=True)
                elif stage_key == "convnextv2:fcmae_pretrain":
                    img = mb["image"].to(device, non_blocking=True)
                    vm = mb["valid"].to(device, non_blocking=True)
                    fg = mb["foreground_mask"].to(device, non_blocking=True)
                    hid = mb["hidden"].to(device, non_blocking=True)
                else:
                    img = mb["image"].to(device, non_blocking=True)
                    lbl = mb["label"].to(device, non_blocking=True)
                sync()
                t_h2d += time.perf_counter() - th0

                tf0 = time.perf_counter()
                if stage_key == "resnet50:train":
                    ctx = tail_batchnorm(model, mb) if len(mb["image"]) == 1 else nullcontext()
                    with ctx, torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        logits = model(img).float()
                        loss = F.cross_entropy(logits, lbl, reduction="sum") / effective_b
                elif stage_key == "vit:supcon_stage1":
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        z1 = model(v1)["projection"]
                        z2 = model(v2)["projection"]
                    raw_loss, _ = supcon_loss(z1, z2, lbl, temperature=float(config["temperature"]))
                    loss = raw_loss * (len(lbl) / effective_b)
                elif stage_key == "vit:linear_probe":
                    model.encoder.eval()
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        logits, _ = model.forward_with_features(img)
                        loss = F.cross_entropy(logits.float(), lbl, reduction="sum", label_smoothing=float(config["stage2"]["label_smoothing"])) / effective_b
                elif stage_key == "hiera:mae_pretrain":
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        out = model(img, km)
                    raw_loss, diag = compute_padding_aware_mae_loss(
                        img, out["pred"], out["pred_keep_mask"], vm,
                        pred_stride=int(config["pred_stride"]), normalize_targets=bool(config["normalize_targets"]),
                        var_eps=float(config["target_var_eps"]), fg_mask=fg,
                    )
                    elig = int(diag["eligible_hidden_units"])
                    pending_den += elig
                    loss = raw_loss * elig
                elif stage_key == "hiera:finetune":
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        logits = model(img)
                        loss = F.cross_entropy(logits.float(), lbl, reduction="sum", label_smoothing=float(config["stage2"]["label_smoothing"])) / effective_b
                elif stage_key in {"dinov3:ssl", "dinov3:gram"}:
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        losses = model(g, loc, masks, extra["dino_sched"]["temperature"], anchor_views=anc)
                        loss = losses["total"] / accum
                elif stage_key == "dinov3:linear_probe":
                    logits = model(img)
                    loss = F.cross_entropy(logits, lbl) / accum
                elif stage_key == "convnextv2:fcmae_pretrain":
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        pred, hid_out = model(img, hidden=hid, valid=vm)
                        num, _den = weighted_reconstruction_terms(
                            img, pred, hid_out, vm, fg, model.norm_pix_loss,
                            background_weight=float(config["fcmae"]["background_weight"]),
                            target_normalization=str(config["fcmae"]["target_normalization"]),
                        )
                        loss = num / pending_den
                elif stage_key == "convnextv2:finetune":
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        logits = model(img).float()
                        loss = F.cross_entropy(logits, lbl, reduction="sum") / effective_b
                elif stage_key == "siglip2:finetune":
                    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                        logits = model(img)
                    terms = class_aware_loss(logits, lbl)
                    loss = terms[0] * (len(lbl) / effective_b)
                else:
                    raise ValueError(stage_key)
                sync()
                t_fwd += time.perf_counter() - tf0

                if not bool(loss.detach().isfinite().all()):
                    finite_loss_all = False
                loss_val += float(loss.detach().item())

                tb0 = time.perf_counter()
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                sync()
                t_bwd += time.perf_counter() - tb0

            to0 = time.perf_counter()
            if stage_key == "hiera:mae_pretrain" and pending_den > 0:
                for p in trainable_params:
                    if p.grad is not None:
                        p.grad.div_(pending_den)

            if stage_key in {"dinov3:ssl", "dinov3:gram"}:
                did_step = dinov3_optimizer_step(model.student.values(), opt, scaler, float(config["optimizer"]["gradient_clip"]), finite_loss_all)
                if did_step:
                    model.update_teacher(extra["dino_sched"]["momentum"])
                else:
                    overflows += 1
            else:
                grads_ok = _check_all_grads_finite(trainable_params)
                if not grads_ok:
                    finite_grads_all = False
                if scaler is not None and scaler.is_enabled():
                    scaler.unscale_(opt)
                    prev_scale = scaler.get_scale()
                    clip_val = 1.0 if stage_key not in {"resnet50:train", "dinov3:linear_probe"} else None
                    if clip_val is not None:
                        norm = torch.nn.utils.clip_grad_norm_(trainable_params, clip_val, error_if_nonfinite=False)
                        if not bool(norm.isfinite()):
                            overflows += 1
                            scaler.update(new_scale=prev_scale * 0.5)
                        else:
                            scaler.step(opt)
                            scaler.update()
                            if scaler.get_scale() < prev_scale:
                                overflows += 1
                    else:
                        scaler.step(opt)
                        scaler.update()
                        if scaler.get_scale() < prev_scale:
                            overflows += 1
                else:
                    clip_val = None
                    if stage_key in {"vit:supcon_stage1", "vit:linear_probe", "hiera:mae_pretrain", "hiera:finetune"}:
                        sec = config["stage1"] if stage_key.endswith(("stage1", "mae_pretrain")) else config["stage2"]
                        clip_val = sec["gradient_clip"]
                    elif stage_key in {"convnextv2:fcmae_pretrain", "convnextv2:finetune"}:
                        sec = config["pretrain"] if stage_key.endswith("pretrain") else config["finetune"]
                        clip_val = sec["gradient_clip"]
                    elif stage_key == "siglip2:finetune":
                        clip_val = config["training"]["clip_grad_norm"]
                    if clip_val:
                        torch.nn.utils.clip_grad_norm_(trainable_params, float(clip_val), error_if_nonfinite=False)
                    opt.step()
            sync()
            t_opt = time.perf_counter() - to0
            t_total = time.perf_counter() - t_upd_start

            if it >= warmup:
                update_records.append({
                    "update_index": it - warmup + 1,
                    "loss": loss_val,
                    "total_seconds": t_total,
                    "compute_seconds": t_fwd + t_bwd + t_opt,
                    "wait_seconds": t_wait,
                    "h2d_seconds": t_h2d,
                    "forward_seconds": t_fwd,
                    "backward_seconds": t_bwd,
                    "optimizer_seconds": t_opt,
                    "images_per_second": effective_b / max(t_fwd + t_bwd + t_opt + t_h2d, 1e-12),
                    "wall_images_per_second": effective_b / max(t_total, 1e-12),
                })
                cpu_samples.append(psutil.cpu_percent(interval=None))
                ram_samples.append(int(psutil.virtual_memory().used))
                if device.type == "cuda":
                    gpu_samples.append(_sample_nvidia_smi())

        peak_alloc = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        peak_res = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        opt_bytes = sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
        non_bench_used = (total_vram - free_before) if (total_vram is not None and free_before is not None) else None
        remaining = (free_before - peak_res) if (free_before is not None and peak_res is not None) else None
        headroom_total = (total_vram - (non_bench_used + peak_res)) / total_vram if (total_vram and non_bench_used is not None and peak_res is not None) else None
        headroom_free = remaining / free_before if (free_before and remaining is not None) else None

        med_compute_tps = median(r["images_per_second"] for r in update_records)
        med_wall_tps = median(r["wall_images_per_second"] for r in update_records)
        row.update(
            status="ok" if (finite_loss_all and finite_grads_all and overflows == 0) else "nonfinite",
            finite_loss=finite_loss_all,
            finite_grads=finite_grads_all,
            amp_overflows=overflows,
            optimizer_state_bytes=int(opt_bytes),
            peak_allocated_bytes=int(peak_alloc) if peak_alloc is not None else None,
            peak_reserved_bytes=int(peak_res) if peak_res is not None else None,
            non_benchmark_vram_used_bytes=int(non_bench_used) if non_bench_used is not None else None,
            remaining_vram_bytes=int(remaining) if remaining is not None else None,
            headroom_fraction_total=float(headroom_total) if headroom_total is not None else None,
            headroom_fraction_free=float(headroom_free) if headroom_free is not None else None,
            images_per_second=float(med_compute_tps),
            wall_images_per_second=float(med_wall_tps),
            median_update_seconds=float(median(r["compute_seconds"] for r in update_records)),
            median_forward_seconds=float(median(r["forward_seconds"] for r in update_records)),
            median_backward_seconds=float(median(r["backward_seconds"] for r in update_records)),
            median_optimizer_seconds=float(median(r["optimizer_seconds"] for r in update_records)),
            median_h2d_seconds=float(median(r["h2d_seconds"] for r in update_records)),
            median_wait_seconds=float(median(r["wait_seconds"] for r in update_records)),
            cpu_percent_samples=cpu_samples,
            ram_used_bytes_samples=ram_samples,
            host_rss_bytes=int(proc.memory_info().rss),
            gpu_util_samples=gpu_samples,
            updates=update_records,
        )
    except BaseException as exc:
        if _is_oom_error(exc):
            row.update(status="oom", oom=True, error_message=f"{type(exc).__name__}: {exc}")
        elif isinstance(exc, InterruptedError):
            raise
        else:
            row.update(status="error", error_message=f"{type(exc).__name__}: {exc}")
    finally:
        del model, opt, scaler
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            sync()
    return row


def calibrate_stage(
    stage_key: str,
    items: Sequence[Mapping[str, Any]],
    *,
    num_classes: int,
    device: torch.device,
    hw_list: Sequence[tuple[int, int]] = ((224, 224),),
    repo_root: Path = DEFAULT_REPO_ROOT,
    warmup: int = 2,
    timed: int = 3,
    max_candidate: int = 128,
    allow_linear_accumulation: bool = False,
    siglip_bundle: Mapping[str, Any] | None = None,
    provisional: bool = True,
    stop_on_plateau: bool = False,
    candidates_override: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run candidate sweep for one stage across one or more (H, W) shapes."""
    cfg_path, config = load_stage_config(stage_key, repo_root=repo_root)
    base = stage_baseline(stage_key, config)
    cand_info = candidate_batch_sizes(
        stage_key, config, max_candidate=max_candidate, allow_linear_accumulation=allow_linear_accumulation,
    )
    if candidates_override is not None:
        allowed = set(cand_info["candidates"])
        filtered = [int(b) for b in candidates_override if int(b) in allowed]
        if cand_info["baseline"] not in filtered and cand_info["baseline"] in allowed:
            filtered = sorted(set(filtered + [cand_info["baseline"]]))
        cand_info = {**cand_info, "candidates": sorted(set(filtered)), "bracket_override": True}
    batch_cache: dict[str, Any] = {}
    shape_results: dict[str, Any] = {}
    primary_rows: list[dict[str, Any]] = []
    for hw in hw_list:
        shape_label = f"{hw[0]}x{hw[1]}"
        rows: list[dict[str, Any]] = []
        best_tps_so_far = 0.0
        stopped_reason = None
        for b in cand_info["candidates"]:
            row = measure_stage_candidate(
                stage_key, config, items,
                num_classes=num_classes, physical_b=b, hw=hw, device=device,
                warmup=warmup, timed=timed, batch_cache=batch_cache,
                siglip_bundle=siglip_bundle, provisional=provisional,
            )
            rows.append(row)
            if row["status"] == "oom":
                stopped_reason = f"oom_at_b={b}"
                break
            if row["status"] == "ok":
                if stop_on_plateau and best_tps_so_far > 0 and row["images_per_second"] < best_tps_so_far * 1.05 and b > cand_info["baseline"]:
                    stopped_reason = f"plateau_within_5pct_at_b={b}"
                    break
                best_tps_so_far = max(best_tps_so_far, row["images_per_second"])
                if row.get("headroom_fraction_total") is not None and row["headroom_fraction_total"] < 0.15 and b >= cand_info["baseline"]:
                    stopped_reason = f"headroom_below_15pct_at_b={b}"
                    break
        sel = select_candidate(rows, baseline_b=cand_info["baseline"], stage_key=stage_key, provisional=provisional)
        shape_results[shape_label] = {
            "hw": list(hw),
            "stopped_reason": stopped_reason,
            "measurements": rows,
            "selection": sel,
        }
        if hw == hw_list[0]:
            primary_rows = rows
    primary_label = f"{hw_list[0][0]}x{hw_list[0][1]}"
    return {
        "stage_key": stage_key,
        "architecture": STAGE_SPEC_BY_KEY[stage_key]["architecture"],
        "stage_id": STAGE_SPEC_BY_KEY[stage_key]["stage_id"],
        "notes": STAGE_SPEC_BY_KEY[stage_key]["notes"],
        "config_path": str(cfg_path),
        "recipe_sha256": json_digest(config),
        "baseline": base,
        "candidate_plan": cand_info,
        "primary_shape": primary_label,
        "shapes": shape_results,
        "selection": shape_results[primary_label]["selection"],
        "measurement_count": sum(len(v["measurements"]) for v in shape_results.values()),
    }


def build_report(
    *,
    mode: str,
    device: torch.device,
    dataset_meta: Mapping[str, Any],
    stage_results: Mapping[str, Any],
    dataloader_results: Sequence[Mapping[str, Any]],
    gate_digests: Mapping[str, str] | None = None,
    codex_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    provisional = mode != "final"
    native_bf16 = None
    if device.type == "cuda":
        with torch.cuda.device(device):
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    return {
        "schema": 1,
        "measurement": PROVISIONAL_MEASUREMENT if provisional else FINAL_MEASUREMENT,
        "mode": mode,
        "provisional": provisional,
        "approved": False,
        "runtime": collect_runtime(device),
        "native_bf16": native_bf16,
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "ram_total_bytes": int(psutil.virtual_memory().total),
            "ram_available_bytes": int(psutil.virtual_memory().available),
        },
        "dataset_provenance": {
            k: v for k, v in dataset_meta.items() if k not in {"items", "known_wnids"}
        },
        "gate_digests": dict(gate_digests or {}),
        "codex_contention_snapshot": dict(codex_snapshot or {}),
        "dataloader_benchmark": list(dataloader_results),
        "stages": dict(stage_results),
        "duration_estimates": estimate_training_durations(
            stage_results,
            known_train_count=int(dataset_meta.get("known_train_total_count") or DEFAULT_PROVISIONAL_KNOWN_TRAIN_COUNT),
            provisional=provisional,
        ),
    }


def select_calibration_buckets(
    bucket_bank: Mapping[str, Any],
    *,
    stage_key: str,
    max_frequent: int = 1,
    max_area: int = 1,
) -> list[tuple[int, int]]:
    """Select representative frequent and largest memory-risk buckets from a frozen bucket bank."""
    raw = bucket_bank.get("buckets") or []
    # Prefer frozen bank per_bucket sample counts from E3/E4/E5 view stats when buckets are bare [H, W] pairs.
    view_counts: dict[str, int] = {}
    views = ((bucket_bank.get("selection") or {}).get("views")) or {}
    for vname in ("E3", "E4", "E5", "E2"):
        per_b = (((views.get(vname) or {}).get("batches")) or {}).get("per_bucket")
        if isinstance(per_b, Mapping) and len(per_b) > 1:
            view_counts = {k: int((val or {}).get("samples") or 0) for k, val in per_b.items()}
            break
    parsed: list[tuple[int, int, int]] = []
    for entry in raw:
        if isinstance(entry, Mapping):
            h = int(entry.get("height") or entry.get("h") or entry["hw"][0])
            w = int(entry.get("width") or entry.get("w") or entry["hw"][1])
            cnt = int(entry.get("count") or entry.get("weight") or view_counts.get(f"{h}x{w}", 0))
        else:
            h, w = int(entry[0]), int(entry[1])
            cnt = int(view_counts.get(f"{h}x{w}", 0))
        parsed.append((h, w, cnt))
    if not parsed:
        raise ValueError("Frozen bucket bank contains no valid buckets")
    spec = STAGE_SPEC_BY_KEY[stage_key]
    stride = int(spec["stride"])
    min_side = int(spec["min_side"])

    def _align(h: int, w: int) -> tuple[int, int]:
        ah = max(min_side, ((h + stride - 1) // stride) * stride) if stride > 1 else max(min_side, h)
        aw = max(min_side, ((w + stride - 1) // stride) * stride) if stride > 1 else max(min_side, w)
        return validate_shape_for_stage(stage_key, (ah, aw))

    by_freq = sorted(parsed, key=lambda t: (-t[2], t[0] * t[1], t[0], t[1]))
    by_area = sorted(parsed, key=lambda t: (-(t[0] * t[1]), -t[2], t[0], t[1]))
    chosen: list[tuple[int, int]] = []
    for bucket in by_freq[:max_frequent] + by_area[:max_area]:
        hw = _align(bucket[0], bucket[1])
        if hw not in chosen:
            chosen.append(hw)
    return chosen


def load_final_nvme_samples(
    dataset_json: Path,
    class_manifest: Path,
    *,
    num_classes: int = 32,
    samples_per_class: int = 4,
) -> dict[str, Any]:
    """Load real ``known_train`` samples through verified canonical ``load_cohort(dataset_json)``."""
    import pyarrow.parquet as pq
    from standard_vit.study import load_cohort

    cohort = load_cohort(Path(dataset_json), paired_options=True)
    cand = json.loads(Path(class_manifest).read_text(encoding="utf-8"))
    if cand.get("approved") is not True:
        raise ValueError(f"Final calibration requires an approved class manifest: {class_manifest}")
    known_wnids = list(cand.get("known_train") or cand.get("known_classes") or [])
    if not known_wnids:
        raise ValueError(f"Approved class manifest lacks known_train list: {class_manifest}")
    class_to_idx = dict(cohort.classes.classes)
    train_rows = [r for r in cohort.samples if r.partition == "known_train" and r.wnid in class_to_idx]
    selected_by_wnid: dict[str, list[Any]] = defaultdict(list)
    chosen_wnids: list[str] = []
    seen_sources: set[str] = set()
    for row in train_rows:
        if row.wnid not in selected_by_wnid:
            if len(chosen_wnids) >= num_classes:
                continue
            chosen_wnids.append(row.wnid)
        if len(selected_by_wnid[row.wnid]) >= samples_per_class or row.source_id in seen_sources:
            continue
        seen_sources.add(row.source_id)
        selected_by_wnid[row.wnid].append(row)
        if len(chosen_wnids) == num_classes and all(len(selected_by_wnid[w]) == samples_per_class for w in chosen_wnids):
            break
    ordered_rows = [selected_by_wnid[w][slot] for slot in range(samples_per_class) for w in chosen_wnids]
    target_ids = {r.instance_id for r in ordered_rows}
    cols = [
        "instance_id", "mask_packed", "mask_height", "mask_width", "mask_bit_order",
        "mask_encoding_version", "mask_packed_sha256", "foreground_pixel_count",
        "crop_x0", "crop_y0", "crop_w", "crop_h", "orig_width", "orig_height",
        "storage_layout", "stored_height", "stored_width",
    ]
    records: dict[str, dict[str, Any]] = {}
    with pq.ParquetFile(cohort.manifest) as pf:
        available = [c for c in cols if c in pf.schema_arrow.names]
        for rg in range(pf.num_row_groups):
            if len(records) == len(target_ids):
                break
            ids_col = pf.read_row_group(rg, columns=["instance_id"]).column("instance_id").to_pylist()
            hits = [i for i, iid in enumerate(ids_col) if iid in target_ids]
            if not hits:
                continue
            for rec in pf.read_row_group(rg, columns=available).take(hits).to_pylist():
                records[rec["instance_id"]] = rec
    items: list[dict[str, Any]] = []
    for row in ordered_rows:
        rec = records[row.instance_id]
        with Image.open(row.original) as im:
            orig_rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        with Image.open(row.foreground) as im:
            fg_rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        mask_native = unpack_record(rec)
        oh, ow = int(rec["orig_height"]), int(rec["orig_width"])
        if mask_native.shape == (oh, ow):
            full_mask = mask_native.astype(bool)
        else:
            full_mask = np.zeros((oh, ow), dtype=bool)
            x0, y0 = int(rec["crop_x0"]), int(rec["crop_y0"])
            mh, mw = mask_native.shape
            full_mask[y0:min(oh, y0 + mh), x0:min(ow, x0 + mw)] = mask_native[:min(oh, y0 + mh) - y0, :min(ow, x0 + mw) - x0].astype(bool)
        items.append({
            "instance_id": row.instance_id,
            "source_id": row.source_id,
            "wnid": row.wnid,
            "label": class_to_idx[row.wnid],
            "orig_path": str(row.original),
            "fg_path": str(row.foreground),
            "orig_rgb": orig_rgb,
            "fg_rgb": fg_rgb,
            "full_mask": full_mask,
            "orig_hw": (orig_rgb.shape[0], orig_rgb.shape[1]),
        })
    return {
        "dataset_json": str(dataset_json),
        "cohort_identity": dict(cohort.identity),
        "class_manifest": str(class_manifest),
        "class_manifest_approved": True,
        "known_classes_count": len(known_wnids),
        "known_train_total_count": len(train_rows),
        "known_wnids": known_wnids,
        "sampled_classes": len(chosen_wnids),
        "samples_per_class": samples_per_class,
        "items": items,
    }


def summarize_koleo_comparison(stage_result: Mapping[str, Any]) -> dict[str, Any] | None:
    """Explicitly compare physical batch 4 vs 16 for DINOv3 SSL/Gram KoLeo objective impact."""
    primary = stage_result.get("shapes", {}).get(stage_result.get("primary_shape", ""), {})
    by_b = {int(r["micro_batch_size"]): r for r in primary.get("measurements", []) if "micro_batch_size" in r}
    if 4 not in by_b or 16 not in by_b:
        return None
    r4, r16 = by_b[4], by_b[16]
    tps4, tps16 = r4.get("images_per_second"), r16.get("images_per_second")
    return {
        "stage_key": stage_result.get("stage_key"),
        "b4": {"status": r4.get("status"), "images_per_second": tps4, "peak_reserved_bytes": r4.get("peak_reserved_bytes"), "headroom_fraction_total": r4.get("headroom_fraction_total")},
        "b16": {"status": r16.get("status"), "images_per_second": tps16, "peak_reserved_bytes": r16.get("peak_reserved_bytes"), "headroom_fraction_total": r16.get("headroom_fraction_total")},
        "speedup_b16_vs_b4_pct": ((tps16 / tps4) - 1.0) * 100.0 if (tps4 and tps16) else None,
        "note": "KoLeo nearest-neighbor distribution depends on physical batch size; researcher review required.",
    }


def save_report(report: Mapping[str, Any], path: Path) -> None:
    write_json(Path(path), dict(report))
