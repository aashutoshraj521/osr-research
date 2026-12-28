"""Q8 bounded-pilot budget calibration, loss min_delta estimator, and NVMe runtime planner.

Produces stage-wise PROPOSED maximum epoch/step budgets, warmup & scheduler endpoints,
loss-scale ``min_delta`` recommendations (never applying classification ``0.001`` to losses),
and bounded pilot compute quotes — always marked ``approved: false`` pending measured NVMe
pilot evidence and explicit researcher sign-off.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from experiments.checkpointing import load_stage_policy

# Ordered 11 stages matching configs/checkpoint_policy.json.
ALL_STAGE_KEYS: tuple[str, ...] = (
    "resnet50:train",
    "vit:supcon_stage1",
    "vit:linear_probe",
    "hiera:mae_pretrain",
    "hiera:finetune",
    "dinov3:ssl",
    "dinov3:gram",
    "dinov3:linear_probe",
    "convnextv2:fcmae_pretrain",
    "convnextv2:finetune",
    "siglip2:finetune",
)

# Stage-specific proposed candidate MAX budgets (for post-NVMe pilot refinement, NOT final approved).
# Grounded in architecture literature & early-stopping patience (never forcing 100 epochs universally).
STAGE_PILOT_SPECS: dict[str, dict[str, Any]] = {
    "resnet50:train": {
        "budget_kind": "epochs",
        "candidate_max_budget": 90,
        "warmup_fraction": 5 / 90,
        "effective_batch_note": "256->512->1024 adaptive progressive SGD",
        "effective_batch_ref": 256,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 0.1,
        "pilot_epochs_per_lr": 5,
        "validation_overhead_fraction": 0.04,
    },
    "vit:supcon_stage1": {
        "budget_kind": "epochs",
        "candidate_max_budget": 80,
        "warmup_fraction": 0.10,
        "effective_batch_ref": 128,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 2.5e-4,
        "pilot_epochs_per_lr": 5,
        "validation_overhead_fraction": 0.06,
    },
    "vit:linear_probe": {
        "budget_kind": "epochs",
        "candidate_max_budget": 40,
        "warmup_fraction": 0.05,
        "effective_batch_ref": 128,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 1.0e-3,
        "pilot_epochs_per_lr": 5,
        "validation_overhead_fraction": 0.08,
    },
    "hiera:mae_pretrain": {
        "budget_kind": "epochs",
        "candidate_max_budget": 80,
        "warmup_fraction": 0.05,
        "effective_batch_ref": 128,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 7.5e-5,
        "pilot_epochs_per_lr": 5,
        "validation_overhead_fraction": 0.05,
    },
    "hiera:finetune": {
        "budget_kind": "epochs",
        "candidate_max_budget": 50,
        "warmup_fraction": 0.05,
        "effective_batch_ref": 128,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 2.5e-4,
        "pilot_epochs_per_lr": 5,
        "validation_overhead_fraction": 0.05,
    },
    "dinov3:ssl": {
        "budget_kind": "equivalent_epochs",
        "candidate_max_budget": 60,
        "warmup_fraction": 0.10,
        "effective_batch_ref": 32,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 1.0e-3 * math.sqrt(32 / 1024),
        "pilot_epochs_per_lr": 2,
        "validation_overhead_fraction": 0.12,
        "note": "k-NN validation every 1 equivalent epoch; KoLeo b=4 vs b=16 measured before pilot.",
    },
    "dinov3:gram": {
        "budget_kind": "equivalent_epochs",
        "candidate_max_budget": 30,
        "warmup_fraction": 0.05,
        "effective_batch_ref": 32,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 1.0e-3 * math.sqrt(32 / 1024),
        "pilot_epochs_per_lr": 1,
        "validation_overhead_fraction": 0.12,
        "note": "Initialized from SSL best.pt; k-NN validation every 1 equivalent epoch; refresh grace protected.",
    },
    "dinov3:linear_probe": {
        "budget_kind": "epochs",
        "candidate_max_budget": 40,
        "warmup_fraction": 0.0,
        "effective_batch_ref": 16,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 1.0e-3,
        "pilot_epochs_per_lr": 5,
        "validation_overhead_fraction": 0.08,
    },
    "convnextv2:fcmae_pretrain": {
        "budget_kind": "equivalent_epochs",
        "candidate_max_budget": 80,
        "warmup_fraction": 0.05,
        "effective_batch_ref": 128,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 7.5e-5,
        "pilot_epochs_per_lr": 3,
        "validation_overhead_fraction": 0.05,
    },
    "convnextv2:finetune": {
        "budget_kind": "equivalent_epochs",
        "candidate_max_budget": 50,
        "warmup_fraction": 0.05,
        "effective_batch_ref": 128,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 2.5e-4,
        "pilot_epochs_per_lr": 3,
        "validation_overhead_fraction": 0.05,
    },
    "siglip2:finetune": {
        "budget_kind": "epochs",
        "candidate_max_budget": 30,
        "warmup_fraction": 0.10,
        "effective_batch_ref": 32,
        "lr_multipliers": (0.5, 1.0, 2.0),
        "reference_lr": 1.0e-5,
        "pilot_epochs_per_lr": 3,
        "validation_overhead_fraction": 0.06,
        "note": "Pinned pretrained backbone adapts faster than scratch backbones.",
    },
}


def calibrate_loss_min_delta(
    val_losses: Sequence[float],
    *,
    noise_multiplier: float = 1.5,
    relative_floor: float = 0.002,
) -> dict[str, Any]:
    """Estimate a loss-scale meaningful-improvement threshold from bounded pilot curves.

    Never applies the classification 0.001 accuracy threshold directly to losses.
    Uses ``max(relative_floor * median_loss, noise_multiplier * robust_late_noise)`` where
    robust noise is estimated from the median absolute step-to-step change of the second half.
    """
    vals = [float(v) for v in val_losses]
    if len(vals) < 3 or any(not math.isfinite(v) for v in vals):
        raise ValueError("Need at least 3 finite validation loss points to calibrate loss min_delta")
    late = vals[len(vals) // 2:]
    diffs = [abs(late[i] - late[i - 1]) for i in range(1, len(late))] if len(late) >= 2 else [abs(vals[-1] - vals[-2])]
    med_abs_diff = float(median(diffs))
    med_loss = max(abs(float(median(late))), 1e-12)
    rel_term = float(relative_floor) * med_loss
    noise_term = float(noise_multiplier) * med_abs_diff
    calibrated = max(rel_term, noise_term)
    return {
        "calibrated_min_delta": calibrated,
        "relative_floor_component": rel_term,
        "late_noise_component": noise_term,
        "median_late_loss": med_loss,
        "median_abs_late_diff": med_abs_diff,
        "samples_used": len(vals),
        "rule": "max(relative_floor * median_late_loss, noise_multiplier * median_abs_late_diff)",
        "classification_threshold_reused": False,
    }


def compute_stage_budget_plan(
    stage_key: str,
    *,
    known_train_count: int,
    measured_images_per_second: float,
    effective_batch_size: int | None = None,
    max_epochs_override: int | None = None,
    validation_seconds_per_epoch: float | None = None,
    checkpoint_seconds_per_epoch: float = 2.0,
    lr_multiplier: float = 1.0,
    measurement_source: str = "unverified_placeholder",
    is_final_nvme_measured: bool = False,
) -> dict[str, Any]:
    """Compute optimizer steps, exposures, warmup endpoints, and runtime estimate for one stage."""
    if stage_key not in STAGE_PILOT_SPECS:
        raise ValueError(f"Unknown stage_key {stage_key!r}")
    if known_train_count < 1 or measured_images_per_second <= 0 or not math.isfinite(measured_images_per_second):
        raise ValueError("known_train_count and measured_images_per_second must be positive finite values")
    spec = STAGE_PILOT_SPECS[stage_key]
    policy = load_stage_policy(stage_key)
    eff_b = int(effective_batch_size or spec["effective_batch_ref"])
    max_ep = int(max_epochs_override if max_epochs_override is not None else spec["candidate_max_budget"])
    updates_per_epoch = max(1, known_train_count // eff_b)
    if stage_key == "resnet50:train":
        # Exact 4-phase adaptive update accounting at 1-48:256, 49-62:512, 63-90:1024 (scaled if max_ep differs).
        if max_ep == 90:
            total_updates = 48 * math.ceil(known_train_count / 256) + 14 * math.ceil(known_train_count / 512) + 28 * math.ceil(known_train_count / 1024)
        else:
            total_updates = max_ep * math.ceil(known_train_count / 256)
    else:
        total_updates = max_ep * updates_per_epoch
    total_exposures = int(max_ep * known_train_count)
    warmup_epochs = max(1, round(max_ep * float(spec["warmup_fraction"]))) if spec["warmup_fraction"] > 0 else 0
    warmup_steps = int(warmup_epochs * updates_per_epoch)
    train_sec_per_ep = known_train_count / float(measured_images_per_second)
    val_sec_per_ep = (
        float(validation_seconds_per_epoch)
        if validation_seconds_per_epoch is not None
        else train_sec_per_ep * float(spec["validation_overhead_fraction"])
    )
    ep_wall_sec = train_sec_per_ep + val_sec_per_ep + float(checkpoint_seconds_per_epoch)
    max_single_hours = (ep_wall_sec * max_ep) / 3600.0
    pilot_ep = int(spec["pilot_epochs_per_lr"])
    pilot_total_hours = (ep_wall_sec * pilot_ep * len(spec["lr_multipliers"])) / 3600.0
    return {
        "stage_key": stage_key,
        "budget_kind": spec["budget_kind"],
        "selection_metric": policy["primary_metric"],
        "mode": policy["mode"],
        "patience": int(policy["patience"]),
        "min_delta": float(policy["min_delta"]),
        "min_delta_calibrated": bool(policy["min_delta_calibrated"]),
        "proposed_max_epochs": max_ep,
        "updates_per_epoch": updates_per_epoch,
        "proposed_max_optimizer_steps": int(total_updates),
        "proposed_max_sample_exposures": total_exposures,
        "effective_batch_size": eff_b,
        "warmup_epochs": warmup_epochs,
        "warmup_steps": warmup_steps,
        "scheduler_endpoint_step": int(total_updates),
        "reference_lr": float(spec["reference_lr"]),
        "candidate_lr_multipliers": list(spec["lr_multipliers"]),
        "selected_lr": float(spec["reference_lr"]) * float(lr_multiplier),
        "measured_images_per_second": float(measured_images_per_second),
        "measurement_source": measurement_source,
        "is_final_nvme_measured": bool(is_final_nvme_measured),
        "train_seconds_per_epoch": train_sec_per_ep,
        "validation_seconds_per_epoch": val_sec_per_ep,
        "checkpoint_seconds_per_epoch": float(checkpoint_seconds_per_epoch),
        "estimated_max_single_condition_hours": max_single_hours,
        "estimated_max_five_conditions_hours": max_single_hours * 5.0,
        "bounded_pilot_quote": {
            "epochs_per_lr": pilot_ep,
            "lr_count": len(spec["lr_multipliers"]),
            "total_pilot_epochs": pilot_ep * len(spec["lr_multipliers"]),
            "estimated_pilot_hours": pilot_total_hours,
            "unknown_test_allowed": False,
        },
        "approved": False,
        "status": "PROPOSED_PENDING_NVME_PILOT_AND_RESEARCHER_APPROVAL",
    }


def build_q8_budget_proposal(
    calibration_report: Mapping[str, Any],
    *,
    known_train_count: int,
    max_epochs_overrides: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Generate the full 11-stage Q8 budget & pilot-compute quote from a calibration report."""
    is_final = (
        calibration_report.get("provisional") is False
        and calibration_report.get("measurement") == "final_real_data_nvme_bucketed_calibration"
    )
    source = "final_nvme_bucketed_calibration" if is_final else "provisional_d_hdd_calibration_NON_FINAL"
    stages_in = calibration_report.get("stages") or {}
    out_stages: dict[str, Any] = {}
    total_pilot_h = 0.0
    total_max_30run_h = 0.0
    for key in ALL_STAGE_KEYS:
        entry = stages_in.get(key) or {}
        sel = entry.get("selection") or {}
        tps = sel.get("selected_images_per_second") or sel.get("baseline_images_per_second")
        eff_b = sel.get("selected_effective_batch_size") or (entry.get("baseline") or {}).get("effective_batch_size")
        if not tps:
            out_stages[key] = {"stage_key": key, "status": "unmeasured", "approved": False}
            continue
        plan = compute_stage_budget_plan(
            key,
            known_train_count=known_train_count,
            measured_images_per_second=float(tps),
            effective_batch_size=int(eff_b) if eff_b else None,
            max_epochs_override=(max_epochs_overrides or {}).get(key),
            measurement_source=source,
            is_final_nvme_measured=is_final,
        )
        out_stages[key] = plan
        total_pilot_h += plan["bounded_pilot_quote"]["estimated_pilot_hours"]
        total_max_30run_h += plan["estimated_max_five_conditions_hours"]
    return {
        "schema": 1,
        "decision": "Q8",
        "status": "PROPOSED_PENDING_FINAL_NVME_PILOT_AND_RESEARCHER_APPROVAL",
        "approved": False,
        "is_final_nvme_evidence": is_final,
        "selection_condition": "foreground",
        "known_train_count": int(known_train_count),
        "total_bounded_pilot_hours_all_11_stages": total_pilot_h,
        "total_max_budget_30_runs_upper_bound_hours": total_max_30run_h,
        "early_stopping_caveat": (
            "Upper bound assumes zero early stopping across all 30 runs; actual wall-clock depends on "
            "stage-specific patience (15 or 20) and measured NVMe pilot convergence."
        ),
        "stages": out_stages,
    }
