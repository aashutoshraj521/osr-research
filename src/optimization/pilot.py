"""Guarded faster-convergence pilot protocol planner and record validator.

Enforces post-extraction readiness, bounded LR sweep {0.5x, 1.0x, 2.0x}, matched
conditions/seeds/exposures, no unknown-test leakage in hyperparameter selection,
and explicit separation between pilot calibration and production OSR evaluation.
"""

from __future__ import annotations

import math

from .recipes import build_pilot_lr_sweep, get_policy_recipe

PILOT_REQUIRED_TELEMETRY_KEYS = (
    "wall_clock_seconds",
    "samples_per_second",
    "successful_optimizer_updates",
    "train_loss",
    "val_loss",
    "gradient_norms",
    "lr_trajectory",
    "gpu_vram_bytes",
    "host_ram_bytes",
    "quality_metric",
    "quality_metric_name",
    "time_to_target_seconds",
)

FORBIDDEN_SELECTION_PARTITIONS = frozenset({"unknown_test", "known_test", "final_test"})
REPRESENTATION_ONLY_LOSS_STAGES = frozenset({"vit_supcon_stage1", "hiera_mae", "convnextv2_fcmae", "dinov3_ssl_gram"})


def build_pilot_matrix(
    stage_key: str,
    *,
    conditions: tuple[str, ...] = ("original", "foreground"),
    lr_multipliers: tuple[float, ...] = (0.5, 1.0, 2.0),
    compare_progressive: bool | None = None,
    paired_seed: int = 42,
    sample_exposure_budget: int | None = None,
    selection_condition: str = "foreground",
) -> dict:
    """Construct a bounded, paired pilot comparison matrix without executing training."""
    spec = get_policy_recipe(stage_key)
    if selection_condition not in {"original", "foreground"}:
        raise ValueError(f"selection_condition must be 'original' or 'foreground', got {selection_condition!r}")
    if set(conditions) != {"original", "foreground"}:
        raise ValueError("Pilot comparison requires paired ('original', 'foreground') conditions")
    if compare_progressive is None:
        compare_progressive = spec["progressive_batch_policy"].startswith("experimental_optional")
    if compare_progressive and spec["progressive_batch_policy"] in (
        "disabled_pending_stage_dependencies",
        "fixed_batch_recommended_initial",
        "disabled_legacy_preserved",
        "authorized_preserved_unmodified",
    ):
        raise ValueError(
            f"Progressive batch pilot comparison is disabled for {stage_key!r} "
            f"(policy={spec['progressive_batch_policy']!r})"
        )

    sweep = build_pilot_lr_sweep(stage_key, lr_multipliers) if spec["requires_lr_calibration"] else [
        {
            "stage_key": stage_key,
            "multiplier": 1.0,
            "peak_lr": spec["peak_lr"],
            "min_lr": spec["min_lr"],
            "reference_batch_size": spec["reference_batch_size"],
            "weight_decay": spec["weight_decay"],
            "optimizer": spec["optimizer"],
            "betas": spec["betas"],
            "momentum": spec.get("momentum"),
            "shared_across_conditions": True,
            "status": spec["status"],
        }
    ]
    strategies = ("fixed_batch", "progressive_batch") if compare_progressive else ("fixed_batch",)
    runs = []
    for cand in sweep:
        for strategy in strategies:
            for condition in conditions:
                runs.append({
                    "stage_key": stage_key,
                    "condition": condition,
                    "batch_strategy": strategy,
                    "lr_multiplier": cand["multiplier"],
                    "peak_lr": cand["peak_lr"],
                    "min_lr": cand["min_lr"],
                    "reference_batch_size": cand["reference_batch_size"],
                    "paired_seed": int(paired_seed),
                    "sample_exposure_budget": sample_exposure_budget,
                    "selection_partition": "known_validation",
                    "selection_condition": selection_condition,
                })
    return {
        "stage_key": stage_key,
        "status": "guarded_plan_awaiting_verified_dataset_and_approval",
        "requires_verified_dataset_completion": True,
        "requires_shared_winning_recipe_across_conditions": True,
        "separate_from_full_production_osr_eval": True,
        "unknown_test_samples_allowed_for_selection": False,
        "selection_condition": selection_condition,
        "loss_only_selection_warning": (
            "Do not treat lower MAE, FCMAE, SSL, or SupCon loss alone as proof of superior semantic learning."
            if stage_key in REPRESENTATION_ONLY_LOSS_STAGES
            else None
        ),
        "required_telemetry": list(PILOT_REQUIRED_TELEMETRY_KEYS),
        "runs": runs,
    }


def validate_pilot_plan(plan: dict, *, dataset_extraction_verified: bool = False) -> dict:
    """Validate a faster-convergence pilot plan fail-closed before execution."""
    if not isinstance(plan, dict):
        raise ValueError("Pilot plan must be a dict")
    if plan.get("unknown_test_samples_allowed_for_selection") is not False:
        raise ValueError("Unknown test samples must never be allowed for pilot hyperparameter selection")
    if plan.get("requires_shared_winning_recipe_across_conditions") is not True:
        raise ValueError("Pilot must select one shared winning recipe across original and foreground conditions")
    if plan.get("separate_from_full_production_osr_eval") is not True:
        raise ValueError("Pilot selection must remain separate from full production OSR evaluation")
    if not dataset_extraction_verified:
        raise PermissionError(
            "Faster-convergence pilot execution is blocked until dataset extraction and verification complete"
        )
    runs = plan.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Pilot plan must list at least one paired run pair")

    grouped: dict[tuple, dict[str, dict]] = {}
    for run in runs:
        part = run.get("selection_partition")
        if part in FORBIDDEN_SELECTION_PARTITIONS or part != "known_validation":
            raise ValueError(f"Invalid pilot selection_partition {part!r}; only 'known_validation' is allowed")
        key = (run["stage_key"], run["batch_strategy"], run["lr_multiplier"])
        grouped.setdefault(key, {})[run["condition"]] = run

    for key, pair in grouped.items():
        if set(pair.keys()) != {"original", "foreground"}:
            raise ValueError(f"Pilot entry {key} must include matched 'original' and 'foreground' runs")
        orig, fg = pair["original"], pair["foreground"]
        for field in ("peak_lr", "min_lr", "reference_batch_size", "paired_seed", "sample_exposure_budget"):
            if orig.get(field) != fg.get(field):
                raise ValueError(f"Pilot entry {key} mismatches {field} across conditions")
    return {"plan_valid": True, "paired_configurations": len(grouped), "total_runs": len(runs)}


def validate_pilot_record(record: dict) -> dict:
    """Validate a completed pilot run telemetry record for completeness and leakage guards."""
    if not isinstance(record, dict):
        raise ValueError("Pilot record must be a dict")
    missing = [k for k in PILOT_REQUIRED_TELEMETRY_KEYS if k not in record]
    if missing:
        raise ValueError(f"Pilot record missing required telemetry keys: {missing}")
    if record.get("selection_partition") in FORBIDDEN_SELECTION_PARTITIONS:
        raise ValueError("Unknown or test split cannot be used to select pilot hyperparameters")
    if record.get("stage_key") in REPRESENTATION_ONLY_LOSS_STAGES:
        qname = str(record.get("quality_metric_name", "")).lower()
        if any(tok in qname for tok in ("mae_loss", "fcmae_loss", "supcon_loss", "reconstruction_loss")):
            raise ValueError(
                "Pilot selection for pretraining/contrastive stages must use a stage-appropriate "
                "representation-quality measure, not training/reconstruction/SupCon loss alone"
            )
    if type(record["successful_optimizer_updates"]) is not int or record["successful_optimizer_updates"] < 1:
        raise ValueError("successful_optimizer_updates must be a positive integer")
    if type(record["wall_clock_seconds"]) not in (int, float) or not math.isfinite(record["wall_clock_seconds"]) or record["wall_clock_seconds"] <= 0:
        raise ValueError("wall_clock_seconds must be positive and finite")
    return {"record_valid": True}
