"""Architecture-aware optimization policy registry across all six OSR model families."""

from __future__ import annotations

import copy
import math

from .policy import (
    ADAMW_PROGRESSIVE_POLICY,
    DEFAULT_MAE_WARMUP_FRACTION,
    DEFAULT_MIN_LR_RATIO,
    DEFAULT_SUPCON_STAGE1_WARMUP_FRACTION,
    DEFAULT_SUPERVISED_WARMUP_FRACTION,
    MALLADI_2022_CAVEAT,
    OPTIMIZATION_POLICY_VERSION,
    RESNET_PROGRESSIVE_POLICY,
    validate_policy_spec,
)


PILOT_OPTIMIZATION_RECIPES: dict[str, dict] = {
    "vit_supcon_stage1": {
        "architecture": "vit_base_patch16_224",
        "stage": "supcon_stage1",
        "label": "ViT SupCon stage 1",
        "profiles": ["VIT-E1", "VIT-E2", "VIT-E3", "VIT-E4", "VIT-E5"],
        "status": "proposed_pilot_unverified",
        "optimizer": "adamw",
        "betas": [0.9, 0.999],
        "reference_batch_size": 128,
        "physical_contrastive_batch": {"classes_per_batch": 8, "samples_per_class": 4, "exposures": 32, "views": 64, "similarity_matrix": "64x64"},
        "accumulation_note": "accumulation=4 yields effective optimizer batch 128 without enlarging the 64x64 contrastive similarity matrix.",
        "primary_osr_feature": "768-D CLS (cls_final_layer_norm)",
        "diagnostic_only_feature": "128-D L2-normalized projection head embedding",
        "peak_lr": 2.5e-4,
        "min_lr_ratio": DEFAULT_MIN_LR_RATIO,
        "min_lr": 2.5e-6,
        "weight_decay": 0.05,
        "weight_decay_policy": "existing_vit_supcon_all_params_preserved",
        "warmup_fraction": DEFAULT_SUPCON_STAGE1_WARMUP_FRACTION,
        "warmup_policy": "approx_10pct_linear_warmup",
        "endpoint_mode": "inclusive_minus_one",
        "lr_scaling_rule": "sqrt",
        "progressive_batch_policy": "experimental_optional_accumulation_only_not_similarity_matrix",
        "progressive_policy_name": ADAMW_PROGRESSIVE_POLICY,
        "requires_lr_calibration": True,
        "recipe_path": "configs/recipes/vit_supcon_pilot.json",
        "notes": "Physical contrastive batch stays 8x4 subject to GPU VRAM assessment; accumulation never expands the similarity matrix.",
    },
    "vit_supcon_linear_probe": {
        "architecture": "vit_base_patch16_224",
        "stage": "supcon_linear_probe",
        "label": "ViT SupCon linear probe",
        "profiles": ["VIT-E1", "VIT-E2", "VIT-E3", "VIT-E4", "VIT-E5"],
        "status": "proposed_pilot_unverified",
        "optimizer": "adamw",
        "betas": [0.9, 0.999],
        "reference_batch_size": 128,
        "peak_lr": 1.0e-3,
        "min_lr_ratio": DEFAULT_MIN_LR_RATIO,
        "min_lr": 1.0e-5,
        "weight_decay": 0.0,
        "weight_decay_policy": "zero_weight_decay_linear_head_only",
        "warmup_fraction": DEFAULT_SUPERVISED_WARMUP_FRACTION,
        "warmup_policy": "approx_5pct_linear_warmup",
        "endpoint_mode": "inclusive_minus_one",
        "lr_scaling_rule": "sqrt",
        "progressive_batch_policy": "experimental_optional",
        "progressive_policy_name": ADAMW_PROGRESSIVE_POLICY,
        "requires_lr_calibration": True,
        "recipe_path": "configs/recipes/vit_supcon_pilot.json",
        "notes": "Encoder frozen in eval mode; optimizes Linear(768, K) head only.",
    },
    "hiera_mae": {
        "architecture": "hiera_base_224",
        "stage": "mae_pretrain",
        "label": "Hiera MAE",
        "profiles": ["HIERA-E1", "HIERA-E2", "HIERA-E3", "HIERA-E4", "HIERA-E5"],
        "status": "proposed_pilot_unverified",
        "optimizer": "adamw",
        "betas": [0.9, 0.95],
        "reference_batch_size": 128,
        "peak_lr": 7.5e-5,
        "min_lr_ratio": DEFAULT_MIN_LR_RATIO,
        "min_lr": 7.5e-7,
        "weight_decay": 0.05,
        "weight_decay_policy": "existing_hiera_mae_all_params_preserved",
        "warmup_fraction": DEFAULT_MAE_WARMUP_FRACTION,
        "warmup_policy": "approx_5pct_linear_warmup",
        "endpoint_mode": "inclusive_minus_one",
        "lr_scaling_rule": "sqrt",
        "progressive_batch_policy": "experimental_optional",
        "progressive_policy_name": ADAMW_PROGRESSIVE_POLICY,
        "requires_lr_calibration": True,
        "recipe_path": "configs/recipes/hiera_mae_pilot.json",
        "notes": "Preserves sparse MAE (q_pool=3, mask_ratio=0.60, decoder 512/8/16, padding-aware FP32 MSE). Betas (0.9, 0.95) candidate.",
    },
    "hiera_finetune": {
        "architecture": "hiera_base_224",
        "stage": "finetune",
        "label": "Hiera fine-tuning",
        "profiles": ["HIERA-E1", "HIERA-E2", "HIERA-E3", "HIERA-E4", "HIERA-E5"],
        "status": "proposed_pilot_unverified",
        "optimizer": "adamw",
        "betas": [0.9, 0.999],
        "reference_batch_size": 128,
        "peak_lr": 2.5e-4,
        "min_lr_ratio": DEFAULT_MIN_LR_RATIO,
        "min_lr": 2.5e-6,
        "weight_decay": 0.05,
        "weight_decay_policy": "existing_hiera_mae_all_params_preserved",
        "warmup_fraction": DEFAULT_SUPERVISED_WARMUP_FRACTION,
        "warmup_policy": "approx_5pct_linear_warmup",
        "endpoint_mode": "inclusive_minus_one",
        "lr_scaling_rule": "sqrt",
        "progressive_batch_policy": "experimental_optional",
        "progressive_policy_name": ADAMW_PROGRESSIVE_POLICY,
        "requires_lr_calibration": True,
        "recipe_path": "configs/recipes/hiera_mae_pilot.json",
        "notes": "Strict encoder transfer from completed Stage 1 MAE; all stages trainable end to end.",
    },
    "dinov3_ssl_gram": {
        "architecture": "dinov3_vitb16",
        "stage": "ssl_and_gram",
        "label": "DINOv3 SSL and Gram",
        "profiles": ["DINOV3-E1", "DINOV3-E2", "DINOV3-E3", "DINOV3-E4", "DINOV3-E5"],
        "status": "existing_reference_preserved",
        "optimizer": "adamw",
        "betas": [0.9, 0.999],
        "reference_batch_size": 32,
        "base_lr_at_1024": 1.0e-3,
        "peak_lr": 1.0e-3 * math.sqrt(32.0 / 1024.0),  # ~1.767767e-4 actual scaled LR
        "peak_lr_display": "1.77e-4 actual scaled LR (0.001 * sqrt(32/1024))",
        "min_lr_ratio": None,
        "min_lr": 1.0e-6,
        "weight_decay": "scheduled",
        "weight_decay_schedule": {"start": 0.04, "final": 0.4},
        "weight_decay_policy": "existing_exclusions_bias_norm_gamma_plus_cosine_schedule",
        "warmup_fraction": None,
        "warmup_policy": "existing_dinov3_warmup_steps_100_of_1000",
        "endpoint_mode": "dinov3_step",
        "lr_scaling_rule": "sqrt_wrt_1024",
        "preserved_schedules": [
            "layer_decay=0.9",
            "patch_lr_multiplier=0.2",
            "freeze_last_steps=10",
            "teacher_momentum=0.992->1.0",
            "teacher_temperature=0.04->0.07 (warmup=300)",
            "weight_decay=0.04->0.4",
            "koleo_loss micro_batch_size>=2",
        ],
        "progressive_batch_policy": "disabled_pending_stage_dependencies",
        "progressive_policy_name": None,
        "requires_lr_calibration": False,
        "recipe_path": "configs/dinov3.json",
        "notes": "Existing reference scaling exposed; progressive batch transitions NOT activated.",
    },
    "dinov3_linear_probe": {
        "architecture": "dinov3_vitb16",
        "stage": "linear_probe",
        "label": "DINOv3 linear probe",
        "profiles": ["DINOV3-E1", "DINOV3-E2", "DINOV3-E3", "DINOV3-E4", "DINOV3-E5"],
        "status": "existing_reference_preserved",
        "optimizer": "adamw",
        "betas": [0.9, 0.999],
        "reference_batch_size": 16,
        "peak_lr": 1.0e-3,
        "min_lr_ratio": 0.0,
        "min_lr": 0.0,
        "weight_decay": 0.0,
        "weight_decay_policy": "zero_weight_decay_linear_head_only",
        "warmup_fraction": 0.0,
        "warmup_policy": "existing_cosine_annealing_lr_epochs",
        "endpoint_mode": "inclusive_minus_one",
        "lr_scaling_rule": "none",
        "progressive_batch_policy": "disabled_legacy_preserved",
        "progressive_policy_name": None,
        "requires_lr_calibration": False,
        "recipe_path": "configs/dinov3.json",
        "notes": "Preserves existing CosineAnnealingLR(T_max=epochs) on frozen EMA teacher head.",
    },
    "convnextv2_fcmae": {
        "architecture": "convnextv2_base",
        "stage": "fcmae_pretrain",
        "label": "ConvNeXt V2 FCMAE",
        "profiles": ["CONVNEXTV2-E1", "CONVNEXTV2-E2", "CONVNEXTV2-E3", "CONVNEXTV2-E4", "CONVNEXTV2-E5"],
        "status": "proposed_pilot_unverified",
        "optimizer": "adamw",
        "betas": [0.9, 0.95],
        "reference_batch_size": 128,
        "peak_lr": 7.5e-5,
        "min_lr_ratio": DEFAULT_MIN_LR_RATIO,
        "min_lr": 7.5e-7,
        "weight_decay": 0.05,
        "weight_decay_policy": "existing_timm_param_groups_weight_decay",
        "warmup_fraction": DEFAULT_MAE_WARMUP_FRACTION,
        "warmup_policy": "approx_5pct_linear_warmup",
        "endpoint_mode": "inclusive_minus_one",
        "lr_scaling_rule": "sqrt",
        "progressive_batch_policy": "experimental_optional",
        "progressive_policy_name": ADAMW_PROGRESSIVE_POLICY,
        "requires_lr_calibration": True,
        "recipe_path": "configs/recipes/convnextv2_pilot.json",
        "notes": "Preserves FG-FCMAE foreground-weighted objective (b=0, target_normalization='foreground', mask_ratio=0.60) and AdamW betas (0.9, 0.95).",
    },
    "convnextv2_finetune": {
        "architecture": "convnextv2_base",
        "stage": "finetune",
        "label": "ConvNeXt V2 fine-tuning",
        "profiles": ["CONVNEXTV2-E1", "CONVNEXTV2-E2", "CONVNEXTV2-E3", "CONVNEXTV2-E4", "CONVNEXTV2-E5"],
        "status": "proposed_pilot_unverified",
        "optimizer": "adamw",
        "betas": [0.9, 0.999],
        "reference_batch_size": 128,
        "peak_lr": 2.5e-4,
        "min_lr_ratio": DEFAULT_MIN_LR_RATIO,
        "min_lr": 2.5e-6,
        "weight_decay": 0.05,
        "weight_decay_policy": "existing_timm_param_groups_weight_decay",
        "warmup_fraction": DEFAULT_SUPERVISED_WARMUP_FRACTION,
        "warmup_policy": "approx_5pct_linear_warmup",
        "endpoint_mode": "inclusive_minus_one",
        "lr_scaling_rule": "sqrt",
        "progressive_batch_policy": "experimental_optional",
        "progressive_policy_name": ADAMW_PROGRESSIVE_POLICY,
        "requires_lr_calibration": True,
        "recipe_path": "configs/recipes/convnextv2_pilot.json",
        "notes": "Preserves strict encoder transfer and AdamW betas (0.9, 0.999).",
    },
    "siglip2_finetune": {
        "architecture": "siglip2_base_patch16_224",
        "stage": "finetune",
        "label": "SigLIP 2 fine-tuning",
        "profiles": ["SIGLIP2-E1", "SIGLIP2-E2", "SIGLIP2-E3", "SIGLIP2-E4", "SIGLIP2-E5"],
        "status": "existing_reference_preserved",
        "optimizer": "adamw",
        "betas": [0.9, 0.999],
        "reference_batch_size": 32,
        "peak_lr": 1.0e-5,
        "min_lr_ratio": 0.10,
        "min_lr": 1.0e-6,
        "weight_decay": 0.01,
        "weight_decay_policy": "existing_timm_param_groups_weight_decay",
        "warmup_fraction": 0.10,
        "warmup_policy": "existing_siglip2_warmup_epochs_1_of_10",
        "endpoint_mode": "inclusive_minus_one",
        "lr_scaling_rule": "none",
        "progressive_batch_policy": "fixed_batch_recommended_initial",
        "progressive_policy_name": None,
        "requires_lr_calibration": False,
        "recipe_path": "configs/siglip2.json",
        "notes": "Fixed-batch fine-tuning retained as recommended initial policy; clip_grad_norm=1.0.",
    },
    "resnet50": {
        "architecture": "resnet50_v1_5",
        "stage": "supervised",
        "label": "ResNet-50",
        "profiles": ["RESNET-E1", "RESNET-E2", "RESNET-E3", "RESNET-E4", "RESNET-E5"],
        "status": "approved_software_verified_empirical_unverified",
        "optimizer": "sgd",
        "momentum": 0.9,
        "betas": None,
        "reference_batch_size": 256,
        "peak_lr": 0.1,
        "min_lr_ratio": 0.0,
        "min_lr": 0.0,
        "weight_decay": 0.0001,
        "weight_decay_policy": "existing_resnet50_sgd_all_params_preserved",
        "warmup_fraction": 5.0 / 90.0,
        "warmup_policy": "existing_resnet50_warmup_5_of_90_epochs",
        "endpoint_mode": "inclusive_minus_one",
        "lr_scaling_rule": "linear",
        "progressive_batch_policy": "authorized_preserved_unmodified",
        "progressive_policy_name": RESNET_PROGRESSIVE_POLICY,
        "requires_lr_calibration": False,
        "recipe_path": "configs/resnet50_adaptive.json",
        "notes": "Sole active ResNet-50 recipe (RD-011, 1-5:256, 6-48:256, 49-62:512, 63-90:1024, linear_noise_scale_v1). Historical fixed-batch configs/resnet50.json removed from active execution.",
    },
}


for _key, _spec in PILOT_OPTIMIZATION_RECIPES.items():
    validate_policy_spec(_spec)


def get_policy_recipe(stage_key: str) -> dict:
    if stage_key not in PILOT_OPTIMIZATION_RECIPES:
        raise KeyError(f"Unknown optimization policy key {stage_key!r}; valid: {sorted(PILOT_OPTIMIZATION_RECIPES)}")
    return copy.deepcopy(PILOT_OPTIMIZATION_RECIPES[stage_key])


def build_pilot_lr_sweep(stage_key: str, multipliers: tuple[float, ...] = (0.5, 1.0, 2.0)) -> list[dict]:
    """Return bounded candidate peak LR sweep entries (default 0.5x, 1.0x, 2.0x)."""
    spec = get_policy_recipe(stage_key)
    base_lr = float(spec["peak_lr"])
    min_ratio = spec["min_lr_ratio"]
    candidates = []
    for mult in multipliers:
        if type(mult) not in (int, float) or not math.isfinite(mult) or mult <= 0:
            raise ValueError(f"Sweep multiplier must be positive and finite, got {mult!r}")
        cand_lr = base_lr * float(mult)
        cand_min = (cand_lr * float(min_ratio)) if min_ratio is not None else float(spec["min_lr"])
        candidates.append({
            "stage_key": stage_key,
            "multiplier": float(mult),
            "peak_lr": cand_lr,
            "min_lr": cand_min,
            "reference_batch_size": spec["reference_batch_size"],
            "weight_decay": spec["weight_decay"],
            "optimizer": spec["optimizer"],
            "betas": spec["betas"],
            "momentum": spec.get("momentum"),
            "shared_across_conditions": True,
            "status": "proposed_pilot_unverified",
        })
    return candidates


def verify_shared_condition_parity(original_recipe: dict, foreground_recipe: dict) -> dict:
    """Fail closed if optimization settings diverge between original and foreground runs."""
    if original_recipe != foreground_recipe:
        keys = sorted(set(original_recipe) | set(foreground_recipe))
        diffs = [k for k in keys if original_recipe.get(k) != foreground_recipe.get(k)]
        raise ValueError(f"Controlled condition parity violated; differing optimization fields: {diffs}")
    return {"parity_ok": True, "checked_keys": sorted(original_recipe.keys())}


def export_policy_table() -> dict:
    """Return canonical JSON-serializable snapshot matching configs/optimization_policies.json."""
    return {
        "policy_version": OPTIMIZATION_POLICY_VERSION,
        "status": "pilot_recipes_proposed_not_empirically_verified",
        "seed_and_repeat_policy": {
            "master_seed": 42,
            "seed_derivation_version": 1,
            "initial_repeats": 1,
            "additional_repeats_reserved": 2,
            "max_supported_repeats": 3,
            "reserved_additional_repeat_seeds": [43, 44],
            "auto_launch_additional_repeats": False,
            "fixed_noise_atlas_master_seed": 42,
            "note": (
                "Universal single-seed initial policy across the six finalized architectures "
                "(30 primary runs: E1-E5 each). Repeat 1 uses master seed 42; reserved "
                "repeat labels 43 and 44 map deterministically through canonical SHA-256 "
                "seed derivation v1 and require separate researcher authorization. "
                "Superseded configs/resnet50.json, standalone ViT/Hiera supervised configs, "
                "and alternative pipelines have been removed from active execution."
            ),
        },
        "adamw_progressive_experimental_policy": {
            "name": ADAMW_PROGRESSIVE_POLICY,
            "phase_exposure_fractions": [
                {"exposure_fraction": 0.60, "batch_multiplier": 1},
                {"exposure_fraction": 0.20, "batch_multiplier": 2},
                {"exposure_fraction": 0.20, "batch_multiplier": 4},
            ],
            "lr_scaling_formula": "scaled_lr = cosine_reference_lr * sqrt(current_effective_batch / reference_effective_batch)",
            "mutates_adamw_betas_or_eps": False,
            "caveat": MALLADI_2022_CAVEAT,
        },
        "resnet50_authorized_policy": {
            "name": RESNET_PROGRESSIVE_POLICY,
            "status": "sole_active_production_recipe",
            "source_module": "src/resnet50/schedule.py",
            "config_path": "configs/resnet50_adaptive.json",
        },
        "default_warmup_policy": {
            "supervised_and_mae_fraction": DEFAULT_SUPERVISED_WARMUP_FRACTION,
            "supcon_stage1_fraction": DEFAULT_SUPCON_STAGE1_WARMUP_FRACTION,
            "dinov3_and_siglip2": "retained_existing",
            "resnet50": "retained_existing_5_of_90_epochs",
        },
        "default_min_lr_ratio_new_recipes": DEFAULT_MIN_LR_RATIO,
        "pilot_lr_sweep_multipliers": [0.5, 1.0, 2.0],
        "recipes": copy.deepcopy(PILOT_OPTIMIZATION_RECIPES),
    }
