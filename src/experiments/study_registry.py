"""Single canonical experiment registry for the six finalized OSR architectures (30 runs).

Enforces:
- Exactly 6 architectures.
- Exactly 1 finalized training pipeline per architecture.
- Exactly 5 preprocessing experiments (E1-E5) per architecture = 30 primary runs.
- Master seed 42 and initial repeat count 1.
- Superseded experiment IDs and alternative training objectives are explicitly blocked.
- Unimplemented architecture-specific E1-E5 preprocessing adapters fail closed rather
  than silently substituting square stretching or an unrelated condition.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from osr.config import METHODS as OSR_METHODS
from standard_vit.repro import (
    INITIAL_REPEATS,
    MASTER_SEED,
    RESERVED_ADDITIONAL_REPEAT_SEEDS,
    SEED_DERIVATION_VERSION,
    repeat_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = REPO_ROOT / "configs" / "experiment_registry.json"

CONDITIONS: tuple[str, ...] = ("E1", "E2", "E3", "E4", "E5")

CONDITION_DESCRIPTIONS: dict[str, str] = {
    "E1": "Complete original photograph with conventional architecture-specific preprocessing",
    "E2": "Complete original photograph with aspect-ratio-preserving preprocessing and dimension bucketing",
    "E3": "Original RGB within the native foreground tight rectangle, retaining natural local background",
    "E4": "Extracted foreground with a constant black background",
    "E5": "Extracted foreground composited onto the approved fixed class-specific binary noise background",
}

SIGLIP2_PRETRAINED_CHECKPOINT = "google/siglip2-base-patch16-224"
SIGLIP2_PRETRAINED_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
SIGLIP2_PRETRAINED_SHA256 = "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b"

# Exactly six finalized architectures, each with ONE approved training pipeline.
ARCHITECTURES: dict[str, dict[str, Any]] = {
    "vit": {
        "order": 1,
        "display_name": "ViT-B/16",
        "prefix": "VIT",
        "model_id": "vit_base_patch16_224",
        "training_pipeline": "supcon_two_stage",
        "initialization": "scratch",
        "optimizer": "adamw",
        "optimization_policy_keys": ["vit_supcon_stage1", "vit_supcon_linear_probe"],
        "config_path": "configs/vit_supcon.json",
        "recipe_path": "configs/recipes/vit_supcon_pilot.json",
        "recipe_status": "pilot_candidate_pending_approval",
        "runner_cli": "scripts/vit_supcon.py",
        "osr_representation": "768-D native CLS token (128-D projection diagnostic-only)",
        "evaluation_protocol": "common_original_and_foreground_s01_s08_v1",
        "progressive_batch_status": "optional_accumulation_only_never_expands_similarity_matrix",
        "preprocessing_support": {
            "E1": {"status": "implemented_ready_pending_production_data", "legacy_view": "original", "adapter": "fixed_224_letterbox_distinct_from_e2"},
            "E2": {"status": "implemented_ready_pending_production_data", "legacy_view": "E2", "adapter": "dynamic_stride16_bucketed_full_image"},
            "E3": {"status": "implemented_ready_pending_production_data", "legacy_view": "E3", "adapter": "dynamic_stride16_tight_rect_natural"},
            "E4": {"status": "implemented_ready_pending_production_data", "legacy_view": "foreground", "adapter": "dynamic_stride16_fg_black_matched_to_e3_e5"},
            "E5": {"status": "implemented_ready_pending_production_data", "legacy_view": "E5", "adapter": "dynamic_stride16_fg_class_noise_atlas"},
        },
        "paired_run_prefix": "vit_supcon:scratch",
        "checkpoint_root_template": "{run_root}/vit_supcon/scratch/trial-{trial:03}/{exp_id}",
        "gpu_verification_status": "pending",
        "stages": [
            {
                "stage_id": "supcon_stage1",
                "consumes_stage": None,
                "artifact_role": "intermediate_backbone_checkpoint",
                "checkpoint_subdir": "stage1",
                "description": "Two-view canonical SupCon on scratch ViT-B/16 with 128-D projection head (FP32 loss)",
            },
            {
                "stage_id": "linear_probe",
                "consumes_stage": "supcon_stage1",
                "artifact_role": "final_primary_model",
                "checkpoint_subdir": "stage2",
                "description": "Frozen Stage 1 backbone (.eval) + trainable Linear(768, K) head with cross-entropy",
            },
        ],
        "legacy_aliases": {
            "E1": ["VIT-SUPCON-ORIGINAL", "VIT-E01"],
            "E4": ["VIT-SUPCON-FOREGROUND", "VIT-E02"],
        },
    },
    "hiera": {
        "order": 2,
        "display_name": "Hiera-Base",
        "prefix": "HIERA",
        "model_id": "hiera_base_224",
        "training_pipeline": "mae_two_stage",
        "initialization": "scratch",
        "optimizer": "adamw",
        "optimization_policy_keys": ["hiera_mae", "hiera_finetune"],
        "config_path": "configs/hiera_mae.json",
        "recipe_path": "configs/recipes/hiera_mae_pilot.json",
        "recipe_status": "pilot_candidate_pending_approval",
        "runner_cli": "scripts/hiera_mae.py",
        "osr_representation": "768-D native pooled hierarchical representation",
        "evaluation_protocol": "common_original_and_foreground_s01_s08_v1",
        "progressive_batch_status": "experimental_optional_not_enabled",
        "preprocessing_support": {
            "E1": {"status": "implemented_ready_pending_production_data", "legacy_view": "original", "adapter": "fixed_224_letterbox_distinct_from_e2"},
            "E2": {"status": "implemented_ready_pending_production_data", "legacy_view": "E2", "adapter": "dynamic_stride32_bucketed_full_image"},
            "E3": {"status": "implemented_ready_pending_production_data", "legacy_view": "E3", "adapter": "dynamic_stride32_tight_rect_natural"},
            "E4": {"status": "implemented_ready_pending_production_data", "legacy_view": "foreground", "adapter": "dynamic_stride32_fg_black_matched_to_e3_e5"},
            "E5": {"status": "implemented_ready_pending_production_data", "legacy_view": "E5", "adapter": "dynamic_stride32_fg_class_noise_atlas"},
        },
        "paired_run_prefix": "hiera_mae:scratch",
        "checkpoint_root_template": "{run_root}/hiera_mae/scratch/trial-{trial:03}/{exp_id}",
        "gpu_verification_status": "pending",
        "stages": [
            {
                "stage_id": "mae_pretrain",
                "consumes_stage": None,
                "artifact_role": "intermediate_backbone_checkpoint",
                "checkpoint_subdir": "stage1",
                "description": "Sparse hierarchical MAE (q_pool=3, mask_ratio=0.60, padding-aware FP32 MSE over valid content)",
            },
            {
                "stage_id": "finetune",
                "consumes_stage": "mae_pretrain",
                "artifact_role": "final_primary_model",
                "checkpoint_subdir": "stage2",
                "description": "Strict Stage 1 encoder transfer into HieraBase224Classifier(K) + end-to-end supervised fine-tuning",
            },
        ],
        "legacy_aliases": {
            "E1": ["HIERA-MAE-ORIGINAL", "HIERA-ORIGINAL"],
            "E4": ["HIERA-MAE-FOREGROUND", "HIERA-FOREGROUND"],
        },
    },
    "dinov3": {
        "order": 3,
        "display_name": "DINOv3 ViT-B/16",
        "prefix": "DINOV3",
        "model_id": "dinov3_vitb16",
        "training_pipeline": "dinov3_ssl_gram_linear",
        "initialization": "scratch",
        "optimizer": "adamw",
        "optimization_policy_keys": ["dinov3_ssl_gram", "dinov3_linear_probe"],
        "config_path": "configs/dinov3.json",
        "recipe_path": "configs/dinov3.json",
        "recipe_status": "existing_reference_preserved",
        "runner_cli": "scripts/dinov3.py",
        "osr_representation": "768-D normalized final CLS token (frozen EMA teacher)",
        "evaluation_protocol": "common_original_and_foreground_s01_s08_v1",
        "progressive_batch_status": "disabled_pending_stage_dependencies",
        "preprocessing_support": {
            "E1": {"status": "implemented_ready_pending_production_data", "legacy_view": "original", "adapter": "multicrop_224_distinct_from_e2"},
            "E2": {"status": "implemented_ready_pending_production_data", "legacy_view": "E2", "adapter": "dynamic_stride16_bucketed_multicrop_full_image"},
            "E3": {"status": "implemented_ready_pending_production_data", "legacy_view": "E3", "adapter": "dynamic_stride16_tight_rect_multicrop_natural"},
            "E4": {"status": "implemented_ready_pending_production_data", "legacy_view": "foreground", "adapter": "dynamic_stride16_fg_black_multicrop_matched"},
            "E5": {"status": "implemented_ready_pending_production_data", "legacy_view": "E5", "adapter": "dynamic_stride16_fg_class_noise_multicrop_atlas"},
        },
        "paired_run_prefix": "dinov3",
        "checkpoint_root_template": "{run_root}/dinov3/repeat-{repeat}/{exp_id}",
        "gpu_verification_status": "pending",
        "stages": [
            {
                "stage_id": "ssl",
                "consumes_stage": None,
                "artifact_role": "intermediate_backbone_checkpoint",
                "checkpoint_subdir": "ssl",
                "description": "DINO + iBOT + KoLeo self-supervised training with EMA teacher and scheduled WD/temp/momentum",
            },
            {
                "stage_id": "gram",
                "consumes_stage": "ssl",
                "artifact_role": "intermediate_backbone_checkpoint",
                "checkpoint_subdir": "gram",
                "description": "Gram anchoring initialized from completed SSL teacher and student",
            },
            {
                "stage_id": "linear_probe",
                "consumes_stage": "gram",
                "artifact_role": "final_primary_model",
                "checkpoint_subdir": "linear/gram",
                "description": "Frozen EMA teacher from completed Gram stage + trainable K-way linear head",
            },
        ],
        "legacy_aliases": {
            "E1": ["DINOv3-E1"],
            "E4": ["DINOv3-E2"],
        },
    },
    "convnextv2": {
        "order": 4,
        "display_name": "ConvNeXt V2-Base",
        "prefix": "CONVNEXTV2",
        "model_id": "convnextv2_base",
        "training_pipeline": "fg_fcmae_two_stage",
        "initialization": "scratch",
        "optimizer": "adamw",
        "optimization_policy_keys": ["convnextv2_fcmae", "convnextv2_finetune"],
        "config_path": "configs/convnextv2.json",
        "recipe_path": "configs/recipes/convnextv2_pilot.json",
        "recipe_status": "pilot_candidate_pending_approval",
        "runner_cli": "scripts/convnextv2.py",
        "osr_representation": "1024-D global-average-pooled + affine LayerNorm embedding",
        "evaluation_protocol": "common_original_and_foreground_s01_s08_v1",
        "progressive_batch_status": "experimental_optional_not_enabled",
        "preprocessing_support": {
            "E1": {"status": "implemented_ready_pending_production_data", "legacy_view": "original", "adapter": "bucket_dataset_224_distinct_from_e2"},
            "E2": {"status": "implemented_ready_pending_production_data", "legacy_view": "E2", "adapter": "dynamic_stride32_bucketed_full_image"},
            "E3": {"status": "implemented_ready_pending_production_data", "legacy_view": "E3", "adapter": "dynamic_stride32_tight_rect_natural"},
            "E4": {"status": "implemented_ready_pending_production_data", "legacy_view": "foreground", "adapter": "dynamic_stride32_fg_black_matched_to_e3_e5"},
            "E5": {"status": "implemented_ready_pending_production_data", "legacy_view": "E5", "adapter": "dynamic_stride32_fg_class_noise_atlas"},
        },
        "paired_run_prefix": "convnextv2",
        "checkpoint_root_template": "{run_root}/convnextv2/repeat-{repeat}/{exp_id}",
        "gpu_verification_status": "pending",
        "stages": [
            {
                "stage_id": "fcmae_pretrain",
                "consumes_stage": None,
                "artifact_role": "intermediate_backbone_checkpoint",
                "checkpoint_subdir": "pretrain",
                "description": "Foreground-aware FCMAE (foreground_weighted, background_weight=0.0, target_normalization=foreground, mask_ratio=0.60)",
            },
            {
                "stage_id": "finetune",
                "consumes_stage": "fcmae_pretrain",
                "artifact_role": "final_primary_model",
                "checkpoint_subdir": "finetune",
                "description": "Strict spatial encoder transfer from completed FG-FCMAE + end-to-end supervised fine-tuning",
            },
        ],
        "legacy_aliases": {
            "E1": ["CNX-E01"],
            "E4": ["CNX-E02"],
        },
    },
    "siglip2": {
        "order": 5,
        "display_name": "SigLIP 2 Base/16",
        "prefix": "SIGLIP2",
        "model_id": "siglip2_base_patch16_224",
        "training_pipeline": "siglip2_frozen_text_sigmoid_finetune",
        "initialization": {
            "strategy": "pretrained",
            "checkpoint": SIGLIP2_PRETRAINED_CHECKPOINT,
            "revision": SIGLIP2_PRETRAINED_REVISION,
            "weights_sha256": SIGLIP2_PRETRAINED_SHA256,
        },
        "optimizer": "adamw",
        "optimization_policy_keys": ["siglip2_finetune"],
        "config_path": "configs/siglip2.json",
        "recipe_path": "configs/siglip2.json",
        "recipe_status": "existing_reference_preserved",
        "runner_cli": "scripts/siglip2.py",
        "osr_representation": "768-D native multi-head attention pooled visual embedding (plus unit-L2 alignment export)",
        "evaluation_protocol": "common_original_and_foreground_s01_s08_and_vlm_scores_v1",
        "progressive_batch_status": "fixed_batch_recommended_initial",
        "preprocessing_support": {
            "E1": {"status": "implemented_ready_pending_production_data", "legacy_view": "original", "adapter": "fixed_224_letterbox_distinct_from_e2"},
            "E2": {"status": "implemented_ready_pending_production_data", "legacy_view": "E2", "adapter": "dynamic_stride16_bucketed_full_image_pos_interp"},
            "E3": {"status": "implemented_ready_pending_production_data", "legacy_view": "E3", "adapter": "dynamic_stride16_tight_rect_natural_pos_interp"},
            "E4": {"status": "implemented_ready_pending_production_data", "legacy_view": "foreground", "adapter": "dynamic_stride16_fg_black_matched_to_e3_e5"},
            "E5": {"status": "implemented_ready_pending_production_data", "legacy_view": "E5", "adapter": "dynamic_stride16_fg_class_noise_atlas_pos_interp"},
        },
        "paired_run_prefix": "siglip2",
        "checkpoint_root_template": "{run_root}/siglip2/repeat-{repeat}/{exp_id}",
        "gpu_verification_status": "pending",
        "stages": [
            {
                "stage_id": "cache_text",
                "consumes_stage": None,
                "artifact_role": "shared_frozen_text_cache",
                "checkpoint_subdir": "text_cache",
                "description": "Compute and verify frozen Gemma/text-tower embeddings ('A photo of a {class_name}.')",
            },
            {
                "stage_id": "finetune",
                "consumes_stage": "cache_text",
                "artifact_role": "final_primary_model",
                "checkpoint_subdir": "finetune",
                "description": "Fine-tune vision encoder + logit_scale/logit_bias with image-text sigmoid BCE over cached text bank",
            },
        ],
        "legacy_aliases": {
            "E1": ["SIGLIP2-E01"],
            "E4": ["SIGLIP2-E02"],
        },
    },
    "resnet50": {
        "order": 6,
        "display_name": "ResNet-50 V1.5",
        "prefix": "RESNET",
        "model_id": "resnet50",
        "training_pipeline": "resnet50_adaptive_sgd",
        "initialization": "scratch",
        "optimizer": "sgd",
        "optimization_policy_keys": ["resnet50"],
        "config_path": "configs/resnet50_adaptive.json",
        "recipe_path": "configs/resnet50_adaptive.json",
        "recipe_status": "approved_software_verified_empirical_unverified",
        "runner_cli": "scripts/resnet50.py",
        "osr_representation": "2048-D native adaptive average pool embedding",
        "evaluation_protocol": "common_original_and_foreground_s01_s08_v1",
        "progressive_batch_status": "adaptive_progressive_cosine_v1_active_only",
        "preprocessing_support": {
            "E1": {"status": "implemented_ready_pending_production_data", "legacy_view": "E1", "adapter": "conventional_256_center_crop_224_distinct_from_e2"},
            "E2": {"status": "implemented_ready_pending_production_data", "legacy_view": "E2", "adapter": "dynamic_bucketed_full_image"},
            "E3": {"status": "implemented_ready_pending_production_data", "legacy_view": "E3", "adapter": "dynamic_tight_rect_natural"},
            "E4": {"status": "implemented_ready_pending_production_data", "legacy_view": "E4", "adapter": "dynamic_fg_black_matched_to_e3_e5"},
            "E5": {"status": "implemented_ready_pending_production_data", "legacy_view": "E5", "adapter": "dynamic_fg_class_noise_atlas"},
        },
        "paired_run_prefix": "resnet50-dynamic-v2",
        "checkpoint_root_template": "{run_root}/resnet50/repeat-{repeat}/{exp_id}",
        "gpu_verification_status": "pending",
        "stages": [
            {
                "stage_id": "train",
                "consumes_stage": None,
                "artifact_role": "final_primary_model",
                "checkpoint_subdir": "train",
                "description": "90-epoch SGD (mom=0.9, wd=1e-4, ref_lr=0.1, 5 warmup, adaptive B=256->512->1024, b=32)",
            },
        ],
        "legacy_aliases": {
            "E1": ["RESNET-E1-v2", "RESNET-ORIGINAL"],
            "E2": ["RESNET-E2-v2"],
            "E3": ["RESNET-E3-v2"],
            "E4": ["RESNET-E4-v2", "RESNET-FOREGROUND"],
            "E5": ["RESNET-E5-v2"],
        },
    },
}

INFERENCE_ONLY_REFERENCES: dict[str, dict[str, Any]] = {
    "SIGLIP2-PRETRAINED": {
        "architecture": "siglip2",
        "model_id": "siglip2_base_patch16_224",
        "checkpoint": SIGLIP2_PRETRAINED_CHECKPOINT,
        "revision": SIGLIP2_PRETRAINED_REVISION,
        "weights_sha256": SIGLIP2_PRETRAINED_SHA256,
        "training_allowed": False,
        "role": "inference_only_reference_evaluation",
    }
}

# Every superseded or discarded identifier mapped to its migration / rejection message.
SUPERSEDED_IDS: dict[str, str] = {
    "VIT-E01": "Superseded standalone supervised ViT-B/16 cross-entropy; use canonical VIT-E1 (two-stage SupCon).",
    "VIT-E02": "Superseded standalone supervised ViT-B/16 cross-entropy; use canonical VIT-E4 (two-stage SupCon).",
    "VIT-F01": "Discarded pretrained fallback ViT-B/16 experiment; excluded from finalized 30-run study.",
    "VIT-F02": "Discarded pretrained fallback ViT-B/16 experiment; excluded from finalized 30-run study.",
    "VIT-BENCHMARK": "Optional non-ImageNet benchmark excluded from finalized 30-run study.",
    "VIT-SUPCON-ORIGINAL": "Migrated to canonical experiment ID VIT-E1 (prevent incompatible checkpoint reuse).",
    "VIT-SUPCON-FOREGROUND": "Migrated to canonical experiment ID VIT-E4 (prevent incompatible checkpoint reuse).",
    "HIERA-ORIGINAL": "Superseded standalone supervised-from-scratch Hiera; use canonical HIERA-E1 (two-stage sparse MAE).",
    "HIERA-FOREGROUND": "Superseded standalone supervised-from-scratch Hiera; use canonical HIERA-E4 (two-stage sparse MAE).",
    "HIERA-MAE-ORIGINAL": "Migrated to canonical experiment ID HIERA-E1 (prevent incompatible checkpoint reuse).",
    "HIERA-MAE-FOREGROUND": "Migrated to canonical experiment ID HIERA-E4 (prevent incompatible checkpoint reuse).",
    "DINOv3-E1": "Migrated to canonical experiment ID DINOV3-E1 (prevent incompatible checkpoint reuse).",
    "DINOv3-E2": "Migrated to canonical experiment ID DINOV3-E4 (foreground condition is E4, not E2).",
    "CNX-E01": "Migrated to canonical experiment ID CONVNEXTV2-E1 (FG-FCMAE only).",
    "CNX-E02": "Migrated to canonical experiment ID CONVNEXTV2-E4 (FG-FCMAE only; foreground condition is E4).",
    "SIGLIP2-E01": "Migrated to canonical experiment ID SIGLIP2-E1 (prevent incompatible checkpoint reuse).",
    "SIGLIP2-E02": "Migrated to canonical experiment ID SIGLIP2-E4 (foreground condition is E4, not E2).",
    "RESNET-ORIGINAL": "Superseded legacy fixed-batch ResNet-50 profile; use canonical RESNET-E1 (adaptive SGD).",
    "RESNET-FOREGROUND": "Superseded legacy fixed-batch ResNet-50 profile; use canonical RESNET-E4 (adaptive SGD).",
    "RESNET-E1-v2": "Migrated to canonical experiment ID RESNET-E1 (adaptive recipe active only).",
    "RESNET-E2-v2": "Migrated to canonical experiment ID RESNET-E2 (adaptive recipe active only).",
    "RESNET-E3-v2": "Migrated to canonical experiment ID RESNET-E3 (adaptive recipe active only).",
    "RESNET-E4-v2": "Migrated to canonical experiment ID RESNET-E4 (adaptive recipe active only).",
    "RESNET-E5-v2": "Migrated to canonical experiment ID RESNET-E5 (adaptive recipe active only).",
    "dinov3_vits16": "Removed alternative backbone size; only dinov3_vitb16 is retained.",
    "standard_fcmae": "Removed alternative reconstruction objective; only foreground_weighted (b=0, target_normalization=foreground) is active.",
    "supervised-only": "Removed ConvNeXt V2 supervised-only alternative; only FG-FCMAE -> finetune is active.",
}


def build_experiment_entry(arch_key: str, condition: str, *, repeat: int = INITIAL_REPEATS) -> dict[str, Any]:
    arch = ARCHITECTURES[arch_key]
    exp_id = f"{arch['prefix']}-{condition}"
    prep = arch["preprocessing_support"][condition]
    # Paired run prefix is architecture-scoped (NEVER includes exp_id) so E1-E5 within
    # an architecture share identical derived global seed, initialization, and paired draws.
    paired_prefix = arch["paired_run_prefix"]
    trial = repeat - 1
    ckpt_dir = arch["checkpoint_root_template"].format(run_root="{run_root}", repeat=repeat, trial=trial, exp_id=exp_id)
    return {
        "experiment_id": exp_id,
        "architecture": arch_key,
        "display_name": arch["display_name"],
        "model_id": arch["model_id"],
        "condition": condition,
        "condition_description": CONDITION_DESCRIPTIONS[condition],
        "training_pipeline": arch["training_pipeline"],
        "initialization": copy.deepcopy(arch["initialization"]),
        "shared_initialization_group": f"{paired_prefix}:repeat-{repeat}",
        "master_seed": MASTER_SEED,
        "seed_derivation_version": SEED_DERIVATION_VERSION,
        "repeat": repeat,
        "seed_policy": repeat_policy(repeat, run_prefix=paired_prefix),
        "optimizer": arch["optimizer"],
        "optimization_policy_keys": list(arch["optimization_policy_keys"]),
        "config_path": arch["config_path"],
        "recipe_path": arch["recipe_path"],
        "recipe_status": arch["recipe_status"],
        "progressive_batch_status": arch["progressive_batch_status"],
        "runner_cli": arch["runner_cli"],
        "stages": copy.deepcopy(arch["stages"]),
        "checkpoint_dir_template": ckpt_dir,
        "class_split_identity": "shared_approved_class_split_sha256",
        "cohort_identity": "shared_approved_cohort_sha256",
        "evaluation_protocol": arch["evaluation_protocol"],
        "osr_representation": arch["osr_representation"],
        "osr_methods": list(OSR_METHODS),
        "preprocessing_status": prep["status"],
        "preprocessing_adapter": prep.get("adapter"),
        "preprocessing_dependency": prep.get("dependency"),
        "gpu_verification_status": arch["gpu_verification_status"],
        "legacy_aliases": list(arch["legacy_aliases"].get(condition, [])),
        "independent_initialization_required": True,
        "cross_condition_warm_start_forbidden": True,
    }


def export_registry(*, repeat: int = INITIAL_REPEATS) -> dict[str, Any]:
    experiments: dict[str, dict[str, Any]] = {}
    for arch_key in sorted(ARCHITECTURES, key=lambda k: ARCHITECTURES[k]["order"]):
        for condition in CONDITIONS:
            entry = build_experiment_entry(arch_key, condition, repeat=repeat)
            experiments[entry["experiment_id"]] = entry
    return {
        "schema": 1,
        "registry_version": "2.0",
        "status": "finalized_six_architectures_30_runs",
        "master_seed": MASTER_SEED,
        "seed_derivation_version": SEED_DERIVATION_VERSION,
        "initial_repeats": INITIAL_REPEATS,
        "reserved_additional_repeat_seeds": list(RESERVED_ADDITIONAL_REPEAT_SEEDS),
        "architecture_count": len(ARCHITECTURES),
        "conditions_per_architecture": len(CONDITIONS),
        "total_primary_runs": len(experiments),
        "conditions": copy.deepcopy(CONDITION_DESCRIPTIONS),
        "osr_methods": list(OSR_METHODS),
        "architectures": copy.deepcopy(ARCHITECTURES),
        "experiments": experiments,
        "inference_only_references": copy.deepcopy(INFERENCE_ONLY_REFERENCES),
        "superseded_ids": copy.deepcopy(SUPERSEDED_IDS),
    }


def validate_registry(registry: dict[str, Any] | None = None) -> dict[str, Any]:
    data = export_registry() if registry is None else registry
    if data.get("architecture_count") != 6 or len(data.get("architectures", {})) != 6:
        raise ValueError("Canonical registry must define exactly 6 architectures")
    if data.get("conditions_per_architecture") != 5:
        raise ValueError("Canonical registry must define exactly 5 conditions per architecture")
    experiments = data.get("experiments", {})
    if data.get("total_primary_runs") != 30 or len(experiments) != 30:
        raise ValueError(f"Canonical registry must contain exactly 30 primary runs, got {len(experiments)}")
    if data.get("master_seed") != 42 or data.get("initial_repeats") != 1:
        raise ValueError("Canonical registry must use master_seed=42 and initial_repeats=1")
    expected_ids = {
        f"{arch['prefix']}-{cond}"
        for arch in ARCHITECTURES.values()
        for cond in CONDITIONS
    }
    if set(experiments) != expected_ids:
        raise ValueError(f"Registry experiment IDs mismatch: missing={sorted(expected_ids - set(experiments))}, extra={sorted(set(experiments) - expected_ids)}")
    for exp_id, entry in experiments.items():
        if entry["experiment_id"] != exp_id or entry["master_seed"] != 42:
            raise ValueError(f"Invalid experiment entry {exp_id}")
        stages = entry["stages"]
        if not stages or stages[-1]["artifact_role"] != "final_primary_model":
            raise ValueError(f"Experiment {exp_id} must terminate with exactly one final_primary_model stage")
        final_count = sum(1 for s in stages if s["artifact_role"] == "final_primary_model")
        if final_count != 1:
            raise ValueError(f"Experiment {exp_id} defines {final_count} final_primary_model stages (expected 1)")
        for idx, stage in enumerate(stages):
            if idx == 0 and stage["consumes_stage"] is not None:
                raise ValueError(f"First stage of {exp_id} must not consume a prior stage")
            if idx > 0 and stage["consumes_stage"] != stages[idx - 1]["stage_id"]:
                raise ValueError(f"Stage chain broken in {exp_id}: {stage['stage_id']}")
    overlap = set(experiments) & set(data.get("superseded_ids", {}))
    if overlap:
        raise ValueError(f"Experiment IDs cannot also appear in superseded_ids: {sorted(overlap)}")
    return {
        "valid": True,
        "architecture_count": 6,
        "conditions_per_architecture": 5,
        "total_primary_runs": 30,
        "master_seed": 42,
        "initial_repeats": 1,
        "fully_e1_e5_ready_architectures": [
            k for k, a in ARCHITECTURES.items()
            if all(a["preprocessing_support"][c]["status"] == "implemented_ready_pending_production_data" for c in CONDITIONS)
        ],
        "pending_e1_e5_adapter_experiments": sorted(
            exp_id for exp_id, e in experiments.items()
            if e["preprocessing_status"] == "pending_adapter_implementation"
        ),
    }


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate_registry(data)
    return data


def resolve_experiment(experiment_id: str, *, repeat: int = INITIAL_REPEATS, registry: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve one canonical experiment ID; fail closed on superseded or unknown IDs."""
    if experiment_id in INFERENCE_ONLY_REFERENCES:
        raise PermissionError(
            f"{experiment_id!r} is strictly an inference-only reference checkpoint and cannot launch training."
        )
    if experiment_id in SUPERSEDED_IDS:
        raise ValueError(f"Superseded/blocked experiment ID {experiment_id!r}: {SUPERSEDED_IDS[experiment_id]}")
    data = export_registry(repeat=repeat) if registry is None else registry
    if experiment_id not in data["experiments"]:
        raise ValueError(
            f"Unknown experiment ID {experiment_id!r}; expected one of the 30 canonical IDs "
            f"(VIT-E1..E5, HIERA-E1..E5, DINOV3-E1..E5, CONVNEXTV2-E1..E5, SIGLIP2-E1..E5, RESNET-E1..E5)."
        )
    entry = copy.deepcopy(data["experiments"][experiment_id])
    if repeat != entry["repeat"]:
        entry["repeat"] = repeat
        paired_prefix = ARCHITECTURES[entry["architecture"]]["paired_run_prefix"]
        entry["seed_policy"] = repeat_policy(repeat, run_prefix=paired_prefix)
        entry["shared_initialization_group"] = f"{paired_prefix}:repeat-{repeat}"
        entry["checkpoint_dir_template"] = ARCHITECTURES[entry["architecture"]]["checkpoint_root_template"].format(
            run_root="{run_root}", repeat=repeat, trial=repeat - 1, exp_id=experiment_id
        )
    return entry


def plan_study(
    *,
    architecture: str | None = None,
    experiment: str | None = None,
    condition: str | None = None,
    repeat: int = INITIAL_REPEATS,
) -> dict[str, Any]:
    registry = export_registry(repeat=repeat)
    validate_registry(registry)
    if experiment is not None:
        selected = [resolve_experiment(experiment, repeat=repeat, registry=registry)]
    else:
        if architecture is not None and architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture {architecture!r}; valid: {sorted(ARCHITECTURES)}")
        if condition is not None and condition not in CONDITIONS:
            raise ValueError(f"Unknown condition {condition!r}; valid: {CONDITIONS}")
        selected = [
            entry for entry in registry["experiments"].values()
            if (architecture is None or entry["architecture"] == architecture)
            and (condition is None or entry["condition"] == condition)
        ]
    return {
        "schema": 1,
        "registry_version": registry["registry_version"],
        "execution_mode": "sequential_single_gpu_one_parent_run_per_experiment",
        "concurrent_gpu_jobs_allowed": False,
        "master_seed": MASTER_SEED,
        "repeat": repeat,
        "initial_repeats_policy": INITIAL_REPEATS,
        "architecture_count": len({e["architecture"] for e in selected}),
        "planned_runs": len(selected),
        "total_registry_runs": registry["total_primary_runs"],
        "runs": selected,
    }
