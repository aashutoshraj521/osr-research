"""Configuration and recipe validation for two-stage ViT-B/16 SupCon."""

from __future__ import annotations

import json
import math
from pathlib import Path

from standard_vit.config import VIT_MODEL, read_json


DEFAULT_PROFILES_PATH = Path(__file__).resolve().parents[2] / "configs" / "vit_supcon.json"
DEFAULT_RECIPE_TEMPLATE = Path(__file__).resolve().parents[2] / "configs" / "vit_supcon_recipe.template.json"
TRAINING_STRATEGY = "supcon_two_stage"
SUPCON_PROFILES = ("VIT-E1", "VIT-E2", "VIT-E3", "VIT-E4", "VIT-E5")
IMPLEMENTED_SUPCON_PROFILES = ("VIT-E1", "VIT-E4")
PENDING_ADAPTER_PROFILES = frozenset({"VIT-E2", "VIT-E3", "VIT-E5"})
AUGMENTATION_POLICIES = ("reference", "candidate_strong")
SAMPLER_MODES = ("class_balanced", "standard_shuffle")
RARE_CLASS_POLICIES = ("report_and_fail", "allow_partial_no_oversample")


def load_profiles(path: Path = DEFAULT_PROFILES_PATH) -> dict[str, dict]:
    spec = read_json(path)
    if not isinstance(spec, dict):
        raise ValueError("ViT-SupCon profiles file must be a JSON object")
    if (
        spec.get("model") != VIT_MODEL
        or spec.get("resolution") != 224
        or spec.get("master_seed") != 42
        or spec.get("initial_repeats", 1) != 1
        or spec.get("training_strategy") != TRAINING_STRATEGY
        or spec.get("minimum_supported_paired_trials", 0) < 3
        or spec.get("reserved_additional_repeat_seeds", [43, 44]) != [43, 44]
        or spec.get("primary_knownness") != "mls"
        or spec.get("training_enabled") is not False
    ):
        raise ValueError("ViT-SupCon fixed study settings differ from approved specification")
    expected = {
        "VIT-E1": {
            "condition": "original",
            "preprocessing_condition": "E1",
            "initialization": "scratch",
            "training_strategy": TRAINING_STRATEGY,
        },
        "VIT-E2": {
            "condition": "E2",
            "preprocessing_condition": "E2",
            "initialization": "scratch",
            "training_strategy": TRAINING_STRATEGY,
            "adapter_status": "pending_adapter_implementation",
        },
        "VIT-E3": {
            "condition": "E3",
            "preprocessing_condition": "E3",
            "initialization": "scratch",
            "training_strategy": TRAINING_STRATEGY,
            "adapter_status": "pending_adapter_implementation",
        },
        "VIT-E4": {
            "condition": "foreground",
            "preprocessing_condition": "E4",
            "initialization": "scratch",
            "training_strategy": TRAINING_STRATEGY,
        },
        "VIT-E5": {
            "condition": "E5",
            "preprocessing_condition": "E5",
            "initialization": "scratch",
            "training_strategy": TRAINING_STRATEGY,
            "adapter_status": "pending_adapter_implementation",
        },
    }
    primary = spec.get("primary")
    if primary != expected:
        raise ValueError("ViT-SupCon primary profiles must be canonical VIT-E1..VIT-E5")
    return {name: {**settings, "group": "primary"} for name, settings in primary.items()}


def _require_pos_int(obj: dict, key: str, minimum: int = 1) -> int:
    value = obj.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid integer parameter {key}: expected >= {minimum}, got {value!r}")
    return value


def _require_bool(obj: dict, key: str) -> bool:
    value = obj.get(key)
    if type(value) is not bool:
        raise ValueError(f"Specify Boolean {key}, got {value!r}")
    return value


def _require_finite(obj: dict, key: str) -> float:
    value = obj.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Specify finite numeric {key}, got {value!r}")
    return float(value)


def _require_clip(obj: dict, prefix: str = "") -> None:
    if "gradient_clip" not in obj:
        raise ValueError(f"Missing {prefix}gradient_clip (positive float or null)")
    clip = obj["gradient_clip"]
    if clip is not None and (type(clip) not in (int, float) or not math.isfinite(clip) or clip <= 0):
        raise ValueError(f"Invalid {prefix}gradient_clip: expected positive float or null")


def _require_betas(obj: dict, prefix: str = "") -> None:
    betas = obj.get("betas")
    if (
        not isinstance(betas, list)
        or len(betas) != 2
        or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v < 1 for v in betas)
    ):
        raise ValueError(f"Invalid {prefix}betas: expected [beta1, beta2] in [0, 1)")


def _require_precision(obj: dict, prefix: str = "") -> None:
    if obj.get("precision") not in {"fp32", "bf16", "fp16"}:
        raise ValueError(f"Invalid {prefix}precision: expected fp32, bf16, or fp16")


def _validate_candidate_augmentations(policy: str, cand: dict) -> None:
    if not isinstance(cand, dict):
        raise ValueError("candidate_augmentations must be a JSON object")
    expected_keys = {
        "enabled",
        "color_jitter",
        "grayscale_probability",
        "rotation_degrees",
        "translate_fraction",
    }
    if set(cand.keys()) != expected_keys:
        raise ValueError(f"Unexpected candidate_augmentations keys: {sorted(set(cand.keys()) ^ expected_keys)}")
    enabled = _require_bool(cand, "enabled")
    if policy == "reference" and enabled:
        raise ValueError(
            "candidate_augmentations.enabled cannot be true when augmentation_policy is 'reference'; "
            "explicitly select 'candidate_strong' to test candidate contrastive augmentations"
        )
    if policy == "candidate_strong" and not enabled:
        raise ValueError("candidate_strong policy requires candidate_augmentations.enabled = true")
    cj = cand["color_jitter"]
    if cj is not None:
        if (
            not isinstance(cj, dict)
            or set(cj.keys()) != {"probability", "brightness", "contrast", "saturation", "hue"}
        ):
            raise ValueError("color_jitter must specify probability, brightness, contrast, saturation, hue")
        p = _require_finite(cj, "probability")
        if not 0.0 <= p <= 1.0:
            raise ValueError("color_jitter.probability must be in [0, 1]")
        for name in ("brightness", "contrast", "saturation"):
            val = _require_finite(cj, name)
            if val < 0.0:
                raise ValueError(f"color_jitter.{name} must be nonnegative")
        hue = _require_finite(cj, "hue")
        if not 0.0 <= hue <= 0.5:
            raise ValueError("color_jitter.hue must be in [0, 0.5]")
    gs = cand["grayscale_probability"]
    if gs is not None:
        if type(gs) not in (int, float) or not math.isfinite(gs) or not 0.0 <= gs <= 1.0:
            raise ValueError("grayscale_probability must be in [0, 1] or null")
    rot = cand["rotation_degrees"]
    if rot is not None:
        if type(rot) not in (int, float) or not math.isfinite(rot) or not 0.0 <= rot <= 30.0:
            raise ValueError("rotation_degrees must be in [0, 30] or null (no destructive geometric transforms)")
    tr = cand["translate_fraction"]
    if tr is not None:
        if type(tr) not in (int, float) or not math.isfinite(tr) or not 0.0 <= tr <= 0.15:
            raise ValueError("translate_fraction must be in [0, 0.15] or null (no foreground-destroying shifts)")


def validate_recipe(path_or_dict: Path | str | dict) -> dict:
    """Validate a complete two-stage ViT-SupCon recipe (template with nulls fails closed)."""
    settings = read_json(path_or_dict) if isinstance(path_or_dict, (str, Path)) else json.loads(
        json.dumps(path_or_dict)
    )
    if not isinstance(settings, dict):
        raise ValueError("ViT-SupCon recipe must be a JSON object")

    expected_top = {
        "backbone",
        "embedding_dim",
        "projection_hidden_dim",
        "projection_dim",
        "temperature",
        "augmentation_policy",
        "candidate_augmentations",
        "resampling",
        "mean",
        "std",
        "flip_probability",
        "sampler",
        "stage1",
        "stage2",
        "selection_condition",
        "known_acceptance",
        "energy_temperature",
    }
    if set(settings.keys()) != expected_top:
        missing = sorted(expected_top - set(settings.keys()))
        extra = sorted(set(settings.keys()) - expected_top)
        raise ValueError(f"Recipe key mismatch (missing={missing}, extra={extra})")

    if settings["backbone"] != VIT_MODEL:
        raise ValueError(f"ViT-SupCon requires backbone {VIT_MODEL!r}")
    if settings["embedding_dim"] != 768:
        raise ValueError("ViT-B/16 embedding_dim must be 768")
    _require_pos_int(settings, "projection_hidden_dim", minimum=16)
    _require_pos_int(settings, "projection_dim", minimum=16)
    temperature = _require_finite(settings, "temperature")
    if temperature <= 0.0:
        raise ValueError("SupCon temperature must be strictly positive and finite")

    aug_policy = settings["augmentation_policy"]
    if aug_policy not in AUGMENTATION_POLICIES:
        raise ValueError(f"Invalid augmentation_policy: expected one of {AUGMENTATION_POLICIES}")
    _validate_candidate_augmentations(aug_policy, settings["candidate_augmentations"])

    if settings["resampling"] not in {"bilinear", "bicubic"}:
        raise ValueError("Specify resampling as 'bilinear' or 'bicubic'")
    for name in ("mean", "std"):
        values = settings.get(name)
        if (
            not isinstance(values, list)
            or len(values) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
        ):
            raise ValueError(f"Invalid RGB normalization vector {name}")
    if any(not 0 <= v <= 1 for v in settings["mean"]) or any(v <= 0 for v in settings["std"]):
        raise ValueError("Invalid mean/std RGB normalization ranges")
    flip_p = _require_finite(settings, "flip_probability")
    if not 0.0 <= flip_p <= 1.0:
        raise ValueError("flip_probability must be in [0, 1]")

    sampler = settings["sampler"]
    if not isinstance(sampler, dict):
        raise ValueError("sampler must be a JSON object")
    expected_sampler = {
        "mode",
        "classes_per_batch",
        "samples_per_class",
        "prefer_distinct_sources",
        "rare_class_policy",
        "drop_last",
    }
    if set(sampler.keys()) != expected_sampler:
        raise ValueError(f"Unexpected sampler keys: {sorted(set(sampler.keys()) ^ expected_sampler)}")
    if sampler["mode"] not in SAMPLER_MODES:
        raise ValueError(f"Invalid sampler.mode: expected one of {SAMPLER_MODES}")
    cpb = _require_pos_int(sampler, "classes_per_batch", minimum=2)
    spc = _require_pos_int(sampler, "samples_per_class", minimum=1)
    _require_bool(sampler, "prefer_distinct_sources")
    if sampler["rare_class_policy"] not in RARE_CLASS_POLICIES:
        raise ValueError(f"Invalid sampler.rare_class_policy: expected one of {RARE_CLASS_POLICIES}")
    _require_bool(sampler, "drop_last")
    if cpb * spc < 2:
        raise ValueError("Physical contrastive batch must contain at least 2 exposures")

    s1 = settings["stage1"]
    if not isinstance(s1, dict):
        raise ValueError("stage1 must be a JSON object")
    expected_s1 = {
        "epochs",
        "accumulation",
        "warmup_updates",
        "lr",
        "min_lr",
        "betas",
        "weight_decay",
        "gradient_clip",
        "precision",
        "gradient_checkpointing",
        "drop_path_rate",
        "workers",
        "pin_memory",
    }
    if set(s1.keys()) != expected_s1:
        raise ValueError(f"Unexpected stage1 keys: {sorted(set(s1.keys()) ^ expected_s1)}")
    _require_pos_int(s1, "epochs", 1)
    _require_pos_int(s1, "accumulation", 1)
    _require_pos_int(s1, "warmup_updates", 0)
    _require_pos_int(s1, "workers", 0)
    _require_bool(s1, "pin_memory")
    _require_bool(s1, "gradient_checkpointing")
    s1_lr = _require_finite(s1, "lr")
    s1_min_lr = _require_finite(s1, "min_lr")
    s1_wd = _require_finite(s1, "weight_decay")
    s1_dp = _require_finite(s1, "drop_path_rate")
    if not 0 <= s1_min_lr <= s1_lr or s1_lr <= 0 or s1_wd < 0 or not 0 <= s1_dp < 1:
        raise ValueError("Stage 1 lr, min_lr, weight_decay, or drop_path_rate out of range")
    _require_betas(s1, "stage1.")
    _require_clip(s1, "stage1.")
    _require_precision(s1, "stage1.")

    s2 = settings["stage2"]
    if not isinstance(s2, dict):
        raise ValueError("stage2 must be a JSON object")
    expected_s2 = {
        "epochs",
        "micro_batch_size",
        "accumulation",
        "warmup_updates",
        "lr",
        "min_lr",
        "betas",
        "weight_decay",
        "label_smoothing",
        "gradient_clip",
        "precision",
        "workers",
        "pin_memory",
    }
    if set(s2.keys()) != expected_s2:
        raise ValueError(f"Unexpected stage2 keys: {sorted(set(s2.keys()) ^ expected_s2)}")
    _require_pos_int(s2, "epochs", 1)
    _require_pos_int(s2, "micro_batch_size", 1)
    _require_pos_int(s2, "accumulation", 1)
    _require_pos_int(s2, "warmup_updates", 0)
    _require_pos_int(s2, "workers", 0)
    _require_bool(s2, "pin_memory")
    s2_lr = _require_finite(s2, "lr")
    s2_min_lr = _require_finite(s2, "min_lr")
    s2_wd = _require_finite(s2, "weight_decay")
    s2_ls = _require_finite(s2, "label_smoothing")
    if not 0 <= s2_min_lr <= s2_lr or s2_lr <= 0 or s2_wd < 0 or not 0 <= s2_ls < 1:
        raise ValueError("Stage 2 lr, min_lr, weight_decay, or label_smoothing out of range")
    _require_betas(s2, "stage2.")
    _require_clip(s2, "stage2.")
    _require_precision(s2, "stage2.")

    if settings["selection_condition"] not in {"original", "foreground"}:
        raise ValueError("selection_condition must be 'original' or 'foreground'")
    ka = _require_finite(settings, "known_acceptance")
    et = _require_finite(settings, "energy_temperature")
    if not 0 < ka <= 1 or et <= 0:
        raise ValueError("known_acceptance must be in (0, 1] and energy_temperature > 0")

    return settings


def require_training_authorization(profile: dict, authorized: bool) -> None:
    if not authorized:
        raise PermissionError("Real ViT-SupCon training requires --authorize-training")
    if profile.get("group") != "primary":
        raise PermissionError("Only approved primary ViT-SupCon profiles may train")
