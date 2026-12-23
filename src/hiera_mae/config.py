"""Configuration and recipe validation for Hiera-Base two-stage sparse MAE."""

from __future__ import annotations

import json
import math
from pathlib import Path

from standard_vit.config import HIERA_MODEL, read_json


DEFAULT_PROFILES_PATH = Path(__file__).resolve().parents[2] / "configs" / "hiera_mae.json"
DEFAULT_RECIPE_TEMPLATE = Path(__file__).resolve().parents[2] / "configs" / "hiera_mae_recipe.template.json"
TRAINING_STRATEGY = "mae_two_stage"
OFFICIAL_HIERA_COMMIT = "b12b842542ee5c757fcfec8c41f6b56fcbe89b65"
HIERA_MAE_PROFILES = ("HIERA-E1", "HIERA-E2", "HIERA-E3", "HIERA-E4", "HIERA-E5")
IMPLEMENTED_HIERA_MAE_PROFILES = ("HIERA-E1", "HIERA-E4")
PENDING_ADAPTER_PROFILES = frozenset({"HIERA-E2", "HIERA-E3", "HIERA-E5"})


def load_profiles(path: Path = DEFAULT_PROFILES_PATH) -> dict[str, dict]:
    spec = read_json(path)
    if not isinstance(spec, dict):
        raise ValueError("Hiera-MAE profiles file must be a JSON object")
    if (
        spec.get("model") != HIERA_MODEL
        or spec.get("resolution") != 224
        or spec.get("master_seed") != 42
        or spec.get("initial_repeats", 1) != 1
        or spec.get("training_strategy") != TRAINING_STRATEGY
        or spec.get("minimum_supported_paired_trials", 0) < 3
        or spec.get("reserved_additional_repeat_seeds", [43, 44]) != [43, 44]
        or spec.get("primary_knownness") != "mls"
        or spec.get("training_enabled") is not False
    ):
        raise ValueError("Hiera-MAE fixed study settings differ from approved specification")
    expected = {
        "HIERA-E1": {
            "condition": "original",
            "preprocessing_condition": "E1",
            "initialization": "scratch",
            "training_strategy": TRAINING_STRATEGY,
        },
        "HIERA-E2": {
            "condition": "E2",
            "preprocessing_condition": "E2",
            "initialization": "scratch",
            "training_strategy": TRAINING_STRATEGY,
            "adapter_status": "pending_adapter_implementation",
        },
        "HIERA-E3": {
            "condition": "E3",
            "preprocessing_condition": "E3",
            "initialization": "scratch",
            "training_strategy": TRAINING_STRATEGY,
            "adapter_status": "pending_adapter_implementation",
        },
        "HIERA-E4": {
            "condition": "foreground",
            "preprocessing_condition": "E4",
            "initialization": "scratch",
            "training_strategy": TRAINING_STRATEGY,
        },
        "HIERA-E5": {
            "condition": "E5",
            "preprocessing_condition": "E5",
            "initialization": "scratch",
            "training_strategy": TRAINING_STRATEGY,
            "adapter_status": "pending_adapter_implementation",
        },
    }
    primary = spec.get("primary")
    if primary != expected:
        raise ValueError("Hiera-MAE primary profiles must be canonical HIERA-E1..HIERA-E5")
    return {name: {**settings, "group": "primary"} for name, settings in primary.items()}


def _require_int(obj: dict, key: str, minimum: int = 1) -> int:
    value = obj.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid integer {key}: expected >= {minimum}, got {value!r}")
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
        raise ValueError(f"Invalid {prefix}gradient_clip")


def _require_betas(obj: dict, prefix: str = "") -> None:
    betas = obj.get("betas")
    if (
        not isinstance(betas, list)
        or len(betas) != 2
        or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v < 1 for v in betas)
    ):
        raise ValueError(f"Invalid {prefix}betas")


def _require_precision(obj: dict, prefix: str = "") -> None:
    if obj.get("precision") not in {"fp32", "bf16", "fp16"}:
        raise ValueError(f"Invalid {prefix}precision: expected fp32, bf16, or fp16")


def validate_recipe(path_or_dict: Path | str | dict) -> dict:
    settings = (
        read_json(path_or_dict)
        if isinstance(path_or_dict, (str, Path))
        else json.loads(json.dumps(path_or_dict))
    )
    if not isinstance(settings, dict):
        raise ValueError("Hiera-MAE recipe must be a JSON object")

    expected_top = {
        "backbone",
        "official_reference_commit",
        "mask_ratio",
        "mask_unit_pixels",
        "q_pool",
        "pred_stride",
        "decoder_embed_dim",
        "decoder_depth",
        "decoder_num_heads",
        "decoder_mlp_ratio",
        "transfer_encoder_norm",
        "normalize_targets",
        "target_var_eps",
        "resampling",
        "mean",
        "std",
        "flip_probability",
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

    if settings["backbone"] != HIERA_MODEL:
        raise ValueError(f"Hiera-MAE requires backbone {HIERA_MODEL!r}")
    if settings["mask_unit_pixels"] != 32:
        raise ValueError("Hiera-Base 224 mask unit must be 32x32 input pixels")
    if settings["q_pool"] not in (2, 3):
        raise ValueError("Hiera-MAE q_pool must be 3 (matched to timm hiera_base_224) or 2 (official mae_hiera_base_224)")
    expected_stride = 4 * (2 ** settings["q_pool"])
    if settings["pred_stride"] != expected_stride:
        raise ValueError(f"pred_stride must equal 4 * 2**q_pool ({expected_stride}), got {settings['pred_stride']!r}")

    mr = _require_finite(settings, "mask_ratio")
    if not 0.0 < mr < 1.0:
        raise ValueError("mask_ratio must lie strictly inside (0, 1)")
    len_keep = int(49 * (1.0 - mr))
    if not 1 <= len_keep < 49:
        raise ValueError("mask_ratio must keep at least 1 and fewer than 49 mask units")

    dec_dim = _require_int(settings, "decoder_embed_dim", 16)
    _require_int(settings, "decoder_depth", 1)
    dec_heads = _require_int(settings, "decoder_num_heads", 1)
    if dec_dim % dec_heads != 0:
        raise ValueError("decoder_embed_dim must be divisible by decoder_num_heads")
    mlp_r = _require_finite(settings, "decoder_mlp_ratio")
    if mlp_r <= 0:
        raise ValueError("decoder_mlp_ratio must be positive")
    _require_bool(settings, "transfer_encoder_norm")
    _require_bool(settings, "normalize_targets")
    eps = _require_finite(settings, "target_var_eps")
    if eps <= 0:
        raise ValueError("target_var_eps must be strictly positive")

    if settings["resampling"] not in {"bilinear", "bicubic"}:
        raise ValueError("Specify resampling as 'bilinear' or 'bicubic'")
    for name in ("mean", "std"):
        vals = settings.get(name)
        if not isinstance(vals, list) or len(vals) != 3 or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in vals
        ):
            raise ValueError(f"Invalid RGB normalization vector {name}")
    if any(not 0 <= v <= 1 for v in settings["mean"]) or any(v <= 0 for v in settings["std"]):
        raise ValueError("Invalid mean/std RGB normalization ranges")
    fp = _require_finite(settings, "flip_probability")
    if not 0.0 <= fp <= 1.0:
        raise ValueError("flip_probability must be in [0, 1]")

    for stage_name, extra_keys in (
        ("stage1", set()),
        ("stage2", {"label_smoothing"}),
    ):
        st = settings[stage_name]
        if not isinstance(st, dict):
            raise ValueError(f"{stage_name} must be a JSON object")
        expected_st = {
            "epochs",
            "micro_batch_size",
            "accumulation",
            "warmup_updates",
            "lr",
            "min_lr",
            "betas",
            "weight_decay",
            "gradient_clip",
            "precision",
            "workers",
            "pin_memory",
        } | extra_keys
        if set(st.keys()) != expected_st:
            raise ValueError(f"Unexpected {stage_name} keys: {sorted(set(st.keys()) ^ expected_st)}")
        _require_int(st, "epochs", 1)
        _require_int(st, "micro_batch_size", 1)
        _require_int(st, "accumulation", 1)
        _require_int(st, "warmup_updates", 0)
        _require_int(st, "workers", 0)
        _require_bool(st, "pin_memory")
        lr = _require_finite(st, "lr")
        min_lr = _require_finite(st, "min_lr")
        wd = _require_finite(st, "weight_decay")
        if not 0 <= min_lr <= lr or lr <= 0 or wd < 0:
            raise ValueError(f"{stage_name} lr/min_lr/weight_decay out of range")
        if "label_smoothing" in extra_keys:
            ls = _require_finite(st, "label_smoothing")
            if not 0 <= ls < 1:
                raise ValueError("stage2.label_smoothing must be in [0, 1)")
        _require_betas(st, f"{stage_name}.")
        _require_clip(st, f"{stage_name}.")
        _require_precision(st, f"{stage_name}.")

    if settings["selection_condition"] not in {"original", "foreground"}:
        raise ValueError("selection_condition must be 'original' or 'foreground'")
    ka = _require_finite(settings, "known_acceptance")
    et = _require_finite(settings, "energy_temperature")
    if not 0 < ka <= 1 or et <= 0:
        raise ValueError("known_acceptance must be in (0, 1] and energy_temperature > 0")
    return settings


def require_training_authorization(profile: dict, authorized: bool) -> None:
    if not authorized:
        raise PermissionError("Real Hiera-MAE training requires --authorize-training")
    if profile.get("group") != "primary":
        raise PermissionError("Only approved primary Hiera-MAE profiles may train")
