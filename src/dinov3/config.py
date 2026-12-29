"""Validate explicit, paired DINOv3 recipes before creating a run."""

import json
import math
from pathlib import Path

from models.dinov3 import DINOV3_VARIANTS, PATCH_SIZE


DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "dinov3.json"
CONDITIONS = {
    "DINOV3-E1": "original",
    "DINOV3-E2": "E2",
    "DINOV3-E3": "E3",
    "DINOV3-E4": "foreground",
    "DINOV3-E5": "E5",
}
ALL_CANONICAL_PROFILES = {f"DINOV3-E{n}": f"E{n}" for n in range(1, 6)}
PENDING_ADAPTER_PROFILES: frozenset[str] = frozenset()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check_types(value, template, name):
    if isinstance(template, dict):
        if not isinstance(value, dict) or value.keys() != template.keys():
            raise ValueError(f"{name} must have fields {sorted(template)}")
        for key in template:
            check_types(value[key], template[key], f"{name}.{key}")
    elif isinstance(template, list):
        if not isinstance(value, list) or len(value) != len(template):
            raise ValueError(f"{name} needs {len(template)} values")
        for item, example in zip(value, template, strict=True):
            check_types(item, example, name)
    elif isinstance(template, float):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    elif type(value) is not type(template):
        raise ValueError(f"{name} must be a {type(template).__name__}")


def check_crop_size(value):
    if value < PATCH_SIZE or value % PATCH_SIZE:
        raise ValueError("Crop sizes must be positive multiples of 16")


def load_config(path):
    config = read_json(path)
    from experiments.q8 import validation_view
    original = config
    config = validation_view(original, "dinov3")
    check_types(config, read_json(DEFAULT), "recipe")
    model, crops, runtime = (config[name] for name in ("model", "crops", "runtime"))
    loss, opt, gram, validation, linear = (config[name] for name in ("loss", "optimizer", "gram", "validation", "linear"))
    if not 0 <= config["seed"] <= 2**32 - 1:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if (model["model_id"] not in DINOV3_VARIANTS or model["storage_tokens"] < 0
            or not 0 <= model["drop_path"] < 1 or model["layerscale"] <= 0
            or model["attention"] not in ("sdpa", "standard")):
        raise ValueError("Invalid backbone configuration")
    for name in ("dino_head", "ibot_head"):
        if min(config[name].values()) < 1 or config[name]["prototypes"] < 2:
            raise ValueError(f"{name} requires positive dimensions and at least two prototypes")
    if crops["global_count"] < 2 or crops["local_count"] < 0:
        raise ValueError("Use at least two global crops and a nonnegative local crop count")
    for size in (crops["global_size"], crops["local_size"], gram["crop_size"]):
        check_crop_size(size)
    for limits in (loss["mask_ratio"], crops["global_scale"], crops["local_scale"]):
        if not 0 < limits[0] <= limits[1] <= 1:
            raise ValueError("Mask ratios and crop scales must be ordered in (0, 1]")
    probabilities = [
        loss["mask_probability"], runtime["nearly_empty_fraction"], *crops["global_blur_probability"],
        *[crops[key] for key in ("flip_probability", "jitter_probability", "grayscale_probability",
                                "local_blur_probability", "solarize_probability")],
    ]
    if (any(not 0 <= p <= 1 for p in probabilities) or min(crops["std"]) <= 0
            or min(crops["jitter_strength"]) < 0 or crops["jitter_strength"][-1] > 0.5
            or not 0 < crops["blur_sigma"][0] <= crops["blur_sigma"][1]
            or not 0 <= crops["solarize_threshold"] <= 255
            or min(loss[key] for key in ("dino_weight", "ibot_weight", "koleo_weight")) < 0
            or loss["student_temperature"] <= 0):
        raise ValueError("Invalid augmentation or objective parameters")
    if (min(runtime[key] for key in ("micro_batch_size", "accumulation", "checkpoint_every")) < 1
            or min(runtime["workers"], runtime["diagnostic_samples"]) < 0
            or runtime["precision"] not in ("fp32", "bf16", "fp16")
            or (loss["koleo_weight"] and runtime["micro_batch_size"] < 2)):
        raise ValueError("Invalid runtime configuration. KoLeo requires micro_batch_size >= 2")
    if (opt["steps"] < 1 or not 0 <= opt["warmup_steps"] < opt["steps"]
            or not 0 <= opt["temperature_warmup_steps"] <= opt["steps"]
            or not 0 <= opt["freeze_last_steps"] < opt["steps"]
            or not 0 <= opt["min_lr"] <= opt["lr"] or opt["lr"] <= 0
            or min(opt["weight_decay"], opt["final_weight_decay"], opt["gradient_clip"]) < 0
            or not 0 < opt["layer_decay"] <= 1 or opt["patch_lr_multiplier"] <= 0
            or not 0 <= opt["teacher_momentum"] <= opt["final_momentum"] <= 1
            or min(opt["initial_teacher_temperature"], opt["teacher_temperature"]) <= 0
            or not all(0 <= beta < 1 for beta in opt["betas"])
            or opt["lr_scaling"] not in ("none", "sqrt_wrt_1024")):
        raise ValueError("Invalid optimizer schedule")
    if (gram["steps"] < 1 or gram["weight"] <= 0 or gram["refresh_from_step"] < 0
            or min(gram["refresh_every"], gram["max_refreshes"]) < 0
            or gram["tokens"] not in ("all", "masked", "unmasked")
            or (gram["image_level"] and gram["tokens"] != "all")):
        raise ValueError("Invalid Gram stage")
    if (min(validation["knn_k"], validation["reference_per_class"], validation["batch_size"]) < 1
            or validation["interval_steps"] < 0 or validation["refresh_grace_intervals"] < 0
            or not math.isfinite(validation["knn_temperature"]) or validation["knn_temperature"] <= 0
            or validation["resampling"] not in ("bicubic", "bilinear")):
        raise ValueError("Invalid DINOv3 SSL/Gram k-NN validation configuration")
    if (min(linear["epochs"], linear["batch_size"]) < 1 or linear["lr"] <= 0
            or not 0 < linear["known_acceptance"] <= 1
            or linear["resampling"] not in ("bicubic", "bilinear")):
        raise ValueError("Invalid linear evaluation configuration")
    return original
