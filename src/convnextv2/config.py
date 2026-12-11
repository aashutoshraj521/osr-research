"""Configuration for the two approved ConvNeXt V2 experiment profiles."""

import json
import math
from pathlib import Path

from .fcmae import patch_grid

DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "convnextv2.json"
PROFILES = {"CNX-E01": "original", "CNX-E02": "foreground"}
STANDARD_LOSS = {
    "reconstruction_loss": "standard_fcmae", "background_weight": 1.0, "target_normalization": "valid",
}


def loss_settings(config):
    return {key: config["fcmae"].get(key, value) for key, value in STANDARD_LOSS.items()}


def validate_fields(config, template, path="config"):
    if type(config) is not dict or config.keys() != template.keys():
        raise ValueError(f"{path} needs fields {sorted(template)}")
    for key, expected in template.items():
        value = config[key]
        name = f"{path}.{key}"
        if type(expected) is dict:
            validate_fields(value, expected, name)
        elif type(expected) is float and type(value) not in (int, float):
            raise ValueError(f"{name} must be numeric")
        elif expected is not None and type(expected) is not float and type(value) is not type(expected):
            raise ValueError(f"{name} must be {type(expected).__name__}")


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    template = json.loads(DEFAULT.read_text(encoding="utf-8"))
    fcmae = config.get("fcmae") if isinstance(config, dict) else None
    # Preserve the exact recipe and hash used by existing v1 runs.
    if isinstance(fcmae, dict) and not (fcmae.keys() & STANDARD_LOSS.keys()):
        for key in STANDARD_LOSS:
            del template["fcmae"][key]
    validate_fields(config, template)
    if config["seed"] != 42 or config["model"] != "convnextv2_base":
        raise ValueError("Architecture 04 uses random-initialized ConvNeXt V2-Base and master seed 42")
    if not 0 < config["fcmae"]["mask_ratio"] < 1:
        raise ValueError("Mask ratio must be in (0, 1)")
    objective = loss_settings(config)
    mode, weight, normalization = (objective[key] for key in STANDARD_LOSS)
    if mode not in {"standard_fcmae", "foreground_weighted"} or not 0 <= weight <= 1:
        raise ValueError("Specify a supported reconstruction_loss and background_weight in [0, 1]")
    if normalization not in {"valid", "foreground"}:
        raise ValueError("target_normalization must be valid or foreground")
    if mode == "standard_fcmae" and (weight != 1 or normalization != "valid"):
        raise ValueError("standard_fcmae requires background_weight=1 and target_normalization=valid")
    if normalization == "foreground" and not fcmae["norm_pix_loss"]:
        raise ValueError("Foreground target normalization requires norm_pix_loss=true")
    settings = config["input"]
    buckets = settings["buckets"]
    if not buckets or any(type(pair) is not list or len(pair) != 2 or
                          any(type(side) is not int or side < 64 for side in pair) for pair in buckets):
        raise ValueError("Configure at least one [height, width] bucket, each side >= 64")
    for pair in buckets:
        patch_grid(*pair)
    if len({tuple(pair) for pair in buckets}) != len(buckets):
        raise ValueError("Duplicate input buckets")
    if settings["resampling"] not in {"bicubic", "bilinear"} or not 0 <= settings["flip_probability"] <= 1:
        raise ValueError("Invalid resampling or flip probability")
    for key in ("mean", "std"):
        if len(settings[key]) != 3 or any(type(x) not in (int, float) or not math.isfinite(x)
                                        for x in settings[key]):
            raise ValueError(f"Require three finite input {key} values")
    if min(settings["std"]) <= 0:
        raise ValueError("Input deviations must be positive")
    runtime = config["runtime"]
    for key in ("micro_batch_size", "accumulation"):
        if runtime[key] is not None and (type(runtime[key]) is not int or runtime[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    if runtime["workers"] < 0 or runtime["checkpoint_every"] < 1:
        raise ValueError("Invalid worker count or checkpoint interval")
    if runtime["precision"] not in {"fp32", "fp16", "bf16"}:
        raise ValueError("Precision must be fp32, fp16 or bf16")
    for name in ("pretrain", "finetune"):
        stage = config[name]
        for key, lower in (("steps", 1), ("warmup_steps", 0)):
            if stage[key] is not None and (type(stage[key]) is not int or stage[key] < lower):
                raise ValueError(f"Invalid {name} {key}")
        if stage["steps"] is not None and stage["warmup_steps"] is not None and stage["warmup_steps"] >= stage["steps"]:
            raise ValueError(f"{name} warmup must be shorter than its update budget")
        for key in ("lr", "min_lr", "weight_decay", "gradient_clip", "drop_path"):
            value = stage[key]
            if key == "lr" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}.{key}")
        if stage["drop_path"] >= 1 or (stage["lr"] is not None and
                                     (stage["lr"] <= 0 or stage["min_lr"] > stage["lr"])):
            raise ValueError(f"Invalid {name} drop path or learning-rate range")
    return config


def require_budget(config, stage):
    for section, keys in (("runtime", ("micro_batch_size", "accumulation")),
                          (stage, ("steps", "lr", "warmup_steps"))):
        missing = [key for key in keys if config[section][key] is None]
        if missing:
            raise ValueError(f"Set the profiled and approved {section} values: {', '.join(missing)}")
