"""Configuration for the finalized ConvNeXt V2-Base FG-FCMAE experiment pipeline."""

import json
import math
from pathlib import Path

from .fcmae import patch_grid

DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "convnextv2.json"
PROFILES = {
    "CONVNEXTV2-E1": "original",
    "CONVNEXTV2-E2": "E2",
    "CONVNEXTV2-E3": "E3",
    "CONVNEXTV2-E4": "foreground",
    "CONVNEXTV2-E5": "E5",
}
ALL_CANONICAL_PROFILES = {f"CONVNEXTV2-E{n}": f"E{n}" for n in range(1, 6)}
PENDING_ADAPTER_PROFILES: frozenset[str] = frozenset()
FINALIZED_LOSS = {
    "reconstruction_loss": "foreground_weighted",
    "background_weight": 0.0,
    "target_normalization": "foreground",
}


def loss_settings(config):
    return dict(FINALIZED_LOSS)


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
    from experiments.q8 import validation_view
    original = config
    config = validation_view(original, "convnextv2")
    template = json.loads(DEFAULT.read_text(encoding="utf-8"))
    validate_fields(config, template)
    if config["seed"] != 42 or config["model"] != "convnextv2_base":
        raise ValueError("Architecture 04 uses random-initialized ConvNeXt V2-Base and master seed 42")
    fcmae = config["fcmae"]
    if not 0 < fcmae["mask_ratio"] < 1:
        raise ValueError("Mask ratio must be in (0, 1)")
    if fcmae["reconstruction_loss"] != "foreground_weighted":
        raise ValueError("Only the finalized foreground_weighted FG-FCMAE objective is active")
    if fcmae["background_weight"] != 0.0:
        raise ValueError("Finalized FG-FCMAE requires background_weight=0.0")
    if fcmae["target_normalization"] != "foreground":
        raise ValueError("Finalized FG-FCMAE requires target_normalization='foreground'")
    if not fcmae["norm_pix_loss"]:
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
    return original


def require_budget(config, stage):
    from experiments.q8 import validation_view
    config = validation_view(config, "convnextv2")
    for section, keys in (("runtime", ("micro_batch_size", "accumulation")),
                          (stage, ("steps", "lr", "warmup_steps"))):
        missing = [key for key in keys if config[section][key] is None]
        if missing:
            raise ValueError(f"Set the profiled and approved {section} values: {', '.join(missing)}")
