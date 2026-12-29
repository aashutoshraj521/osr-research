"""Finalized adaptive progressive-batch recipe for scratch ResNet-50 V1.5 (RESNET-E1..E5)."""

import json
import math
from pathlib import Path
import re

from convnextv2.config import validate_fields
from models import RESNET50_MODEL_ID
from standard_vit.repro import validate_repeat_policy_fields
from .schedule import validate_batch_schedule

ADAPTIVE_DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "resnet50_adaptive.json"
DEFAULT = ADAPTIVE_DEFAULT
OPTIONAL_SECTIONS = frozenset({"dynamic", "max_supported_repeats", "reserved_additional_repeat_seeds"})
DYNAMIC_PROFILES = {f"RESNET-E{n}": f"E{n}" for n in range(1, 6)}
LEGACY_PROFILE_MIGRATION = {
    "RESNET-ORIGINAL": "RESNET-E1",
    "RESNET-FOREGROUND": "RESNET-E4",
    **{f"RESNET-E{n}-v2": f"RESNET-E{n}" for n in range(1, 6)},
}
REFERENCE_INPUT = {
    "buckets": [[224, 224]],
    "resampling": "bicubic",
    "flip_probability": 0.5,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    from experiments.q8 import validation_view
    original = config
    config = validation_view(original, "resnet50")
    if "batch_schedule" not in config:
        raise ValueError(
            "Only the finalized adaptive progressive batch-size schedule (configs/resnet50_adaptive.json) "
            "is active for ResNet-50; standalone fixed-batch primary training has been removed."
        )
    reference = json.loads(ADAPTIVE_DEFAULT.read_text(encoding="utf-8"))
    validate_fields(
        {k: v for k, v in config.items() if k not in OPTIONAL_SECTIONS},
        {k: v for k, v in reference.items() if k not in OPTIONAL_SECTIONS},
    )
    if "dynamic" in config:
        identity = config["dynamic"]
        if (not isinstance(identity, dict) or set(identity) != {"version", "bucket_bank_sha256", "noise_atlas_sha256"}
                or identity["version"] != 2 or any(not isinstance(identity[k], str) or
                    not re.fullmatch(r"[a-f0-9]{64}", identity[k])
                    for k in ("bucket_bank_sha256", "noise_atlas_sha256"))
                or config["input"] != REFERENCE_INPUT):
            raise ValueError("Dynamic v2 requires the approved input recipe and two manifest SHA-256 values")
    if (config["model"], config["variant"], config["seed"]) != (RESNET50_MODEL_ID, "v1_5", 42):
        raise ValueError("Require ResNet-50 V1.5 and master seed 42")
    if config["repeats"] < 1:
        raise ValueError("Require at least one paired seed")
    validate_repeat_policy_fields(config, repeats_key="repeats")
    settings = config["input"]
    buckets = settings["buckets"]
    if not buckets or any(type(shape) is not list or len(shape) != 2 or
                          any(type(side) is not int or side < 33 for side in shape) for shape in buckets):
        raise ValueError("Require [height, width] buckets with both sides at least 33 for BatchNorm")
    if len(set(map(tuple, buckets))) != len(buckets):
        raise ValueError("Duplicate input buckets")
    if settings["resampling"] not in {"bicubic", "bilinear"} or not 0 <= settings["flip_probability"] <= 1:
        raise ValueError("Invalid resampling or flip probability")
    for key in ("mean", "std"):
        if len(settings[key]) != 3 or any(type(x) not in (int, float) or not math.isfinite(x)
                                        for x in settings[key]):
            raise ValueError(f"Require three finite RGB {key} values")
    if min(settings["std"]) <= 0:
        raise ValueError("RGB standard deviations must be positive")
    runtime = config["runtime"]
    if min(runtime["micro_batch_size"], runtime["accumulation"]) < 1 or runtime["workers"] < 0:
        raise ValueError("Require positive batch and accumulation sizes and nonnegative workers")
    if runtime["precision"] not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError("Precision must be auto, fp32, fp16 or bf16")
    training = config["training"]
    if (not 0 <= training["warmup_epochs"] < training["epochs"] or training["reference_batch_size"] < 1
            or not 0 < training["reference_lr"] < math.inf or not 0 <= training["momentum"] < 1
            or not 0 <= training["weight_decay"] < math.inf):
        raise ValueError("Invalid SGD or learning-rate schedule configuration")
    if training["scale_lr"]:
        raise ValueError(
            "Adaptive batch_schedule applies linear_noise_scale_v1 directly; "
            "set training.scale_lr to false to avoid double scaling"
        )
    validate_batch_schedule(
        config["batch_schedule"],
        epochs=training["epochs"],
        micro_batch_size=runtime["micro_batch_size"],
        reference_batch_size=training["reference_batch_size"],
        accumulation=runtime["accumulation"],
    )
    return original
