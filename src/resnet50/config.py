"""One recipe for both scratch ResNet-50 training profiles."""

import json
import math
from pathlib import Path

from convnextv2.config import validate_fields
from models import RESNET50_MODEL_ID

DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "resnet50.json"
PROFILES = {"RESNET-ORIGINAL": "original", "RESNET-FOREGROUND": "foreground"}
EVALUATIONS = {
    ("original", "original"): "ResNet-E1",
    ("original", "foreground"): "ResNet-E2",
    ("foreground", "original"): "ResNet-E3",
    ("foreground", "foreground"): "ResNet-E4",
}


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate_fields(config, json.loads(DEFAULT.read_text(encoding="utf-8")))
    if (config["model"], config["variant"], config["seed"]) != (RESNET50_MODEL_ID, "v1_5", 42):
        raise ValueError("Require ResNet-50 V1.5 and master seed 42")
    if config["repeats"] < 1:
        raise ValueError("Require at least one paired seed")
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
    return config
