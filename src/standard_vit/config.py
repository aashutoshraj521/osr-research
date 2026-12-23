"""Validate the fixed study structure and explicit execution recipes."""

import json
import math
from pathlib import Path


DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "standard_vit.json"
VIT_MODEL = "vit_base_patch16_224"
HIERA_MODEL = "hiera_base_224"
HIERA_DEFAULT = DEFAULT.with_name("hiera.json")
FALLBACK = "vit_base_patch16_224.augreg_in1k"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def profiles(path=DEFAULT):
    spec = read_json(path)
    if not isinstance(spec, dict):
        raise ValueError("Study profiles must be a JSON object")
    if (spec["model"] != "vit_base_patch16_224" or spec["resolution"] != 224
            or spec["master_seed"] != 42 or spec.get("initial_repeats", 1) != 1
            or spec["minimum_supported_paired_trials"] < 3
            or spec.get("reserved_additional_repeat_seeds", [43, 44]) != [43, 44]
            or spec["primary_knownness"] != "mls" or spec["training_enabled"] is not False):
        raise ValueError("Standard ViT fixed study settings differ")
    expected = {
        "primary": {"VIT-E01": ("original", "scratch"), "VIT-E02": ("foreground", "scratch")},
        "conditional": {"VIT-F01": ("original", FALLBACK), "VIT-F02": ("foreground", FALLBACK)},
    }
    for group, matches in expected.items():
        options = spec[group]
        if options.keys() != matches.keys() or any(
            options[name] != {"condition": condition, "initialization": strategy}
            for name, (condition, strategy) in matches.items()
        ):
            raise ValueError(f"Unexpected profiles in {group}")
    benchmark = spec["optional_benchmark"]["VIT-BENCHMARK"]
    if (len(spec["optional_benchmark"]) != 1 or benchmark["training_enabled"] is not False
            or benchmark["initialization"] != "scratch" or benchmark["condition"] != "original"
            or set(benchmark["datasets"]) != {"cifar10", "cifarplus10", "cifarplus50", "tinyimagenet"}):
        raise ValueError("Unexpected optional benchmark profiles")
    return {name: {**settings, "group": group} for group in (*expected, "optional_benchmark")
            for name, settings in spec[group].items()}


def hiera_profiles(path=HIERA_DEFAULT):
    spec = read_json(path)
    primary = {
        "HIERA-ORIGINAL": {"condition": "original", "initialization": "scratch"},
        "HIERA-FOREGROUND": {"condition": "foreground", "initialization": "scratch"},
    }
    expected = {"model": HIERA_MODEL, "resolution": 224, "master_seed": 42,
                "initial_repeats": 1, "minimum_supported_paired_trials": 3,
                "reserved_additional_repeat_seeds": [43, 44], "training_enabled": False,
                "primary": primary}
    if spec != expected or spec["training_enabled"] is not False:
        raise ValueError("Require the two fixed-resolution Hiera-Base scratch profiles and master seed 42")
    return {name: {**entry, "group": "primary"} for name, entry in primary.items()}


def recipe(path, *, model_id=VIT_MODEL):
    settings = read_json(path)
    if not isinstance(settings, dict):
        raise ValueError("Training recipe must be a JSON object")
    integers = {"epochs": 1, "micro_batch_size": 1, "accumulation": 1, "warmup_updates": 0, "workers": 0}
    for name, minimum in integers.items():
        value = settings.get(name)
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid recipe parameter {name}")
    for name in ("pin_memory", "gradient_checkpointing"):
        if type(settings.get(name)) is not bool:
            raise ValueError(f"Specify a Boolean {name}")
    for name in ("lr", "min_lr", "weight_decay", "label_smoothing", "drop_path_rate",
                 "flip_probability", "known_acceptance", "energy_temperature"):
        if type(settings.get(name)) not in {float, int} or not math.isfinite(settings[name]):
            raise ValueError(f"Specify a finite {name}")
    if (not 0 <= settings["min_lr"] <= settings["lr"] or settings["lr"] <= 0
            or settings["weight_decay"] < 0 or settings["energy_temperature"] <= 0
            or not 0 < settings["known_acceptance"] <= 1
            or not 0 <= settings["flip_probability"] <= 1
            or not 0 <= settings["label_smoothing"] < 1 or not 0 <= settings["drop_path_rate"] < 1):
        raise ValueError("Learning-rate, regularization, augmentation or scoring value out of range")
    clip = settings.get("gradient_clip")
    if "gradient_clip" not in settings or (clip is not None and
            (type(clip) not in {float, int} or not math.isfinite(clip) or clip <= 0)):
        raise ValueError("Specify positive gradient_clip or null")
    for name, length in (("mean", 3), ("std", 3), ("betas", 2)):
        values = settings.get(name)
        if not isinstance(values, list) or len(values) != length or any(
            type(value) not in {float, int} or not math.isfinite(value) for value in values
        ):
            raise ValueError(f"Invalid recipe values for {name}")
    if (any(not 0 <= value <= 1 for value in settings["mean"])
            or any(value <= 0 for value in settings["std"])
            or any(not 0 <= value < 1 for value in settings["betas"])):
        raise ValueError("Invalid RGB normalization or AdamW betas")
    if settings.get("precision") not in {"fp32", "bf16", "fp16"}:
        raise ValueError("Specify fp32, bf16, or fp16 precision")
    if settings.get("resampling") not in {"bilinear", "bicubic"}:
        raise ValueError("Specify an aspect-preserving square resampling policy")
    if settings.get("selection_condition") not in {"original", "foreground"}:
        raise ValueError("Specify one known validation image condition shared by both trained models")
    allowed = set(integers) | {"pin_memory", "gradient_checkpointing", "lr", "min_lr", "weight_decay",
                              "label_smoothing", "drop_path_rate", "flip_probability", "known_acceptance",
                              "energy_temperature", "gradient_clip", "mean", "std", "betas", "precision",
                              "resampling", "selection_condition"}
    if settings.keys() != allowed:
        raise ValueError(f"Unexpected recipe keys: {sorted(settings.keys() - allowed)}")
    if model_id == HIERA_MODEL and (settings["label_smoothing"] or settings["drop_path_rate"]
                                   or settings["gradient_checkpointing"]):
        raise ValueError("Hiera requires plain cross-entropy and the standard backbone settings")
    return settings


def require_training_authorization(profile, authorized, fallback_authorized):
    if not authorized:
        raise PermissionError("Real training requires --authorize-training")
    if profile["group"] == "optional_benchmark":
        raise PermissionError("The optional benchmark configuration is reserved for separately approved execution")
    if profile["group"] == "conditional" and not fallback_authorized:
        raise PermissionError("A separate --authorize-fallback is required for transfer learning")
