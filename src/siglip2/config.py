"""Shared fixed-grid recipe for paired SigLIP 2 fine-tuning and reference evaluation."""

import json
import math
from pathlib import Path

from convnextv2.config import validate_fields
from standard_vit.repro import validate_repeat_policy_fields

DEFAULT = Path(__file__).resolve().parents[2] / "configs" / "siglip2.json"
OPTIONAL_SECTIONS = frozenset({"max_supported_repeats", "reserved_additional_repeat_seeds"})
CACHE_ROOT = DEFAULT.parents[1] / ".cache" / "siglip2"
PROFILES = {
    "SIGLIP2-E1": "original",
    "SIGLIP2-E2": "E2",
    "SIGLIP2-E3": "E3",
    "SIGLIP2-E4": "foreground",
    "SIGLIP2-E5": "E5",
}
ALL_CANONICAL_PROFILES = {f"SIGLIP2-E{n}": f"E{n}" for n in range(1, 6)}
PENDING_ADAPTER_PROFILES: frozenset[str] = frozenset()
REFERENCE = "SIGLIP2-PRETRAINED"


def load_config(path):
    template = json.loads(DEFAULT.read_text(encoding="utf-8"))
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    from experiments.q8 import validation_view
    original = config
    config = validation_view(original, "siglip2")
    validate_fields(
        {k: v for k, v in config.items() if k not in OPTIONAL_SECTIONS},
        {k: v for k, v in template.items() if k not in OPTIONAL_SECTIONS},
    )
    validate_repeat_policy_fields(config, repeats_key="repeats")
    for key in ("seed", "model", "checkpoint", "revision", "prompt_template"):
        if config[key] != template[key]:
            raise ValueError(f"Primary SigLIP 2 recipe requires {key}={template[key]}")
    settings = config["input"]
    for key in ("buckets", "resampling", "mean", "std"):
        if settings[key] != template["input"][key]:
            raise ValueError(f"Fixed-resolution SigLIP 2 requires input.{key}={template['input'][key]}")
    runtime, training = config["runtime"], config["training"]
    if (not 0 <= settings["flip_probability"] <= 1 or config["repeats"] < 1
            or min(runtime["micro_batch_size"], runtime["accumulation"]) < 1 or runtime["workers"] < 0
            or runtime["precision"] not in {"auto", "fp16", "bf16", "fp32"}):
        raise ValueError("Invalid SigLIP 2 input or runtime settings")
    if (not 0 <= training["warmup_epochs"] < training["epochs"]
            or not 0 <= training["min_lr"] <= training["lr"] < math.inf or training["lr"] == 0
            or not 0 <= training["weight_decay"] < math.inf
            or not 0 < training["clip_grad_norm"] < math.inf):
        raise ValueError("Invalid AdamW or learning-rate schedule settings")
    if any(not 0 < temperature < math.inf for temperature in config["evaluation"].values()):
        raise ValueError("Scoring temperatures must be positive and finite")
    return original
