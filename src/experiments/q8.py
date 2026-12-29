"""Q8 recipe schema, schedule horizons and completion checks shared by training and preflight."""
from copy import deepcopy
from itertools import count
import json
from pathlib import Path


EARLY_ONLY = "early_stopping_only"
STAGES = {
    "resnet50:train": ("training", "epochs"),
    "vit:supcon_stage1": ("stage1", "epochs"),
    "vit:linear_probe": ("stage2", "epochs"),
    "hiera:mae_pretrain": ("stage1", "epochs"),
    "hiera:finetune": ("stage2", "epochs"),
    "convnextv2:fcmae_pretrain": ("pretrain", "steps"),
    "convnextv2:finetune": ("finetune", "steps"),
    "siglip2:finetune": ("training", "epochs"),
    "dinov3:ssl": ("optimizer", "steps"),
    "dinov3:gram": ("gram", "steps"),
    "dinov3:linear_probe": ("linear", "epochs"),
}
LR_FLOOR_RATIO = 0.01
TEACHER_MOMENTUM_CAP = 0.9999


def policy_config():
    path = Path(__file__).resolve().parents[2] / "configs/checkpoint_policy.json"
    if not path.is_file():
        path = Path.cwd() / "configs/checkpoint_policy.json"
    return json.loads(path.read_text(encoding="utf-8"))


def stage_policy(key):
    config = policy_config()
    if config["selection_condition"] != "foreground":
        raise ValueError("Q8 requires foreground validation")
    return {**config["stages"][key], "selection_condition": config["selection_condition"]}


def early_only(options):
    return options.get("stopping_mode") == EARLY_ONLY


def horizon(options, unit):
    return options["schedule_" + unit] if early_only(options) else options[unit]


def stage_options(recipe, key):
    return recipe[STAGES[key][0]]


def revised_recipe(recipe, architecture):
    """Convert a finite candidate without changing its warmup, batch or reference LR."""
    result = deepcopy(recipe)
    for key, (section, unit) in STAGES.items():
        if key.split(":")[0] != architecture:
            continue
        options = result[section]
        options["stopping_mode"] = EARLY_ONLY
        options["schedule_" + unit] = options.pop(unit)
        options["checkpoint_policy"] = stage_policy(key)
        if key in {"resnet50:train", "dinov3:linear_probe"}:
            options["lr_floor_ratio"] = LR_FLOOR_RATIO
        if key == "dinov3:ssl":
            options["teacher_momentum_cap"] = TEACHER_MOMENTUM_CAP
    return result


def validation_view(recipe, architecture):
    """Use the existing strict finite-schema validators for common fields only."""
    keys = [key for key in STAGES if key.split(":")[0] == architecture]
    if not any(early_only(stage_options(recipe, k)) for k in keys):
        return recipe
    if recipe.get("selection_condition", "foreground") != "foreground":
        raise ValueError("Q8 requires foreground validation")
    view = deepcopy(recipe)
    for key in keys:
        section, unit = STAGES[key]
        options = view[section]
        if (not early_only(options) or unit in options or "schedule_" + unit not in options
                or options.get("checkpoint_policy") != stage_policy(key)):
            raise ValueError(f"Mixed stopping modes or stale checkpoint policy for {key}")
        options.pop("stopping_mode")
        options.pop("checkpoint_policy")
        options[unit] = options.pop("schedule_" + unit)
        if type(options[unit]) is not int or options[unit] < 1:
            raise ValueError(f"Invalid schedule horizon for {key}")
        if key in {"resnet50:train", "dinov3:linear_probe"}:
            if options.pop("lr_floor_ratio", None) != LR_FLOOR_RATIO:
                raise ValueError(f"Invalid LR floor for {key}")
        elif key == "dinov3:ssl":
            if options.pop("teacher_momentum_cap", None) != TEACHER_MOMENTUM_CAP:
                raise ValueError("Invalid teacher momentum cap")
        if "min_lr" in options and options["min_lr"] <= 0:
            raise ValueError(f"Early-stopping-only requires positive minimum LR for {key}")
    return view


def epochs(options, start):
    """Zero-based epoch indices. Only finite recipes end at a fixed epoch."""
    return count(start) if early_only(options) else range(start, options["epochs"])


def at_limit(options, completed, unit):
    return not early_only(options) and completed == options[unit]


def completed(options, state, progress, unit):
    selection = state.get("selection") or {}
    reason = selection.get("stopping_reason")
    if early_only(options):
        expected = options["checkpoint_policy"]
        key = f"{expected['architecture']}:{expected['stage']}"
        if expected != stage_policy(key):
            raise ValueError("Stale checkpoint policy")
        policy = selection.get("policy", {})
        if (selection.get("stage_key") != key or selection.get("mode") != expected["mode"]
                or selection.get("primary_metric") != expected["primary_metric"]
                or policy.get("stopping_mode") != EARLY_ONLY
                or policy.get("checkpoint_policy") != options["checkpoint_policy"]
                or policy.get("schedule") != {k: v for k, v in options.items() if k != "checkpoint_policy"}
                or policy.get("min_delta") != options["checkpoint_policy"]["min_delta"]
                or policy.get("patience") != options["checkpoint_policy"]["patience"]):
            raise ValueError("Checkpoint policy does not match the recipe")
        return (reason == "early_stopping"
                and selection.get("patience_counter") == options["checkpoint_policy"]["patience"]
                and selection.get("best_epoch") is not None
                and 1 <= selection["best_epoch"] <= len(selection["history"]))
    return reason == "early_stopping" or (reason in (None, "maximum_budget") and at_limit(options, progress, unit))
