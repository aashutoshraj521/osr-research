"""Deterministic progressive batch-size schedule and cosine-calibrated LR mapping."""

import math

from standard_vit.repro import json_digest

SCHEDULE_POLICY = "adaptive_progressive_cosine_v1"
SCHEDULE_VERSION = 1
LR_SCALING_POLICY = "linear_noise_scale_v1"
SCHEDULE_FIELDS = frozenset({
    "policy", "version", "reference_batch_size", "max_effective_batch_size",
    "lr_scaling_policy", "phases",
})
PHASE_FIELDS = frozenset({
    "start_epoch", "end_epoch", "physical_batch_size", "accumulation",
    "effective_batch_size",
})


def _is_pos_int(value):
    return type(value) is int and value >= 1


def validate_batch_schedule(schedule, *, epochs, micro_batch_size, reference_batch_size=None,
                            accumulation=None):
    """Validate a versioned progressive effective batch-size schedule."""
    if not isinstance(schedule, dict) or set(schedule) != SCHEDULE_FIELDS:
        raise ValueError(f"batch_schedule requires exact fields {sorted(SCHEDULE_FIELDS)}")
    if schedule["policy"] != SCHEDULE_POLICY:
        raise ValueError(f"Unsupported batch_schedule.policy: {schedule['policy']!r}")
    if type(schedule["version"]) is not int or schedule["version"] != SCHEDULE_VERSION:
        raise ValueError(f"Unsupported batch_schedule.version: {schedule['version']!r}")
    if schedule["lr_scaling_policy"] != LR_SCALING_POLICY:
        raise ValueError(f"Unsupported batch_schedule.lr_scaling_policy: {schedule['lr_scaling_policy']!r}")
    ref_bs = schedule["reference_batch_size"]
    max_bs = schedule["max_effective_batch_size"]
    if not _is_pos_int(ref_bs) or not _is_pos_int(max_bs) or max_bs < ref_bs:
        raise ValueError("Require positive integer reference_batch_size <= max_effective_batch_size")
    if reference_batch_size is not None and ref_bs != reference_batch_size:
        raise ValueError("batch_schedule.reference_batch_size must match training.reference_batch_size")
    if not _is_pos_int(epochs) or not _is_pos_int(micro_batch_size):
        raise ValueError("Require positive integer epochs and micro_batch_size")
    phases = schedule["phases"]
    if not isinstance(phases, list) or not phases:
        raise ValueError("batch_schedule.phases must be a non-empty list")

    expected_start = 1
    prev_effective = 0
    observed_max = 0
    for idx, phase in enumerate(phases, start=1):
        if not isinstance(phase, dict) or set(phase) != PHASE_FIELDS:
            raise ValueError(f"batch_schedule.phases[{idx}] requires exact fields {sorted(PHASE_FIELDS)}")
        start, end = phase["start_epoch"], phase["end_epoch"]
        phys, accum, eff = (phase["physical_batch_size"], phase["accumulation"], phase["effective_batch_size"])
        if any(not _is_pos_int(v) for v in (start, end, phys, accum, eff)):
            raise ValueError(f"batch_schedule.phases[{idx}] fields must be positive integers")
        if start != expected_start or end < start:
            raise ValueError(f"batch_schedule.phases[{idx}] must start at epoch {expected_start} with end >= start")
        if phys != micro_batch_size:
            raise ValueError(
                f"batch_schedule.phases[{idx}].physical_batch_size ({phys}) must match "
                f"runtime.micro_batch_size ({micro_batch_size})"
            )
        if eff != phys * accum:
            raise ValueError(
                f"batch_schedule.phases[{idx}].effective_batch_size ({eff}) != {phys} * {accum}"
            )
        if eff < prev_effective:
            raise ValueError("Progressive batch_schedule effective_batch_size must be non-decreasing across phases")
        if eff > max_bs:
            raise ValueError(
                f"batch_schedule.phases[{idx}].effective_batch_size ({eff}) exceeds "
                f"max_effective_batch_size ({max_bs})"
            )
        expected_start = end + 1
        prev_effective = eff
        observed_max = max(observed_max, eff)

    if expected_start - 1 != epochs:
        raise ValueError(f"batch_schedule phases must cover epochs 1..{epochs} contiguously")
    if observed_max != max_bs:
        raise ValueError(f"batch_schedule.max_effective_batch_size ({max_bs}) must equal max phase effective size ({observed_max})")
    if accumulation is not None and phases[0]["accumulation"] != accumulation:
        raise ValueError(
            f"batch_schedule.phases[1].accumulation ({phases[0]['accumulation']}) must match "
            f"runtime.accumulation ({accumulation})"
        )
    return schedule


def phase_for_epoch(schedule, epoch_index):
    """Return (1-based phase_index, phase_dict) for a 0-based epoch index."""
    epoch_num = epoch_index + 1
    for idx, phase in enumerate(schedule["phases"], start=1):
        if phase["start_epoch"] <= epoch_num <= phase["end_epoch"]:
            return idx, phase
    raise ValueError(f"Epoch {epoch_num} is outside the configured batch_schedule")


def transition_epochs(schedule):
    """Return 1-based epochs where target effective_batch_size changes."""
    result = []
    prev_eff = None
    for phase in schedule["phases"]:
        eff = phase["effective_batch_size"]
        if prev_eff is not None and eff != prev_eff:
            result.append(phase["start_epoch"])
        prev_eff = eff
    return result


def schedule_identity(schedule, *, dynamic=None):
    """Return canonical identity metadata recorded in adaptive checkpoints."""
    identity = {
        "policy": schedule["policy"],
        "version": schedule["version"],
        "lr_scaling_policy": schedule["lr_scaling_policy"],
        "batch_schedule_sha256": json_digest(schedule),
        "reference_batch_size": schedule["reference_batch_size"],
        "max_effective_batch_size": schedule["max_effective_batch_size"],
        "transition_epochs": transition_epochs(schedule),
    }
    if dynamic is not None:
        identity["bucket_bank_sha256"] = dynamic["bucket_bank_sha256"]
        identity["noise_atlas_sha256"] = dynamic["noise_atlas_sha256"]
    return identity


def build_adaptive_plan(num_samples, schedule, *, epochs, warmup_epochs, reference_lr, dynamic):
    """Compute per-epoch update/exposure plan and fixed-batch reference reduction metrics."""
    if not _is_pos_int(num_samples):
        raise ValueError("num_samples must be a positive integer")
    if not (0 <= warmup_epochs < epochs):
        raise ValueError("Require 0 <= warmup_epochs < epochs")
    if not (0 < reference_lr < math.inf):
        raise ValueError("Require positive finite reference_lr")

    ref_bs = schedule["reference_batch_size"]
    ref_updates_per_epoch = math.ceil(num_samples / ref_bs) if dynamic else (num_samples // ref_bs)
    if ref_updates_per_epoch < 1:
        raise ValueError("Known training sample count is below the reference effective batch size")
    ref_steps = ref_updates_per_epoch * epochs
    ref_warmup_steps = ref_updates_per_epoch * warmup_epochs
    ref_epoch_exposures = num_samples if dynamic else ref_updates_per_epoch * ref_bs
    ref_total_updates = ref_steps
    ref_total_exposures = ref_epoch_exposures * epochs

    transitions = set(transition_epochs(schedule))
    epoch_specs = []
    cumulative = 0
    total_exposures = 0
    for epoch_index in range(epochs):
        phase_idx, phase = phase_for_epoch(schedule, epoch_index)
        eff = phase["effective_batch_size"]
        updates = math.ceil(num_samples / eff) if dynamic else (num_samples // eff)
        if updates < 1:
            raise ValueError(
                f"Known training sample count ({num_samples}) is below effective batch size ({eff}) "
                f"at epoch {epoch_index + 1}"
            )
        epoch_exposures = num_samples if dynamic else updates * eff
        dropped = 0 if dynamic else num_samples - epoch_exposures
        last_group_size = (num_samples - (updates - 1) * eff) if dynamic else eff
        epoch_specs.append({
            "epoch": epoch_index + 1,
            "phase_index": phase_idx,
            "start_epoch": phase["start_epoch"],
            "end_epoch": phase["end_epoch"],
            "physical_batch_size": phase["physical_batch_size"],
            "accumulation": phase["accumulation"],
            "effective_batch_size": eff,
            "is_batch_size_transition": (epoch_index + 1) in transitions,
            "planned_updates": updates,
            "cumulative_updates_start": cumulative,
            "cumulative_updates_end": cumulative + updates,
            "planned_exposures": epoch_exposures,
            "dropped_tail": dropped,
            "last_group_size": last_group_size,
        })
        cumulative += updates
        total_exposures += epoch_exposures

    return {
        "reference_batch_size": ref_bs,
        "reference_lr": reference_lr,
        "lr_scaling_policy": schedule["lr_scaling_policy"],
        "reference_updates_per_epoch": ref_updates_per_epoch,
        "reference_steps": ref_steps,
        "reference_warmup_steps": ref_warmup_steps,
        "reference_total_updates": ref_total_updates,
        "reference_total_exposures": ref_total_exposures,
        "planned_total_updates": cumulative,
        "planned_sample_exposures": total_exposures,
        "transition_epochs": sorted(transitions),
        "theoretical_update_reduction": (ref_total_updates - cumulative) / ref_total_updates,
        "epochs": epoch_specs,
    }


def reference_step_for_update(epoch_spec, ref_schedule, exposures_before_in_epoch):
    """Map epoch and sample-exposure progress to the original fixed-batch cosine step coordinate.

    At constant B_e == B_0 this matches integer step coordinates (0..T_0-1) exactly,
    including both the initial warmup step and the final zero-LR cosine endpoint.
    """
    epoch_index = epoch_spec["epoch"] - 1
    ref_u = ref_schedule["updates_per_epoch"]
    updates = epoch_spec["planned_updates"]
    epochs = ref_schedule["epochs"]
    warmup_epochs = ref_schedule["warmup_epochs"]

    if updates == 1:
        if epoch_index < warmup_epochs:
            return float((epoch_index + 1) * ref_u - 1)
        if epoch_index == epochs - 1:
            return float(ref_schedule["steps"] - 1)
        return float(epoch_index * ref_u)

    preceding_span = epoch_spec["planned_exposures"] - epoch_spec["last_group_size"]
    if preceding_span <= 0:
        frac = 0.0
    else:
        frac = min(1.0, max(0.0, exposures_before_in_epoch / preceding_span))
    return float(epoch_index * ref_u + frac * (ref_u - 1))


def epoch_plan(adaptive_plan, index, *, extend=False):
    """Continue the last batch phase without extending the stored schedule table."""
    plans = adaptive_plan["epochs"]
    if index < len(plans):
        return plans[index]
    if not extend:
        raise ValueError("Epoch outside finite schedule")
    last = plans[-1]
    start = last["cumulative_updates_end"] + (index - len(plans)) * last["planned_updates"]
    return {**last, "epoch": index + 1, "is_batch_size_transition": False,
            "cumulative_updates_start": start, "cumulative_updates_end": start + last["planned_updates"]}


def adaptive_lr_values(epoch_spec, ref_schedule, exposures_before_in_epoch, multiplier_fn):
    """Return (ref_step, reference_cos_lr, actual_adaptive_lr) without double scaling."""
    ref_step = reference_step_for_update(epoch_spec, ref_schedule, exposures_before_in_epoch)
    ref_step = min(ref_step, ref_schedule["steps"] - 1)
    ref_lr = ref_schedule["lr"] * multiplier_fn(ref_step, ref_schedule)
    scale_factor = epoch_spec["effective_batch_size"] / ref_schedule["reference_batch_size"]
    actual_lr = ref_lr * scale_factor
    return ref_step, ref_lr, actual_lr


def initial_scheduler_state(schedule, adaptive_plan, ref_schedule, multiplier_fn):
    """Construct the deterministic JSON/weights_only-safe schedule state dict."""
    first = adaptive_plan["epochs"][0]
    ref_step, ref_lr, actual_lr = adaptive_lr_values(first, ref_schedule, 0, multiplier_fn)
    return {
        "policy": schedule["policy"],
        "version": schedule["version"],
        "lr_scaling_policy": schedule["lr_scaling_policy"],
        "base_lrs": [ref_schedule["lr"]],
        "reference_batch_size": ref_schedule["reference_batch_size"],
        "reference_updates_per_epoch": ref_schedule["updates_per_epoch"],
        "reference_steps": ref_schedule["steps"],
        "reference_warmup_steps": ref_schedule["warmup_steps"],
        "completed_epochs": 0,
        "cumulative_updates": 0,
        "last_phase_index": None,
        "last_effective_batch_size": None,
        "last_ref_step": None,
        "last_ref_lr": None,
        "last_actual_lr": None,
        "next_epoch": first["epoch"],
        "next_phase_index": first["phase_index"],
        "next_effective_batch_size": first["effective_batch_size"],
        "next_ref_step": ref_step,
        "next_ref_lr": ref_lr,
        "next_actual_lr": actual_lr,
        "_last_lr": [actual_lr],
    }


def advance_scheduler_state(state, epoch_spec, adaptive_plan, ref_schedule, multiplier_fn,
                            *, last_ref_step, last_ref_lr, last_actual_lr, cumulative_updates,
                            epoch_completed):
    """Return updated schedule state after a successful optimizer update or epoch completion."""
    completed_epochs = epoch_spec["epoch"] if epoch_completed else epoch_spec["epoch"] - 1
    next_epoch_idx = epoch_spec["epoch"] if epoch_completed else None
    extend = ref_schedule.get("extend", False)
    if next_epoch_idx is not None and (extend or next_epoch_idx < len(adaptive_plan["epochs"])):
        nxt = epoch_plan(adaptive_plan, next_epoch_idx, extend=extend)
        next_step, next_ref_lr, next_actual_lr = adaptive_lr_values(nxt, ref_schedule, 0, multiplier_fn)
        next_fields = {
            "next_epoch": nxt["epoch"],
            "next_phase_index": nxt["phase_index"],
            "next_effective_batch_size": nxt["effective_batch_size"],
            "next_ref_step": next_step,
            "next_ref_lr": next_ref_lr,
            "next_actual_lr": next_actual_lr,
        }
    elif epoch_completed:
        next_fields = {
            "next_epoch": None,
            "next_phase_index": None,
            "next_effective_batch_size": None,
            "next_ref_step": None,
            "next_ref_lr": None,
            "next_actual_lr": None,
        }
    else:
        next_fields = {
            "next_epoch": epoch_spec["epoch"],
            "next_phase_index": epoch_spec["phase_index"],
            "next_effective_batch_size": epoch_spec["effective_batch_size"],
            "next_ref_step": None,
            "next_ref_lr": None,
            "next_actual_lr": None,
        }
    return {
        **state,
        "completed_epochs": completed_epochs,
        "cumulative_updates": cumulative_updates,
        "last_phase_index": epoch_spec["phase_index"],
        "last_effective_batch_size": epoch_spec["effective_batch_size"],
        "last_ref_step": last_ref_step,
        "last_ref_lr": last_ref_lr,
        "last_actual_lr": last_actual_lr,
        **next_fields,
        "_last_lr": [last_actual_lr],
    }
