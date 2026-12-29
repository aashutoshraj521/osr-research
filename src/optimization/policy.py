"""Reusable optimization-policy primitives for all six OSR architectures.

Design guarantees:
- Preserves architecture-specific parameter groups, AdamW betas/eps, weight-decay
  exclusions, layer-wise LR decay, patch LR multipliers, and legacy scheduler endpoints.
- Supports fixed effective batch size, linear warmup, cosine decay, reference LR/batch
  scaling, gradient accumulation, gradient clipping, AMP GradScaler handling, and
  optional predetermined exposure-based progressive effective batch-size scheduling.
- Advances optimization-dependent schedule state ONLY on successful optimizer updates.
- Never mutates AdamW betas or eps across batch-size transitions; explicitly documents
  that the LR-only sqrt scaling rule is NOT theoretically equivalent to the full Adam
  scaling rule of Malladi et al., NeurIPS 2022.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import torch

try:
    import psutil
except ImportError:  # pragma: no cover - optional telemetry dependency
    psutil = None


OPTIMIZATION_POLICY_VERSION = "1.0"
ADAMW_PROGRESSIVE_POLICY = "adamw_progressive_sqrt_v1"
RESNET_PROGRESSIVE_POLICY = "adaptive_progressive_cosine_v1"
DEFAULT_MIN_LR_RATIO = 0.01
DEFAULT_SUPERVISED_WARMUP_FRACTION = 0.05
DEFAULT_MAE_WARMUP_FRACTION = 0.05
DEFAULT_SUPCON_STAGE1_WARMUP_FRACTION = 0.10
SUPPORTED_SCALING_RULES = ("none", "sqrt", "linear", "sqrt_wrt_1024")
SUPPORTED_ENDPOINT_MODES = ("inclusive_minus_one", "dinov3_step")
DEFAULT_ADAMW_PHASE_FRACTIONS = ((0.60, 1), (0.20, 2), (0.20, 4))

MALLADI_2022_CAVEAT = (
    "Experimental LR-only heuristic: scaled_lr = cosine_reference_lr * "
    "sqrt(current_effective_batch / reference_effective_batch), keeping AdamW "
    "betas and epsilon fixed across batch transitions. This is NOT theoretically "
    "equivalent to the full Adam SDE scaling rule of Malladi et al. (NeurIPS 2022), "
    "which also adjusts beta1, beta2, and epsilon with batch size."
)


def _is_pos_int(value) -> bool:
    return type(value) is int and value >= 1


def _is_nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def scale_batch_lr(
    reference_lr: float,
    current_effective_batch: int,
    reference_effective_batch: int,
    rule: str = "none",
    *,
    lr_cap: float | None = None,
    already_scaled: bool = False,
) -> float:
    """Scale a reference LR for an effective batch size with double-scaling and cap guards."""
    if not _is_finite_number(reference_lr) or reference_lr <= 0:
        raise ValueError(f"reference_lr must be positive and finite, got {reference_lr!r}")
    if not _is_pos_int(current_effective_batch) or not _is_pos_int(reference_effective_batch):
        raise ValueError("Effective and reference batch sizes must be positive integers")
    if rule not in SUPPORTED_SCALING_RULES:
        raise ValueError(f"Unsupported lr scaling rule {rule!r}; expected one of {SUPPORTED_SCALING_RULES}")
    if lr_cap is not None and (not _is_finite_number(lr_cap) or lr_cap <= 0):
        raise ValueError(f"lr_cap must be positive and finite or None, got {lr_cap!r}")

    if already_scaled and rule != "none":
        if rule == "sqrt_wrt_1024" and current_effective_batch != 1024:
            raise ValueError("Double LR scaling blocked: reference_lr is already scaled for batch size")
        if rule != "sqrt_wrt_1024" and current_effective_batch != reference_effective_batch:
            raise ValueError("Double LR scaling blocked: reference_lr is already scaled for batch size")

    if rule == "none":
        scaled = float(reference_lr)
    elif rule == "sqrt":
        scaled = float(reference_lr) * math.sqrt(current_effective_batch / reference_effective_batch)
    elif rule == "linear":
        scaled = float(reference_lr) * (current_effective_batch / reference_effective_batch)
    else:  # "sqrt_wrt_1024" (matches existing DINOv3 SSL/Gram policy)
        scaled = float(reference_lr) * math.sqrt(current_effective_batch / 1024.0)

    if lr_cap is not None:
        scaled = min(scaled, float(lr_cap))
    return scaled


def warmup_cosine_lr_multiplier(
    update_index: int,
    total_updates: int,
    *,
    warmup_updates: int,
    min_lr_ratio: float = DEFAULT_MIN_LR_RATIO,
    endpoint_mode: str = "inclusive_minus_one",
) -> float:
    """Compute linear-warmup + cosine-decay multiplier preserving legacy endpoints.

    Modes:
    - ``inclusive_minus_one``: matches ``standard_vit``, ``vit_supcon``, ``hiera_mae``,
      ``convnextv2``, and ``siglip2`` (hits exact ``1.0`` at end of warmup and exact
      ``min_lr_ratio`` at step ``total_updates - 1``).
    - ``dinov3_step``: matches ``dinov3.trainer.schedules`` exactly
      (``step / (warmup - 1)`` warmup and ``(step - warmup) / (total - warmup)`` cosine).
    """
    if not _is_pos_int(total_updates):
        raise ValueError(f"total_updates must be a positive integer, got {total_updates!r}")
    if not _is_nonneg_int(warmup_updates) or warmup_updates >= total_updates:
        raise ValueError(f"Require 0 <= warmup_updates ({warmup_updates}) < total_updates ({total_updates})")
    if not _is_finite_number(min_lr_ratio) or not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError(f"min_lr_ratio must lie in [0, 1], got {min_lr_ratio!r}")
    if endpoint_mode not in SUPPORTED_ENDPOINT_MODES:
        raise ValueError(f"Unsupported endpoint_mode {endpoint_mode!r}; expected one of {SUPPORTED_ENDPOINT_MODES}")

    floor = float(min_lr_ratio)
    if endpoint_mode == "dinov3_step":
        if update_index < warmup_updates:
            return (update_index / (warmup_updates - 1)) if warmup_updates > 1 else 0.0
        length = total_updates - warmup_updates
        step = update_index - warmup_updates
        return floor + (1.0 - floor) * (1.0 + math.cos(math.pi * step / length)) / 2.0

    # inclusive_minus_one (legacy endpoint parity across standard_vit/vit_supcon/hiera_mae/convnextv2/siglip2)
    if update_index < warmup_updates:
        return (update_index + 1) / warmup_updates
    if total_updates - warmup_updates == 1:
        return 1.0 if update_index < total_updates else floor
    progress = min(1.0, max(0.0, (update_index - warmup_updates) / max(1, total_updates - warmup_updates - 1)))
    return floor + (1.0 - floor) * (1.0 + math.cos(math.pi * progress)) / 2.0


def warmup_cosine_lr(
    update_index: int,
    total_updates: int,
    *,
    peak_lr: float,
    min_lr: float,
    warmup_updates: int,
    endpoint_mode: str = "inclusive_minus_one",
) -> float:
    """Return absolute learning rate for ``update_index`` under linear warmup + cosine decay."""
    if not _is_finite_number(peak_lr) or peak_lr <= 0:
        raise ValueError(f"peak_lr must be positive and finite, got {peak_lr!r}")
    if not _is_finite_number(min_lr) or not 0.0 <= min_lr <= peak_lr:
        raise ValueError(f"Require 0 <= min_lr ({min_lr}) <= peak_lr ({peak_lr})")
    mult = warmup_cosine_lr_multiplier(
        update_index,
        total_updates,
        warmup_updates=warmup_updates,
        min_lr_ratio=float(min_lr) / float(peak_lr),
        endpoint_mode=endpoint_mode,
    )
    return float(peak_lr) * mult


def build_exposure_progressive_schedule(
    total_exposures: int,
    *,
    reference_effective_batch: int,
    physical_micro_batch: int,
    phase_specs: tuple[tuple[float, int], ...] = DEFAULT_ADAMW_PHASE_FRACTIONS,
    lr_scaling_rule: str = "sqrt",
    max_lr_cap: float | None = None,
    max_transition_lr_ratio: float | None = None,
    transition_ramp_updates: int = 0,
    policy: str = ADAMW_PROGRESSIVE_POLICY,
) -> dict:
    """Build a predetermined sample-exposure-based progressive schedule for AdamW.

    Default experimental split:
    - First 60% of sample-exposure budget: 1x reference effective batch size.
    - Next 20% of sample-exposure budget: 2x reference effective batch size.
    - Final 20% of sample-exposure budget: 4x reference effective batch size.
    """
    if not _is_pos_int(total_exposures):
        raise ValueError("total_exposures must be a positive integer")
    if not _is_pos_int(reference_effective_batch) or not _is_pos_int(physical_micro_batch):
        raise ValueError("Batch sizes must be positive integers")
    if reference_effective_batch % physical_micro_batch != 0:
        raise ValueError(
            f"reference_effective_batch ({reference_effective_batch}) must be divisible by "
            f"physical_micro_batch ({physical_micro_batch})"
        )
    if not phase_specs:
        raise ValueError("phase_specs must be non-empty")
    total_frac = sum(float(frac) for frac, _mult in phase_specs)
    if not math.isclose(total_frac, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"phase_specs fractions must sum to 1.0, got {total_frac!r}")

    phases = []
    start_exposure = 0
    prev_mult = 0
    cumulative_planned_updates = 0
    for idx, (frac, mult) in enumerate(phase_specs, start=1):
        if not _is_finite_number(frac) or frac <= 0:
            raise ValueError(f"Phase {idx} fraction must be positive, got {frac!r}")
        if not _is_pos_int(mult) or mult < prev_mult:
            raise ValueError(f"Phase {idx} batch multiplier must be positive and non-decreasing, got {mult!r}")
        eff_batch = reference_effective_batch * mult
        accum = eff_batch // physical_micro_batch
        if idx == len(phase_specs):
            end_exposure = total_exposures
        else:
            span = max(1, round(total_exposures * float(frac)))
            end_exposure = min(total_exposures, start_exposure + span)
        if end_exposure < start_exposure:
            raise ValueError(f"Phase {idx} has empty exposure interval")
        span_exposures = end_exposure - start_exposure
        planned_updates = math.ceil(span_exposures / eff_batch) if span_exposures > 0 else 0
        phases.append({
            "phase_index": idx,
            "fraction": float(frac),
            "batch_multiplier": mult,
            "start_exposure": start_exposure,
            "end_exposure": end_exposure,
            "physical_micro_batch": physical_micro_batch,
            "accumulation": accum,
            "effective_batch_size": eff_batch,
            "planned_exposures": span_exposures,
            "planned_updates": planned_updates,
        })
        start_exposure = end_exposure
        prev_mult = mult
        cumulative_planned_updates += planned_updates

    schedule = {
        "policy": policy,
        "version": 1,
        "total_exposures": total_exposures,
        "reference_effective_batch": reference_effective_batch,
        "physical_micro_batch": physical_micro_batch,
        "max_effective_batch": phases[-1]["effective_batch_size"],
        "lr_scaling_rule": lr_scaling_rule,
        "max_lr_cap": max_lr_cap,
        "max_transition_lr_ratio": max_transition_lr_ratio,
        "transition_ramp_updates": transition_ramp_updates,
        "mutates_adamw_betas_or_eps": False,
        "theoretical_note": MALLADI_2022_CAVEAT if lr_scaling_rule == "sqrt" else None,
        "planned_total_updates": cumulative_planned_updates,
        "fixed_reference_updates": math.ceil(total_exposures / reference_effective_batch),
        "phases": phases,
    }
    return validate_adamw_progressive_schedule(schedule)


def validate_adamw_progressive_schedule(schedule: dict) -> dict:
    """Validate an experimental AdamW progressive batch-size schedule fail-closed."""
    if not isinstance(schedule, dict):
        raise ValueError("Progressive schedule must be a dict")
    if schedule.get("policy") != ADAMW_PROGRESSIVE_POLICY:
        raise ValueError(f"Unsupported progressive policy {schedule.get('policy')!r}")
    if schedule.get("version") != 1:
        raise ValueError(f"Unsupported progressive schedule version {schedule.get('version')!r}")
    if schedule.get("mutates_adamw_betas_or_eps") is not False:
        raise ValueError("Progressive AdamW schedule must never mutate betas or eps during training")
    if schedule.get("lr_scaling_rule") not in SUPPORTED_SCALING_RULES:
        raise ValueError(f"Unsupported lr_scaling_rule: {schedule.get('lr_scaling_rule')!r}")

    total_exp = schedule.get("total_exposures")
    ref_bs = schedule.get("reference_effective_batch")
    phys_bs = schedule.get("physical_micro_batch")
    if not (_is_pos_int(total_exp) and _is_pos_int(ref_bs) and _is_pos_int(phys_bs)):
        raise ValueError("total_exposures, reference_effective_batch, and physical_micro_batch must be positive ints")
    if ref_bs % phys_bs != 0:
        raise ValueError("reference_effective_batch must be divisible by physical_micro_batch")

    cap = schedule.get("max_lr_cap")
    if cap is not None and (not _is_finite_number(cap) or cap <= 0):
        raise ValueError("max_lr_cap must be positive and finite or None")
    max_ratio = schedule.get("max_transition_lr_ratio")
    if max_ratio is not None and (not _is_finite_number(max_ratio) or max_ratio < 1.0):
        raise ValueError("max_transition_lr_ratio must be >= 1.0 or None")
    ramp = schedule.get("transition_ramp_updates")
    if not _is_nonneg_int(ramp):
        raise ValueError("transition_ramp_updates must be a nonnegative integer")

    phases = schedule.get("phases")
    if not isinstance(phases, list) or not phases:
        raise ValueError("phases must be a non-empty list")
    expected_start = 0
    prev_eff = 0
    for idx, phase in enumerate(phases, start=1):
        start, end = phase["start_exposure"], phase["end_exposure"]
        phys, accum, eff = phase["physical_micro_batch"], phase["accumulation"], phase["effective_batch_size"]
        if start != expected_start or end < start:
            raise ValueError(f"Phase {idx} exposure range must start at {expected_start} with end >= start")
        if phys != phys_bs or not _is_pos_int(accum) or eff != phys * accum:
            raise ValueError(f"Phase {idx} violates physical_micro_batch * accumulation == effective_batch_size")
        if eff < prev_eff:
            raise ValueError("Effective batch size must be non-decreasing across progressive phases")
        expected_start = end
        prev_eff = eff
    if expected_start != total_exp:
        raise ValueError(f"Progressive phases must cover exposures 0..{total_exp} contiguously")
    if schedule.get("max_effective_batch") != prev_eff:
        raise ValueError("max_effective_batch must equal the final phase effective_batch_size")
    return schedule


def validate_policy_spec(spec: dict) -> dict:
    """Validate an architecture/stage optimization policy entry."""
    if not isinstance(spec, dict):
        raise ValueError("Optimization policy spec must be a dict")
    opt_type = spec.get("optimizer")
    if opt_type not in ("adamw", "sgd"):
        raise ValueError(f"Unsupported optimizer {opt_type!r}; expected 'adamw' or 'sgd'")
    ref_bs = spec.get("reference_batch_size")
    if not _is_pos_int(ref_bs):
        raise ValueError(f"reference_batch_size must be a positive integer, got {ref_bs!r}")
    ref_lr = spec.get("peak_lr")
    if not _is_finite_number(ref_lr) or ref_lr <= 0:
        raise ValueError(f"peak_lr must be positive and finite, got {ref_lr!r}")
    min_lr_ratio = spec.get("min_lr_ratio")
    if min_lr_ratio is not None and (not _is_finite_number(min_lr_ratio) or not 0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must lie in [0, 1] or None, got {min_lr_ratio!r}")
    wd = spec.get("weight_decay")
    if wd != "scheduled" and (not _is_finite_number(wd) or wd < 0):
        raise ValueError(f"weight_decay must be nonnegative finite float or 'scheduled', got {wd!r}")
    if opt_type == "adamw":
        betas = spec.get("betas")
        if betas is not None:
            if (
                not isinstance(betas, (list, tuple))
                or len(betas) != 2
                or any(not _is_finite_number(b) or not 0.0 <= b < 1.0 for b in betas)
            ):
                raise ValueError(f"Invalid AdamW betas: {betas!r}")
    else:
        mom = spec.get("momentum")
        if not _is_finite_number(mom) or not 0.0 <= mom < 1.0:
            raise ValueError(f"Invalid SGD momentum: {mom!r}")
    warmup_frac = spec.get("warmup_fraction")
    if warmup_frac is not None and (not _is_finite_number(warmup_frac) or not 0.0 <= warmup_frac < 1.0):
        raise ValueError(f"warmup_fraction must lie in [0, 1) or None, got {warmup_frac!r}")
    if spec.get("lr_scaling_rule", "none") not in SUPPORTED_SCALING_RULES:
        raise ValueError(f"Invalid lr_scaling_rule: {spec.get('lr_scaling_rule')!r}")
    return spec


class ProgressiveAdamWScheduler:
    """Deterministic exposure-indexed AdamW LR scheduler with progressive batch transitions.

    - Keeps AdamW ``betas`` and ``eps`` untouched across all transitions.
    - Prevents double LR scaling via ``pre_scaled_lr`` guard.
    - Bounds transition jumps via ``transition_ramp_updates``, ``max_transition_lr_ratio``,
      and ``max_lr_cap``.
    - Advances optimizer-step state ONLY when ``step(..., succeeded=True)`` is called.
    - Preserves per-group ``lr_multiplier`` and optional ``last_layer`` freeze mask.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        schedule: dict,
        *,
        peak_lr: float,
        min_lr: float,
        warmup_exposures: int,
        endpoint_mode: str = "inclusive_minus_one",
        pre_scaled_lr: bool = False,
    ) -> None:
        if not isinstance(optimizer, torch.optim.AdamW):
            raise TypeError("ProgressiveAdamWScheduler is restricted to torch.optim.AdamW")
        validate_adamw_progressive_schedule(schedule)
        if pre_scaled_lr:
            raise ValueError("Double LR scaling blocked: pass unscaled reference peak_lr with pre_scaled_lr=False")
        if not _is_finite_number(peak_lr) or peak_lr <= 0:
            raise ValueError(f"peak_lr must be positive and finite, got {peak_lr!r}")
        if not _is_finite_number(min_lr) or not 0.0 <= min_lr <= peak_lr:
            raise ValueError(f"Require 0 <= min_lr ({min_lr}) <= peak_lr ({peak_lr})")
        total_exp = schedule["total_exposures"]
        if not _is_nonneg_int(warmup_exposures) or warmup_exposures >= total_exp:
            raise ValueError(f"Require 0 <= warmup_exposures ({warmup_exposures}) < total_exposures ({total_exp})")
        if endpoint_mode not in SUPPORTED_ENDPOINT_MODES:
            raise ValueError(f"Unsupported endpoint_mode {endpoint_mode!r}")

        self.optimizer = optimizer
        self.schedule = schedule
        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.warmup_exposures = int(warmup_exposures)
        self.endpoint_mode = endpoint_mode
        self._initial_betas_and_eps = [
            (tuple(g["betas"]), float(g["eps"])) for g in optimizer.param_groups
        ]

        self.exposures_consumed = 0
        self.successful_updates = 0
        self.skipped_updates = 0
        self.current_phase_index = 1
        self.transition_updates_elapsed = 0
        self.transition_start_lr: float | None = None
        self.last_ref_lr: float | None = None
        self.last_target_scaled_lr: float | None = None
        self.last_applied_lr: float | None = None
        self.last_effective_batch: int | None = None

    def _assert_adamw_hyperparams_unchanged(self) -> None:
        current = [(tuple(g["betas"]), float(g["eps"])) for g in self.optimizer.param_groups]
        if current != self._initial_betas_and_eps:
            raise RuntimeError("AdamW betas or eps changed during progressive batch-size training")

    def phase_for_exposure(self, exposures_before: int) -> dict:
        total = self.schedule["total_exposures"]
        clamped = min(max(0, exposures_before), total - 1)
        for phase in self.schedule["phases"]:
            if phase["start_exposure"] <= clamped < phase["end_exposure"]:
                return phase
        return self.schedule["phases"][-1]

    def current_phase(self) -> dict:
        return self.phase_for_exposure(self.exposures_consumed)

    def _reference_lr(self, exposures_before: int) -> float:
        ref_bs = self.schedule["reference_effective_batch"]
        total_exp = self.schedule["total_exposures"]
        ref_total_updates = max(1, math.ceil(total_exp / ref_bs))
        ref_warmup_updates = (
            min(ref_total_updates - 1, round(self.warmup_exposures / ref_bs))
            if self.warmup_exposures > 0
            else 0
        )
        # Map exposure progress monotonically onto reference update coordinate.
        denom = max(1, total_exp - self.current_phase()["effective_batch_size"])
        frac = min(1.0, max(0.0, exposures_before / denom)) if exposures_before > 0 else 0.0
        ref_step = frac * (ref_total_updates - 1) if ref_total_updates > 1 else 0.0
        if ref_warmup_updates > 0 and ref_step < ref_warmup_updates:
            if self.endpoint_mode == "dinov3_step":
                mult = (ref_step / (ref_warmup_updates - 1)) if ref_warmup_updates > 1 else 0.0
            else:
                mult = (ref_step + 1.0) / ref_warmup_updates
            return self.peak_lr * min(1.0, max(0.0, mult))
        if ref_total_updates - ref_warmup_updates <= 1:
            return self.peak_lr
        floor = self.min_lr / self.peak_lr
        if self.endpoint_mode == "dinov3_step":
            progress = min(1.0, max(0.0, (ref_step - ref_warmup_updates) / max(1, ref_total_updates - ref_warmup_updates)))
        else:
            progress = min(1.0, max(0.0, (ref_step - ref_warmup_updates) / max(1, ref_total_updates - ref_warmup_updates - 1)))
        mult = floor + (1.0 - floor) * (1.0 + math.cos(math.pi * progress)) / 2.0
        return self.peak_lr * mult

    def compute_lr(self, exposures_before: int | None = None) -> dict:
        if exposures_before is None:
            exposures_before = self.exposures_consumed
        phase = self.phase_for_exposure(exposures_before)
        ref_lr = self._reference_lr(exposures_before)
        target_scaled = scale_batch_lr(
            ref_lr,
            phase["effective_batch_size"],
            self.schedule["reference_effective_batch"],
            self.schedule["lr_scaling_rule"],
            lr_cap=self.schedule["max_lr_cap"],
            already_scaled=False,
        )
        applied = target_scaled

        is_new_phase = phase["phase_index"] != self.current_phase_index
        ramp = self.schedule["transition_ramp_updates"]
        max_ratio = self.schedule["max_transition_lr_ratio"]

        if is_new_phase and self.last_applied_lr is not None and ramp > 0:
            base = self.last_applied_lr
            alpha = 1.0 / (ramp + 1)
            applied = base + alpha * (target_scaled - base)
        elif (
            not is_new_phase
            and self.transition_start_lr is not None
            and ramp > 0
            and self.transition_updates_elapsed < ramp
        ):
            alpha = (self.transition_updates_elapsed + 1) / (ramp + 1)
            applied = self.transition_start_lr + alpha * (target_scaled - self.transition_start_lr)

        if max_ratio is not None and self.last_applied_lr is not None and self.last_applied_lr > 0:
            if applied > self.last_applied_lr * max_ratio:
                applied = self.last_applied_lr * max_ratio

        if self.schedule["max_lr_cap"] is not None:
            applied = min(applied, float(self.schedule["max_lr_cap"]))

        return {
            "phase_index": phase["phase_index"],
            "effective_batch_size": phase["effective_batch_size"],
            "accumulation": phase["accumulation"],
            "reference_lr": ref_lr,
            "target_scaled_lr": target_scaled,
            "applied_lr": applied,
            "is_transition": is_new_phase,
        }

    def apply_current_lr(self, *, freeze_last_layer: bool = False) -> dict:
        """Write current scheduled LR into optimizer param groups without changing betas/eps."""
        self._assert_adamw_hyperparams_unchanged()
        info = self.compute_lr(self.exposures_consumed)
        for group in self.optimizer.param_groups:
            frozen = bool(freeze_last_layer and group.get("last_layer", False))
            group["lr"] = 0.0 if frozen else info["applied_lr"] * float(group.get("lr_multiplier", 1.0))
        return info

    def step(self, exposures_in_update: int, *, succeeded: bool) -> dict:
        """Advance schedule state ONLY when the optimizer step succeeded."""
        if not _is_pos_int(exposures_in_update):
            raise ValueError(f"exposures_in_update must be a positive integer, got {exposures_in_update!r}")
        self._assert_adamw_hyperparams_unchanged()
        if not succeeded:
            self.skipped_updates += 1
            return {
                "advanced": False,
                "successful_updates": self.successful_updates,
                "skipped_updates": self.skipped_updates,
                "exposures_consumed": self.exposures_consumed,
                "phase_index": self.current_phase_index,
                "applied_lr": self.last_applied_lr,
            }

        info = self.compute_lr(self.exposures_consumed)
        if info["is_transition"]:
            self.transition_start_lr = self.last_applied_lr
            self.transition_updates_elapsed = 1
            self.current_phase_index = info["phase_index"]
            if self.transition_updates_elapsed >= self.schedule["transition_ramp_updates"]:
                self.transition_start_lr = None
        elif self.transition_start_lr is not None and self.transition_updates_elapsed < self.schedule["transition_ramp_updates"]:
            self.transition_updates_elapsed += 1
            if self.transition_updates_elapsed >= self.schedule["transition_ramp_updates"]:
                self.transition_start_lr = None

        self.last_ref_lr = info["reference_lr"]
        self.last_target_scaled_lr = info["target_scaled_lr"]
        self.last_applied_lr = info["applied_lr"]
        self.last_effective_batch = info["effective_batch_size"]
        self.successful_updates += 1
        self.exposures_consumed += exposures_in_update
        return {
            "advanced": True,
            "successful_updates": self.successful_updates,
            "skipped_updates": self.skipped_updates,
            "exposures_consumed": self.exposures_consumed,
            **info,
        }

    def state_dict(self) -> dict:
        return {
            "policy": self.schedule["policy"],
            "version": self.schedule["version"],
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
            "warmup_exposures": self.warmup_exposures,
            "endpoint_mode": self.endpoint_mode,
            "exposures_consumed": self.exposures_consumed,
            "successful_updates": self.successful_updates,
            "skipped_updates": self.skipped_updates,
            "current_phase_index": self.current_phase_index,
            "transition_updates_elapsed": self.transition_updates_elapsed,
            "transition_start_lr": self.transition_start_lr,
            "last_ref_lr": self.last_ref_lr,
            "last_target_scaled_lr": self.last_target_scaled_lr,
            "last_applied_lr": self.last_applied_lr,
            "last_effective_batch": self.last_effective_batch,
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get("policy") != self.schedule["policy"] or state.get("version") != self.schedule["version"]:
            raise ValueError("ProgressiveAdamWScheduler checkpoint policy/version mismatch")
        self.exposures_consumed = int(state["exposures_consumed"])
        self.successful_updates = int(state["successful_updates"])
        self.skipped_updates = int(state["skipped_updates"])
        self.current_phase_index = int(state["current_phase_index"])
        self.transition_updates_elapsed = int(state["transition_updates_elapsed"])
        self.transition_start_lr = state["transition_start_lr"]
        self.last_ref_lr = state["last_ref_lr"]
        self.last_target_scaled_lr = state["last_target_scaled_lr"]
        self.last_applied_lr = state["last_applied_lr"]
        self.last_effective_batch = state["last_effective_batch"]


def accumulate_and_step(
    parameters,
    optimizer: torch.optim.Optimizer,
    *,
    denominator: float,
    gradient_clip: float | None = None,
    scaler=None,
    on_success: Callable[[], None] | None = None,
    require_all_grads: bool = False,
) -> dict:
    """Normalize accumulated gradients, clip, step with optional AMP scaler, and gate scheduler step.

    Returns ``{"did_step", "grad_norm", "skipped_reason", "new_scale"}``.
    ``on_success`` is invoked ONLY when the optimizer step actually executed.
    """
    if not _is_finite_number(denominator) or denominator <= 0:
        raise ValueError(f"Accumulation denominator must be positive and finite, got {denominator!r}")
    params = list(parameters)
    grads = [p for p in params if p.grad is not None]
    if require_all_grads and len(grads) != len(params):
        raise ValueError(f"Missing gradients on trainable parameters ({len(grads)}/{len(params)})")
    if not grads:
        raise ValueError("No parameter gradients available for optimizer update")

    scaler_enabled = scaler is not None and scaler.is_enabled()
    if scaler_enabled:
        scaler.unscale_(optimizer)

    for p in grads:
        p.grad.div_(float(denominator))

    if gradient_clip is not None:
        if not _is_finite_number(gradient_clip) or gradient_clip <= 0:
            raise ValueError(f"gradient_clip must be positive and finite or None, got {gradient_clip!r}")
        norm = torch.nn.utils.clip_grad_norm_(grads, float(gradient_clip), error_if_nonfinite=not scaler_enabled)
    else:
        norm = torch.nn.utils.get_total_norm([p.grad for p in grads], error_if_nonfinite=not scaler_enabled)

    finite = bool(norm.isfinite())
    if not finite:
        if not scaler_enabled:
            raise FloatingPointError("Nonfinite gradients encountered without AMP GradScaler")
        new_scale = scaler.get_scale() * 0.5
        scaler.update(new_scale=new_scale)
        optimizer.zero_grad(set_to_none=True)
        return {
            "did_step": False,
            "grad_norm": None,
            "skipped_reason": "nonfinite_gradients",
            "new_scale": scaler.get_scale(),
        }

    grad_norm_val = float(norm.detach())
    if scaler_enabled:
        prev_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        new_scale = scaler.get_scale()
        did_step = new_scale >= prev_scale
        optimizer.zero_grad(set_to_none=True)
        if not did_step:
            return {
                "did_step": False,
                "grad_norm": grad_norm_val,
                "skipped_reason": "amp_scale_reduced",
                "new_scale": new_scale,
            }
    else:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        new_scale = None

    if on_success is not None:
        on_success()
    return {
        "did_step": True,
        "grad_norm": grad_norm_val,
        "skipped_reason": None,
        "new_scale": new_scale,
    }


class OptimizationStepTracker:
    """Tracks wall-clock throughput, optimizer updates, grad norms, LR trajectory, memory, and target ETA."""

    def __init__(self, *, validation_target: float | None = None, higher_is_better: bool = True) -> None:
        self.validation_target = validation_target
        self.higher_is_better = higher_is_better
        self.start_time = time.perf_counter()
        self.total_exposures = 0
        self.successful_updates = 0
        self.skipped_updates = 0
        self.grad_norms: list[float] = []
        self.lr_trajectory: list[float] = []
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.val_metrics: list[float] = []
        self.time_to_target_seconds: float | None = None

    def record_update(self, *, exposures: int, lr: float, succeeded: bool, grad_norm: float | None = None, train_loss: float | None = None) -> None:
        if succeeded:
            self.successful_updates += 1
            self.total_exposures += int(exposures)
            self.lr_trajectory.append(float(lr))
            if grad_norm is not None and math.isfinite(grad_norm):
                self.grad_norms.append(float(grad_norm))
            if train_loss is not None and math.isfinite(train_loss):
                self.train_losses.append(float(train_loss))
        else:
            self.skipped_updates += 1

    def record_validation(self, *, val_metric: float, val_loss: float | None = None, elapsed_seconds: float | None = None) -> None:
        elapsed = float(elapsed_seconds) if elapsed_seconds is not None else (time.perf_counter() - self.start_time)
        self.val_metrics.append(float(val_metric))
        if val_loss is not None and math.isfinite(val_loss):
            self.val_losses.append(float(val_loss))
        if self.validation_target is not None and self.time_to_target_seconds is None:
            hit = (val_metric >= self.validation_target) if self.higher_is_better else (val_metric <= self.validation_target)
            if hit:
                self.time_to_target_seconds = elapsed

    def summary(self, *, device: torch.device | None = None) -> dict:
        wall = max(time.perf_counter() - self.start_time, 1e-12)
        gpu_vram = (
            int(torch.cuda.max_memory_allocated(device))
            if device is not None and device.type == "cuda" and torch.cuda.is_available()
            else None
        )
        host_ram = int(psutil.Process().memory_info().rss) if psutil is not None else None
        return {
            "wall_clock_seconds": wall,
            "samples_per_second": self.total_exposures / wall,
            "total_exposures": self.total_exposures,
            "successful_optimizer_updates": self.successful_updates,
            "skipped_optimizer_updates": self.skipped_updates,
            "train_loss_last": self.train_losses[-1] if self.train_losses else None,
            "val_loss_last": self.val_losses[-1] if self.val_losses else None,
            "grad_norm_mean": (sum(self.grad_norms) / len(self.grad_norms)) if self.grad_norms else None,
            "grad_norm_max": max(self.grad_norms) if self.grad_norms else None,
            "lr_first": self.lr_trajectory[0] if self.lr_trajectory else None,
            "lr_last": self.lr_trajectory[-1] if self.lr_trajectory else None,
            "peak_gpu_vram_bytes": gpu_vram,
            "host_ram_rss_bytes": host_ram,
            "val_metric_last": self.val_metrics[-1] if self.val_metrics else None,
            "time_to_target_seconds": self.time_to_target_seconds,
        }
