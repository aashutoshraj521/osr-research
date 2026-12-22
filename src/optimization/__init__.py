"""Shared architecture-aware optimization policy, scheduling, and pilot utilities."""

from .pilot import (
    PILOT_REQUIRED_TELEMETRY_KEYS,
    build_pilot_matrix,
    validate_pilot_plan,
    validate_pilot_record,
)
from .policy import (
    ADAMW_PROGRESSIVE_POLICY,
    MALLADI_2022_CAVEAT,
    OPTIMIZATION_POLICY_VERSION,
    RESNET_PROGRESSIVE_POLICY,
    OptimizationStepTracker,
    ProgressiveAdamWScheduler,
    accumulate_and_step,
    build_exposure_progressive_schedule,
    scale_batch_lr,
    validate_adamw_progressive_schedule,
    validate_policy_spec,
    warmup_cosine_lr,
    warmup_cosine_lr_multiplier,
)
from .recipes import (
    PILOT_OPTIMIZATION_RECIPES,
    build_pilot_lr_sweep,
    export_policy_table,
    get_policy_recipe,
    verify_shared_condition_parity,
)

__all__ = [
    "ADAMW_PROGRESSIVE_POLICY",
    "MALLADI_2022_CAVEAT",
    "OPTIMIZATION_POLICY_VERSION",
    "PILOT_OPTIMIZATION_RECIPES",
    "PILOT_REQUIRED_TELEMETRY_KEYS",
    "RESNET_PROGRESSIVE_POLICY",
    "OptimizationStepTracker",
    "ProgressiveAdamWScheduler",
    "accumulate_and_step",
    "build_exposure_progressive_schedule",
    "build_pilot_lr_sweep",
    "export_policy_table",
    "get_policy_recipe",
    "scale_batch_lr",
    "validate_adamw_progressive_schedule",
    "validate_pilot_plan",
    "validate_pilot_record",
    "validate_policy_spec",
    "verify_shared_condition_parity",
    "warmup_cosine_lr",
    "warmup_cosine_lr_multiplier",
]
