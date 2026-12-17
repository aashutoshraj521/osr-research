"""Strict train/eval leakage separation, 8 inference diagnostics, and gated oracle probe."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from .noise import (
    DEFAULT_CHANNEL_POLICY,
    DEFAULT_CROP_RULE,
    DEFAULT_DISTRIBUTION,
    DEFAULT_MASTER_SEED,
    DEFAULT_NOISE_VERSION,
    ClassNoiseGenerator,
    sample_independent_noise,
    seed_v1,
)

TRAIN_SPLIT_ROLES = frozenset({"train", "known_train"})
EVAL_SPLIT_ROLES = frozenset(
    {
        "validation",
        "known_validation",
        "unknown_validation",
        "test",
        "known_test",
        "unknown_test",
        "eval",
    }
)


class LeakageViolationError(ValueError):
    """Raised when evaluation or primary metrics attempt label/status/split leakage."""


class PreprocessMode(str, Enum):
    TRAIN_CLASS_CONDITIONED = "TRAIN_CLASS_CONDITIONED"
    EVAL_ORIGINAL = "EVAL_ORIGINAL"
    EVAL_BLACK_BG = "EVAL_BLACK_BG"
    EVAL_INDEPENDENT_NOISE = "EVAL_INDEPENDENT_NOISE"
    EVAL_UNSEEN_NOISE = "EVAL_UNSEEN_NOISE"
    EVAL_BACKGROUND_ONLY = "EVAL_BACKGROUND_ONLY"
    EVAL_SWAPPED_NOISE = "EVAL_SWAPPED_NOISE"
    EVAL_OCCLUDED = "EVAL_OCCLUDED"
    EVAL_PADDING_SILHOUETTE = "EVAL_PADDING_SILHOUETTE"
    DIAGNOSTIC_ORACLE_KNOWN_NOISE = "DIAGNOSTIC_ORACLE_KNOWN_NOISE"


@dataclass(frozen=True)
class ModePolicy:
    mode: PreprocessMode
    training_only: bool
    primary_metric_allowed: bool
    is_diagnostic: bool
    is_oracle: bool
    uses_class_label: bool
    description: str


MODE_POLICIES: dict[PreprocessMode, ModePolicy] = {
    PreprocessMode.TRAIN_CLASS_CONDITIONED: ModePolicy(
        mode=PreprocessMode.TRAIN_CLASS_CONDITIONED,
        training_only=True,
        primary_metric_allowed=False,
        is_diagnostic=False,
        is_oracle=False,
        uses_class_label=True,
        description="Training-only class-conditioned E5 compositing using known training WNID.",
    ),
    PreprocessMode.EVAL_ORIGINAL: ModePolicy(
        mode=PreprocessMode.EVAL_ORIGINAL,
        training_only=False,
        primary_metric_allowed=True,
        is_diagnostic=False,
        is_oracle=False,
        uses_class_label=False,
        description="Primary evaluation on natural/original image view without class-conditioned background.",
    ),
    PreprocessMode.EVAL_BLACK_BG: ModePolicy(
        mode=PreprocessMode.EVAL_BLACK_BG,
        training_only=False,
        primary_metric_allowed=True,
        is_diagnostic=False,
        is_oracle=False,
        uses_class_label=False,
        description="Primary evaluation on E4 black-background foreground.",
    ),
    PreprocessMode.EVAL_INDEPENDENT_NOISE: ModePolicy(
        mode=PreprocessMode.EVAL_INDEPENDENT_NOISE,
        training_only=False,
        primary_metric_allowed=True,
        is_diagnostic=False,
        is_oracle=False,
        uses_class_label=False,
        description="Primary evaluation with class-independent synthetic noise background.",
    ),
    PreprocessMode.EVAL_UNSEEN_NOISE: ModePolicy(
        mode=PreprocessMode.EVAL_UNSEEN_NOISE,
        training_only=False,
        primary_metric_allowed=True,
        is_diagnostic=False,
        is_oracle=False,
        uses_class_label=False,
        description="Evaluation with unseen held-out synthetic noise domain disjoint from training WNIDs.",
    ),
    PreprocessMode.EVAL_BACKGROUND_ONLY: ModePolicy(
        mode=PreprocessMode.EVAL_BACKGROUND_ONLY,
        training_only=False,
        primary_metric_allowed=False,
        is_diagnostic=True,
        is_oracle=False,
        uses_class_label=False,
        description="Diagnostic background-only probe with foreground pixels masked out.",
    ),
    PreprocessMode.EVAL_SWAPPED_NOISE: ModePolicy(
        mode=PreprocessMode.EVAL_SWAPPED_NOISE,
        training_only=False,
        primary_metric_allowed=False,
        is_diagnostic=True,
        is_oracle=False,
        uses_class_label=False,
        description="Diagnostic probe pairing foreground with another known class noise background.",
    ),
    PreprocessMode.EVAL_OCCLUDED: ModePolicy(
        mode=PreprocessMode.EVAL_OCCLUDED,
        training_only=False,
        primary_metric_allowed=False,
        is_diagnostic=True,
        is_oracle=False,
        uses_class_label=False,
        description="Diagnostic deterministic occlusion probe over foreground, background, or both.",
    ),
    PreprocessMode.EVAL_PADDING_SILHOUETTE: ModePolicy(
        mode=PreprocessMode.EVAL_PADDING_SILHOUETTE,
        training_only=False,
        primary_metric_allowed=False,
        is_diagnostic=True,
        is_oracle=False,
        uses_class_label=False,
        description="Diagnostic texture-stripped silhouette and/or letterbox padding cue probe.",
    ),
    PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE: ModePolicy(
        mode=PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE,
        training_only=False,
        primary_metric_allowed=False,
        is_diagnostic=True,
        is_oracle=True,
        uses_class_label=True,
        description="Oracle-only known-class noise probe; strictly prohibited for primary OSR/closed-set metrics.",
    ),
}

EVAL_DIAGNOSTIC_MODES = (
    PreprocessMode.EVAL_ORIGINAL,
    PreprocessMode.EVAL_BLACK_BG,
    PreprocessMode.EVAL_INDEPENDENT_NOISE,
    PreprocessMode.EVAL_UNSEEN_NOISE,
    PreprocessMode.EVAL_BACKGROUND_ONLY,
    PreprocessMode.EVAL_SWAPPED_NOISE,
    PreprocessMode.EVAL_OCCLUDED,
    PreprocessMode.EVAL_PADDING_SILHOUETTE,
)


@dataclass
class DiagnosticResult:
    image: np.ndarray
    mask: np.ndarray
    mode: PreprocessMode
    policy: ModePolicy
    primary_metric_allowed: bool
    is_oracle: bool
    metadata: dict[str, Any]


def get_mode_policy(mode: PreprocessMode | str) -> ModePolicy:
    resolved = PreprocessMode(mode)
    return MODE_POLICIES[resolved]


def validate_mode_usage(
    mode: PreprocessMode | str,
    *,
    split_role: str,
    use_true_wnid_for_bg: bool = False,
    use_known_status_for_bg: bool = False,
    allow_oracle: bool = False,
    primary_metric: bool = False,
) -> ModePolicy:
    """Enforce strict train/eval leakage separation and oracle gating."""
    resolved = PreprocessMode(mode)
    policy = MODE_POLICIES[resolved]

    if split_role not in TRAIN_SPLIT_ROLES and split_role not in EVAL_SPLIT_ROLES:
        raise ValueError(f"Unsupported split_role: {split_role!r}")
    is_train = split_role in TRAIN_SPLIT_ROLES

    if policy.training_only and not is_train:
        raise LeakageViolationError(
            f"{resolved.value} is forbidden during evaluation (split_role={split_role!r}). "
            "Use an EVAL_* mode or explicit oracle-gated DIAGNOSTIC_ORACLE_KNOWN_NOISE."
        )

    if not policy.training_only and not policy.is_oracle:
        if use_true_wnid_for_bg or use_known_status_for_bg:
            raise LeakageViolationError(
                f"Leakage violation in {resolved.value}: evaluation modes must never use true test WNID "
                "or known/unknown status to choose backgrounds."
            )

    if policy.is_oracle:
        if primary_metric:
            raise LeakageViolationError(
                "DIAGNOSTIC_ORACLE_KNOWN_NOISE has primary_metric_allowed=False and cannot be used "
                "for primary closed-set or open-set evaluation metrics."
            )
        if not allow_oracle:
            raise LeakageViolationError(
                "DIAGNOSTIC_ORACLE_KNOWN_NOISE requires explicit allow_oracle=True."
            )
        if use_known_status_for_bg:
            raise LeakageViolationError(
                "Even oracle probe must explicitly validate known WNID without conditional unknown-status switching."
            )

    if primary_metric and not policy.primary_metric_allowed:
        raise LeakageViolationError(
            f"Mode {resolved.value} is not eligible for primary evaluation metrics "
            f"(primary_metric_allowed={policy.primary_metric_allowed})."
        )

    return policy


def _validate_aligned_inputs(
    foreground_rgb: np.ndarray,
    mask: np.ndarray,
    natural_rgb: np.ndarray | None = None,
    valid_content_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    fg = np.asarray(foreground_rgb)
    m = np.asarray(mask)
    if fg.ndim != 3 or fg.shape[2] != 3 or fg.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3) foreground_rgb, got {fg.shape} {fg.dtype}")
    if m.ndim != 2 or m.shape != fg.shape[:2] or m.dtype != np.bool_:
        raise ValueError(f"Expected bool ({fg.shape[0]}, {fg.shape[1]}) mask, got {m.shape} {m.dtype}")
    nat = None
    if natural_rgb is not None:
        nat = np.asarray(natural_rgb)
        if nat.shape != fg.shape or nat.dtype != np.uint8:
            raise ValueError(f"natural_rgb must match {fg.shape} uint8, got {nat.shape} {nat.dtype}")
    valid = None
    if valid_content_mask is not None:
        valid = np.asarray(valid_content_mask)
        if valid.shape != m.shape or valid.dtype != np.bool_:
            raise ValueError(f"valid_content_mask must match {m.shape} bool, got {valid.shape} {valid.dtype}")
    return fg, m, nat, valid


def _fill_rgb(shape: tuple[int, int, int], fill: int | tuple[int, int, int]) -> np.ndarray:
    if isinstance(fill, int):
        return np.full(shape, np.uint8(fill), dtype=np.uint8)
    arr = np.empty(shape, dtype=np.uint8)
    arr[:, :] = np.asarray(fill, dtype=np.uint8)
    return arr


def _deterministic_occlusion_rect(
    region_mask: np.ndarray,
    *,
    instance_id: str,
    seed_tag: str,
    fraction: float,
) -> np.ndarray:
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"occlusion_fraction must be in (0, 1], got {fraction!r}")
    ys, xs = np.where(region_mask)
    if len(ys) == 0:
        return np.zeros_like(region_mask, dtype=bool)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    side_scale = float(np.sqrt(fraction))
    occ_h = max(1, min(bh, int(round(bh * side_scale))))
    occ_w = max(1, min(bw, int(round(bw * side_scale))))
    draw = seed_v1("eval_occluded", instance=instance_id, run=seed_tag, stream="rect")
    rng = np.random.Generator(np.random.PCG64(draw))
    top = y0 + (int(rng.integers(0, bh - occ_h + 1)) if bh > occ_h else 0)
    left = x0 + (int(rng.integers(0, bw - occ_w + 1)) if bw > occ_w else 0)
    occ = np.zeros_like(region_mask, dtype=bool)
    occ[top : top + occ_h, left : left + occ_w] = True
    return occ & region_mask


def apply_diagnostic_mode(
    mode: PreprocessMode | str,
    foreground_rgb: np.ndarray,
    mask: np.ndarray,
    *,
    natural_rgb: np.ndarray | None = None,
    valid_content_mask: np.ndarray | None = None,
    split_role: str = "test",
    instance_id: str = "",
    true_wnid: str | None = None,
    donor_wnid: str | None = None,
    noise_generator: ClassNoiseGenerator | None = None,
    eval_seed_tag: str = "eval_v1",
    unseen_seed_tag: str = "unseen_eval_v1",
    master_seed: int = DEFAULT_MASTER_SEED,
    noise_version: str = DEFAULT_NOISE_VERSION,
    distribution: str = DEFAULT_DISTRIBUTION,
    channel_policy: str = DEFAULT_CHANNEL_POLICY,
    crop_rule: str = DEFAULT_CROP_RULE,
    allow_oracle: bool = False,
    primary_metric: bool = False,
    use_true_wnid_for_bg: bool = False,
    use_known_status_for_bg: bool = False,
    occlusion_target: str = "foreground",
    occlusion_fraction: float = 0.25,
    occlusion_fill: int | tuple[int, int, int] = 0,
    silhouette_variant: str = "binary_mask_white",
    bg_only_fill: int | tuple[int, int, int] = 0,
) -> DiagnosticResult:
    """Render any of the train, 8 eval/diagnostic, or oracle modes with strict leakage enforcement."""
    resolved = PreprocessMode(mode)
    policy = validate_mode_usage(
        resolved,
        split_role=split_role,
        use_true_wnid_for_bg=use_true_wnid_for_bg,
        use_known_status_for_bg=use_known_status_for_bg,
        allow_oracle=allow_oracle,
        primary_metric=primary_metric,
    )
    fg, m, nat, valid = _validate_aligned_inputs(foreground_rgb, mask, natural_rgb, valid_content_mask)
    h, w = m.shape
    meta: dict[str, Any] = {
        "mode": resolved.value,
        "split_role": split_role,
        "primary_metric_allowed": policy.primary_metric_allowed,
        "is_oracle": policy.is_oracle,
        "is_diagnostic": policy.is_diagnostic,
        "uses_class_label": policy.uses_class_label,
    }

    if resolved == PreprocessMode.TRAIN_CLASS_CONDITIONED:
        if noise_generator is None or true_wnid is None:
            raise ValueError("TRAIN_CLASS_CONDITIONED requires noise_generator and true_wnid")
        bg = noise_generator.sample(true_wnid, h, w, require_active=True)
        out = np.where(m[..., None], fg, bg)
        out_mask = m.copy()
        meta["noise_wnid"] = true_wnid
    elif resolved == PreprocessMode.EVAL_ORIGINAL:
        if nat is None:
            raise ValueError("EVAL_ORIGINAL requires natural_rgb")
        out = nat.copy()
        out_mask = m.copy()
    elif resolved == PreprocessMode.EVAL_BLACK_BG:
        out = np.where(m[..., None], fg, np.uint8(0))
        out_mask = m.copy()
    elif resolved == PreprocessMode.EVAL_INDEPENDENT_NOISE:
        noise_key = f"{eval_seed_tag}:{instance_id or '__global__'}"
        bg = sample_independent_noise(
            noise_key,
            h,
            w,
            domain="e5_eval_independent_noise_tile",
            noise_version=noise_version,
            master_seed=master_seed,
            distribution=distribution,
            channel_policy=channel_policy,
            crop_rule=crop_rule,
        )
        out = np.where(m[..., None], fg, bg)
        out_mask = m.copy()
        meta["noise_domain"] = "e5_eval_independent_noise_tile"
        meta["noise_key"] = noise_key
    elif resolved == PreprocessMode.EVAL_UNSEEN_NOISE:
        noise_key = f"{unseen_seed_tag}:{instance_id or '__global__'}"
        bg = sample_independent_noise(
            noise_key,
            h,
            w,
            domain="e5_eval_unseen_noise_tile",
            noise_version=noise_version,
            master_seed=master_seed,
            distribution=distribution,
            channel_policy=channel_policy,
            crop_rule=crop_rule,
        )
        out = np.where(m[..., None], fg, bg)
        out_mask = m.copy()
        meta["noise_domain"] = "e5_eval_unseen_noise_tile"
        meta["noise_key"] = noise_key
    elif resolved == PreprocessMode.EVAL_BACKGROUND_ONLY:
        if nat is None:
            raise ValueError("EVAL_BACKGROUND_ONLY requires natural_rgb")
        fill_arr = _fill_rgb(fg.shape, bg_only_fill)
        out = np.where(m[..., None], fill_arr, nat)
        out_mask = m.copy()
        meta["foreground_zeroed_pixels"] = int(m.sum())
    elif resolved == PreprocessMode.EVAL_SWAPPED_NOISE:
        if noise_generator is None:
            raise ValueError("EVAL_SWAPPED_NOISE requires noise_generator")
        if donor_wnid is not None:
            if true_wnid is not None and donor_wnid == true_wnid:
                raise ValueError("EVAL_SWAPPED_NOISE donor_wnid must differ from true_wnid")
            chosen = donor_wnid
            bg = noise_generator.sample(chosen, h, w, require_active=True)
        else:
            candidates = [
                cand for cand in noise_generator.active_known_wnids
                if true_wnid is None or cand != true_wnid
            ]
            if not candidates:
                raise ValueError("No distinct active_known_wnids candidate available for EVAL_SWAPPED_NOISE")
            idx = seed_v1("eval_swapped_noise", instance=instance_id, run=eval_seed_tag, master_seed=master_seed) % len(candidates)
            chosen = candidates[idx]
            bg = noise_generator.sample(chosen, h, w, require_active=True)
        out = np.where(m[..., None], fg, bg)
        out_mask = m.copy()
        meta["donor_wnid"] = chosen
    elif resolved == PreprocessMode.EVAL_OCCLUDED:
        base = nat.copy() if nat is not None else np.where(m[..., None], fg, np.uint8(0))
        if occlusion_target == "foreground":
            region = m
        elif occlusion_target == "background":
            region = ~m if valid is None else (valid & ~m)
        elif occlusion_target == "both":
            region = np.ones_like(m, dtype=bool) if valid is None else valid
        else:
            raise ValueError(f"Invalid occlusion_target: {occlusion_target!r}")
        occ_mask = _deterministic_occlusion_rect(
            region,
            instance_id=instance_id,
            seed_tag=eval_seed_tag,
            fraction=occlusion_fraction,
        )
        fill_arr = _fill_rgb(fg.shape, occlusion_fill)
        out = np.where(occ_mask[..., None], fill_arr, base)
        out_mask = m & ~occ_mask
        meta["occlusion_target"] = occlusion_target
        meta["occluded_pixels"] = int(occ_mask.sum())
        meta["occluded_foreground_pixels"] = int((occ_mask & m).sum())
    elif resolved == PreprocessMode.EVAL_PADDING_SILHOUETTE:
        if silhouette_variant == "binary_mask_white":
            out = np.where(m[..., None], np.full(fg.shape, 255, dtype=np.uint8), np.zeros_like(fg))
        elif silhouette_variant == "canvas_padding_only":
            if valid is None:
                raise ValueError("silhouette_variant='canvas_padding_only' requires valid_content_mask")
            out = np.where(valid[..., None], np.full(fg.shape, 255, dtype=np.uint8), np.zeros_like(fg))
        elif silhouette_variant == "three_level":
            if valid is None:
                raise ValueError("silhouette_variant='three_level' requires valid_content_mask")
            out = np.zeros_like(fg)
            out[valid & ~m] = 128
            out[m] = 255
        else:
            raise ValueError(f"Unsupported silhouette_variant: {silhouette_variant!r}")
        out_mask = m.copy()
        meta["silhouette_variant"] = silhouette_variant
    elif resolved == PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE:
        if noise_generator is None or true_wnid is None:
            raise ValueError("DIAGNOSTIC_ORACLE_KNOWN_NOISE requires noise_generator and true_wnid")
        if not noise_generator.is_active_known(true_wnid):
            raise LeakageViolationError(
                f"DIAGNOSTIC_ORACLE_KNOWN_NOISE only applies to active known WNIDs; got {true_wnid!r}"
            )
        bg = noise_generator.sample(true_wnid, h, w, require_active=True)
        out = np.where(m[..., None], fg, bg)
        out_mask = m.copy()
        meta["oracle_wnid"] = true_wnid
        meta["oracle_warning"] = "ORACLE_DIAGNOSTIC_ONLY_NOT_FOR_PRIMARY_EVALUATION"
    else:
        raise ValueError(f"Unhandled mode: {resolved!r}")

    return DiagnosticResult(
        image=out,
        mask=out_mask,
        mode=resolved,
        policy=policy,
        primary_metric_allowed=policy.primary_metric_allowed,
        is_oracle=policy.is_oracle,
        metadata=meta,
    )
