"""Five-condition preprocessing pipeline (E1-E5) with shared geometry and leakage safety.

Notes on pending methodological review (``PENDING_RESEARCH_REVIEW``):
- ``E5`` synthetic noise distribution, channel dependence, refresh schedule, and
  evaluation background policy are configurable and NOT frozen.
- Resampling mode (``mask_aware_foreground_resampling`` vs. ``shared_foreground_resampling``
  etc.) is configurable and NOT frozen.
- Interaction between photometric augmentations (ColorJitter, blur, solarization,
  normalization) and ``E4``/``E5`` compositing is documented and configurable via
  ``PhotometricPolicy`` (``PENDING_RESEARCH_REVIEW``):
  1. Geometric transforms (tight-rect crop, horizontal flip, aspect-preserving resize,
     centered placement) MUST run BEFORE ``E5`` noise compositing so ``N_c`` is never
     interpolated and ``E4``/``E5`` foreground pixels ``F[M]`` remain bit-identical.
  2. Photometric jitter, if enabled, can be applied either to foreground pixels ``F``
     before compositing (preserving ``N_c`` exactness and ``E4[M] == E5[M]``) or
     post-compositing (which alters ``N_c`` statistics); default is ``None`` (no
     photometric jitter) until researcher approval.
  3. Standard RGB normalization ``(x / 255.0 - mean) / std`` runs strictly AFTER
     ``uint8`` compositing; because normalization is strictly pixel-wise, ``E4`` and
     ``E5`` remain bit-identical over all foreground pixels ``M`` both before and after
     normalization.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .diagnostics import (
    LeakageViolationError,
    PreprocessMode,
    apply_diagnostic_mode,
    validate_mode_usage,
)
from .noise import ClassNoiseGenerator, seed_v1
from .resampling import (
    AspectGeometry,
    RESAMPLE_MODES,
    compute_aspect_preserving_geometry,
    recover_tight_rectangle,
    resample_foreground,
)

PENDING_REVIEW_STATUS = "PENDING_RESEARCH_REVIEW"
CONDITIONS = ("E1", "E2", "E3", "E4", "E5")
ALLOWED_E1_POLICIES = ("resize_short_center_crop", "direct_resize", "letterbox")


@dataclass(frozen=True)
class PhotometricPolicy:
    """Configurable photometric augmentation & normalization contract (PENDING_RESEARCH_REVIEW)."""

    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    jitter_scope: str = "none"  # "none" | "foreground_pre_composite" | "post_composite"
    review_status: str = PENDING_REVIEW_STATUS

    def validate(self) -> None:
        if len(self.mean) != 3 or len(self.std) != 3 or any(s <= 0 for s in self.std):
            raise ValueError("Invalid mean/std in PhotometricPolicy")
        if self.jitter_scope not in ("none", "foreground_pre_composite", "post_composite"):
            raise ValueError(f"Unsupported jitter_scope: {self.jitter_scope!r}")


@dataclass(frozen=True)
class ConditionConfig:
    """Configuration for E1-E5 preprocessing pipelines."""

    target_hw: tuple[int, int] = (224, 224)
    e1_policy: str = "resize_short_center_crop"
    e1_short_side: int = 256
    resample_mode: str = "mask_aware_foreground_resampling"
    interpolation: str = "auto"
    crop_basis: str = "tight_foreground"  # "tight_foreground" | "xml_bbox"
    photometric: PhotometricPolicy = field(default_factory=PhotometricPolicy)
    review_status: str = PENDING_REVIEW_STATUS

    def validate(self) -> None:
        h, w = self.target_hw
        if isinstance(h, bool) or isinstance(w, bool) or h < 1 or w < 1:
            raise ValueError(f"target_hw must be positive integers, got {self.target_hw!r}")
        if self.e1_policy not in ALLOWED_E1_POLICIES:
            raise ValueError(f"Unsupported e1_policy: {self.e1_policy!r}")
        if self.e1_short_side < min(h, w):
            raise ValueError("e1_short_side must be >= min(target_hw)")
        if self.resample_mode not in RESAMPLE_MODES:
            raise ValueError(f"Unsupported resample_mode: {self.resample_mode!r}")
        if self.crop_basis not in ("tight_foreground", "xml_bbox"):
            raise ValueError(f"Unsupported crop_basis: {self.crop_basis!r}")
        self.photometric.validate()


@dataclass
class ConditionSample:
    """Preprocessed image view plus aligned mask/geometry provenance."""

    condition: str
    rgb_uint8: np.ndarray
    mask: np.ndarray | None
    valid_content_mask: np.ndarray | None
    geometry: AspectGeometry | None
    mode: PreprocessMode | None
    metadata: dict[str, Any]


def normalize_uint8_to_chw_float32(
    rgb_uint8: np.ndarray,
    *,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Convert uint8 (H, W, 3) RGB to normalized float32 (3, H, W) tensor array."""
    arr = np.asarray(rgb_uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3), got {arr.shape} {arr.dtype}")
    f = arr.astype(np.float32) / np.float32(255.0)
    f -= np.asarray(mean, dtype=np.float32)[None, None, :]
    f /= np.asarray(std, dtype=np.float32)[None, None, :]
    return np.ascontiguousarray(f.transpose(2, 0, 1))


def deterministic_flip_flag(
    *,
    source_id: str,
    instance_id: str,
    run_id: str = "",
    epoch: int | None = None,
    flip_prob: float = 0.5,
) -> bool:
    """Deterministic SHA-256 horizontal flip shared identically across matched E1-E5 views."""
    if not (0.0 <= flip_prob <= 1.0):
        raise ValueError(f"flip_prob must be in [0, 1], got {flip_prob!r}")
    if flip_prob == 0.0:
        return False
    if flip_prob == 1.0:
        return True
    s = seed_v1("horizontal_flip", source=source_id, instance=instance_id, run=run_id, epoch=epoch, stream="geom")
    return (s / 4294967296.0) < flip_prob


def _apply_flip(arr: np.ndarray, flip: bool) -> np.ndarray:
    if not flip:
        return arr
    return np.ascontiguousarray(arr[:, ::-1])


def preprocess_e1(
    source_rgb: np.ndarray,
    *,
    config: ConditionConfig | None = None,
    target_hw: tuple[int, int] | None = None,
    flip: bool = False,
    force_rectangular_bucket: bool = False,
) -> ConditionSample:
    """E1: Conventional original photograph preprocessing (never forces rectangular bucketing)."""
    if force_rectangular_bucket:
        raise ValueError("E1 uses conventional original preprocessing and must not force rectangular bucketing")
    cfg = config or ConditionConfig()
    cfg.validate()
    H, W = target_hw or cfg.target_hw
    src = np.asarray(source_rgb)
    if src.ndim != 3 or src.shape[2] != 3 or src.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3) source_rgb, got {src.shape} {src.dtype}")
    src = _apply_flip(src, flip)
    sh, sw = src.shape[:2]

    if cfg.e1_policy == "direct_resize":
        flag = cv2.INTER_AREA if (H < sh and W < sw) else cv2.INTER_LINEAR
        out = cv2.resize(src, (W, H), interpolation=flag)
        geom = None
        valid = np.ones((H, W), dtype=bool)
    elif cfg.e1_policy == "resize_short_center_crop":
        short = int(cfg.e1_short_side)
        scale = short / min(sh, sw)
        rh = max(H, int(round(sh * scale)))
        rw = max(W, int(round(sw * scale)))
        flag = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(src, (rw, rh), interpolation=flag)
        top = (rh - H) // 2
        left = (rw - W) // 2
        out = resized[top : top + H, left : left + W].copy()
        geom = None
        valid = np.ones((H, W), dtype=bool)
    else:
        res = resample_foreground(
            src,
            np.ones((sh, sw), dtype=bool),
            (H, W),
            resample_mode="standard_rgb_interp",
            interpolation=cfg.interpolation,
        )
        out = res.rgb
        geom = res.geometry
        valid = res.valid_content_mask

    return ConditionSample(
        condition="E1",
        rgb_uint8=out,
        mask=None,
        valid_content_mask=valid,
        geometry=geom,
        mode=None,
        metadata={"e1_policy": cfg.e1_policy, "flip": bool(flip), "src_hw": [sh, sw], "target_hw": [H, W]},
    )


def preprocess_e2(
    source_rgb: np.ndarray,
    *,
    config: ConditionConfig | None = None,
    target_hw: tuple[int, int] | None = None,
    flip: bool = False,
) -> ConditionSample:
    """E2: Complete original photograph aspect-ratio-preserving scaled + centered-padded without cropping/stretching."""
    cfg = config or ConditionConfig()
    cfg.validate()
    H, W = target_hw or cfg.target_hw
    src = np.asarray(source_rgb)
    if src.ndim != 3 or src.shape[2] != 3 or src.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3) source_rgb, got {src.shape} {src.dtype}")
    src = _apply_flip(src, flip)
    sh, sw = src.shape[:2]
    res = resample_foreground(
        src,
        np.ones((sh, sw), dtype=bool),
        (H, W),
        resample_mode="standard_rgb_interp",
        interpolation=cfg.interpolation,
    )
    return ConditionSample(
        condition="E2",
        rgb_uint8=res.rgb,
        mask=None,
        valid_content_mask=res.valid_content_mask,
        geometry=res.geometry,
        mode=None,
        metadata={"flip": bool(flip), "src_hw": [sh, sw], "target_hw": [H, W]},
    )


def _extract_e3_natural_rectangle(
    source_rgb: np.ndarray,
    record: Mapping[str, Any],
    *,
    crop_basis: str = "tight_foreground",
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    src = np.asarray(source_rgb)
    if src.ndim != 3 or src.shape[2] != 3 or src.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3) source_rgb, got {src.shape} {src.dtype}")
    sh, sw = src.shape[:2]
    if crop_basis == "tight_foreground":
        if "crop_bbox_xyxy" in record and record["crop_bbox_xyxy"] is not None:
            x0, y0, x1, y1 = [int(v) for v in record["crop_bbox_xyxy"]]
        else:
            x0 = int(record["crop_x0"])
            y0 = int(record["crop_y0"])
            ch = int(record.get("crop_h", record.get("crop_height")))
            cw = int(record.get("crop_w", record.get("crop_width")))
            x1, y1 = x0 + cw, y0 + ch
    elif crop_basis == "xml_bbox":
        x0, y0, x1, y1 = [int(v) for v in record["corrected_bbox_xyxy"]]
    else:
        raise ValueError(f"Unsupported crop_basis: {crop_basis!r}")
    if x0 < 0 or y0 < 0 or x1 > sw or y1 > sh or x1 <= x0 or y1 <= y0:
        raise ValueError(f"Crop bounds {[x0, y0, x1, y1]} out of range for source shape {(sh, sw)}")
    return src[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


def preprocess_e3(
    source_rgb: np.ndarray,
    record: Mapping[str, Any],
    *,
    config: ConditionConfig | None = None,
    target_hw: tuple[int, int] | None = None,
    flip: bool = False,
    aligned_mask_rect: np.ndarray | None = None,
) -> ConditionSample:
    """E3: Geometry-matched natural-background crop scaled/padded identically to E4/E5."""
    cfg = config or ConditionConfig()
    cfg.validate()
    H, W = target_hw or cfg.target_hw
    nat_rect, bounds_xyxy = _extract_e3_natural_rectangle(source_rgb, record, crop_basis=cfg.crop_basis)
    nat_rect = _apply_flip(nat_rect, flip)
    nh, nw = nat_rect.shape[:2]

    if aligned_mask_rect is not None:
        m_rect = _apply_flip(np.asarray(aligned_mask_rect, dtype=bool), flip)
        if m_rect.shape != (nh, nw):
            raise ValueError(f"aligned_mask_rect shape {m_rect.shape} != {(nh, nw)}")
        # Apply identical mask/foreground resampling mode on natural crop so foreground geometry matches E4/E5.
        res_fg = resample_foreground(
            nat_rect,
            m_rect,
            (H, W),
            resample_mode=cfg.resample_mode,
            interpolation=cfg.interpolation,
        )
        res_nat = resample_foreground(
            nat_rect,
            np.ones((nh, nw), dtype=bool),
            (H, W),
            resample_mode="standard_rgb_interp",
            interpolation=cfg.interpolation,
        )
        # Preserve matched foreground pixels identically while retaining natural background elsewhere.
        out = np.where(res_fg.mask[..., None], res_fg.rgb, res_nat.rgb)
        out_mask = res_fg.mask
        geom = res_fg.geometry
        valid = res_fg.valid_content_mask
    else:
        res_nat = resample_foreground(
            nat_rect,
            np.ones((nh, nw), dtype=bool),
            (H, W),
            resample_mode="standard_rgb_interp",
            interpolation=cfg.interpolation,
        )
        out = res_nat.rgb
        out_mask = None
        geom = res_nat.geometry
        valid = res_nat.valid_content_mask

    return ConditionSample(
        condition="E3",
        rgb_uint8=out,
        mask=out_mask,
        valid_content_mask=valid,
        geometry=geom,
        mode=None,
        metadata={
            "crop_basis": cfg.crop_basis,
            "crop_bbox_xyxy": list(bounds_xyxy),
            "flip": bool(flip),
            "target_hw": [H, W],
        },
    )


def preprocess_e4(
    canvas_rgb: np.ndarray,
    canvas_mask: np.ndarray,
    record: Mapping[str, Any],
    *,
    config: ConditionConfig | None = None,
    target_hw: tuple[int, int] | None = None,
    flip: bool = False,
    fg_photometric_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> ConditionSample:
    """E4: Black-background foreground using explicit Boolean mask (preserving genuine [0,0,0] fg)."""
    cfg = config or ConditionConfig()
    cfg.validate()
    H, W = target_hw or cfg.target_hw
    rect_rgb, rect_mask = recover_tight_rectangle(canvas_rgb, canvas_mask, record)
    rect_rgb = _apply_flip(rect_rgb, flip)
    rect_mask = _apply_flip(rect_mask, flip)

    res = resample_foreground(
        rect_rgb,
        rect_mask,
        (H, W),
        resample_mode=cfg.resample_mode,
        interpolation=cfg.interpolation,
    )
    fg_rgb = res.rgb
    if fg_photometric_fn is not None:
        if cfg.photometric.jitter_scope == "none":
            raise ValueError("fg_photometric_fn supplied while PhotometricPolicy.jitter_scope == 'none'")
        fg_rgb = np.asarray(fg_photometric_fn(fg_rgb, res.mask), dtype=np.uint8)
    out = np.where(res.mask[..., None], fg_rgb, np.uint8(0))

    return ConditionSample(
        condition="E4",
        rgb_uint8=out,
        mask=res.mask,
        valid_content_mask=res.valid_content_mask,
        geometry=res.geometry,
        mode=PreprocessMode.EVAL_BLACK_BG,
        metadata={
            "resample_mode": cfg.resample_mode,
            "flip": bool(flip),
            "foreground_pixel_count": int(res.mask.sum()),
            "target_hw": [H, W],
            "review_status": PENDING_REVIEW_STATUS,
        },
    )


_E5_COMPOSITE_MODES = frozenset(
    {
        PreprocessMode.TRAIN_CLASS_CONDITIONED,
        PreprocessMode.EVAL_BLACK_BG,
        PreprocessMode.EVAL_INDEPENDENT_NOISE,
        PreprocessMode.EVAL_UNSEEN_NOISE,
        PreprocessMode.EVAL_SWAPPED_NOISE,
        PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE,
    }
)


def preprocess_e5(
    canvas_rgb: np.ndarray,
    canvas_mask: np.ndarray,
    record: Mapping[str, Any],
    *,
    mode: PreprocessMode | str = PreprocessMode.TRAIN_CLASS_CONDITIONED,
    split_role: str = "train",
    noise_generator: ClassNoiseGenerator | None = None,
    wnid: str | None = None,
    config: ConditionConfig | None = None,
    target_hw: tuple[int, int] | None = None,
    flip: bool = False,
    allow_oracle: bool = False,
    primary_metric: bool = False,
    use_true_wnid_for_bg: bool = False,
    use_known_status_for_bg: bool = False,
    eval_seed_tag: str = "eval_v1",
    unseen_seed_tag: str = "unseen_eval_v1",
    fg_photometric_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> ConditionSample:
    """E5: Synthetic noise background composited strictly AFTER shared geometric transforms.

    Preserves foreground pixels ``E5[M]`` bit-identical to ``E4[M]`` before normalization.
    Foreground-altering or natural-RGB diagnostic probes (``EVAL_ORIGINAL``,
    ``EVAL_BACKGROUND_ONLY``, ``EVAL_OCCLUDED``, ``EVAL_PADDING_SILHOUETTE``) must be
    invoked directly via ``diagnostics.apply_diagnostic_mode()``.
    """
    cfg = config or ConditionConfig()
    cfg.validate()
    resolved_mode = PreprocessMode(mode)
    if resolved_mode not in _E5_COMPOSITE_MODES:
        raise ValueError(
            f"preprocess_e5 handles foreground-preserving compositing modes only; "
            f"invoke diagnostics.apply_diagnostic_mode() directly for {resolved_mode.value}"
        )
    validate_mode_usage(
        resolved_mode,
        split_role=split_role,
        use_true_wnid_for_bg=use_true_wnid_for_bg,
        use_known_status_for_bg=use_known_status_for_bg,
        allow_oracle=allow_oracle,
        primary_metric=primary_metric,
    )
    if resolved_mode == PreprocessMode.TRAIN_CLASS_CONDITIONED and wnid is None:
        wnid = record.get("wnid")

    e4 = preprocess_e4(
        canvas_rgb,
        canvas_mask,
        record,
        config=cfg,
        target_hw=target_hw,
        flip=flip,
        fg_photometric_fn=fg_photometric_fn,
    )
    assert e4.mask is not None

    if resolved_mode == PreprocessMode.TRAIN_CLASS_CONDITIONED:
        if noise_generator is None or wnid is None:
            raise ValueError("TRAIN_CLASS_CONDITIONED E5 requires noise_generator and wnid")
        bg = noise_generator.sample(
            wnid,
            e4.rgb_uint8.shape[0],
            e4.rgb_uint8.shape[1],
            require_active=True,
        )
        out = np.where(e4.mask[..., None], e4.rgb_uint8, bg)
        diag_meta = {
            "mode": resolved_mode.value,
            "noise_wnid": wnid,
            "primary_metric_allowed": False,
            "is_oracle": False,
            "review_status": PENDING_REVIEW_STATUS,
        }
    else:
        diag = apply_diagnostic_mode(
            resolved_mode,
            e4.rgb_uint8,
            e4.mask,
            valid_content_mask=e4.valid_content_mask,
            split_role=split_role,
            instance_id=str(record.get("instance_id", "")),
            true_wnid=wnid,
            noise_generator=noise_generator,
            eval_seed_tag=eval_seed_tag,
            unseen_seed_tag=unseen_seed_tag,
            allow_oracle=allow_oracle,
            primary_metric=primary_metric,
            use_true_wnid_for_bg=use_true_wnid_for_bg,
            use_known_status_for_bg=use_known_status_for_bg,
        )
        out = diag.image
        diag_meta = diag.metadata

    if not np.array_equal(out[e4.mask], e4.rgb_uint8[e4.mask]):
        raise RuntimeError("E5 foreground pixels diverged from E4 foreground pixels")

    return ConditionSample(
        condition="E5",
        rgb_uint8=out,
        mask=e4.mask,
        valid_content_mask=e4.valid_content_mask,
        geometry=e4.geometry,
        mode=resolved_mode,
        metadata={**e4.metadata, **diag_meta},
    )


def build_matched_e1_to_e5(
    source_rgb: np.ndarray,
    canvas_rgb: np.ndarray,
    canvas_mask: np.ndarray,
    record: Mapping[str, Any],
    *,
    noise_generator: ClassNoiseGenerator | None = None,
    e5_mode: PreprocessMode | str = PreprocessMode.TRAIN_CLASS_CONDITIONED,
    split_role: str = "train",
    config: ConditionConfig | None = None,
    target_hw: tuple[int, int] | None = None,
    flip: bool = False,
    allow_oracle: bool = False,
    primary_metric: bool = False,
) -> dict[str, ConditionSample]:
    """Produce geometry-matched E1-E5 views for a single instance and assert E4/E5 foreground parity."""
    cfg = config or ConditionConfig()
    cfg.validate()
    _, rect_mask = recover_tight_rectangle(canvas_rgb, canvas_mask, record)
    e1 = preprocess_e1(source_rgb, config=cfg, target_hw=target_hw, flip=flip)
    e2 = preprocess_e2(source_rgb, config=cfg, target_hw=target_hw, flip=flip)
    e3 = preprocess_e3(
        source_rgb,
        record,
        config=cfg,
        target_hw=target_hw,
        flip=flip,
        aligned_mask_rect=rect_mask if cfg.crop_basis == "tight_foreground" else None,
    )
    e4 = preprocess_e4(canvas_rgb, canvas_mask, record, config=cfg, target_hw=target_hw, flip=flip)
    e5 = preprocess_e5(
        canvas_rgb,
        canvas_mask,
        record,
        mode=e5_mode,
        split_role=split_role,
        noise_generator=noise_generator,
        wnid=record.get("wnid"),
        config=cfg,
        target_hw=target_hw,
        flip=flip,
        allow_oracle=allow_oracle,
        primary_metric=primary_metric,
    )
    assert e4.mask is not None and e5.mask is not None
    if not np.array_equal(e4.mask, e5.mask):
        raise RuntimeError("E4 and E5 masks differ")
    if not np.array_equal(e4.rgb_uint8[e4.mask], e5.rgb_uint8[e5.mask]):
        raise RuntimeError("E4 and E5 foreground pixels are not bit-identical")
    if e3.mask is not None:
        if not np.array_equal(e3.mask, e4.mask):
            raise RuntimeError("E3 and E4 masks differ")
        if cfg.resample_mode in ("shared_foreground_resampling", "mask_aware_foreground_resampling") or cfg.interpolation == "nearest":
            if not np.array_equal(e3.rgb_uint8[e3.mask], e4.rgb_uint8[e4.mask]):
                raise RuntimeError("E3 and E4 foreground pixels are not bit-identical")
    return {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5}
