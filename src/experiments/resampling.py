"""Tight-rectangle recovery and mask-aware vs. standard resampling audit.

NOTE: Final resampling/interpolation choice (``resample_mode``) remains
configurable and explicitly marked ``PENDING_RESEARCH_REVIEW`` per
``docs/EXPERIMENT_PLAN.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

PENDING_REVIEW_STATUS = "PENDING_RESEARCH_REVIEW"

RESAMPLE_MODES = (
    "standard_rgb_interp",
    "mask_interp",
    "shared_foreground_resampling",
    "mask_aware_foreground_resampling",
)

ALLOWED_INTERPOLATIONS = ("auto", "nearest", "bilinear", "bicubic", "area")


@dataclass(frozen=True)
class AspectGeometry:
    """Uniform aspect-ratio-preserving scaling and centered canvas padding."""

    src_h: int
    src_w: int
    target_h: int
    target_w: int
    scale: float
    new_h: int
    new_w: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int


@dataclass
class ResampleResult:
    """Result of resampling an RGB + Boolean mask pair onto a target `(H, W)` canvas."""

    rgb: np.ndarray
    mask: np.ndarray
    valid_content_mask: np.ndarray
    geometry: AspectGeometry
    resample_mode: str
    interpolation: str
    soft_weight: np.ndarray | None = None
    review_status: str = PENDING_REVIEW_STATUS


def _validate_rgb_and_mask(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rgb_arr = np.asarray(rgb)
    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3 or rgb_arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3) RGB array, got shape={rgb_arr.shape}, dtype={rgb_arr.dtype}")
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2 or mask_arr.shape != rgb_arr.shape[:2]:
        raise ValueError(f"Mask shape {mask_arr.shape} must match RGB spatial shape {rgb_arr.shape[:2]}")
    if mask_arr.dtype != np.bool_:
        if not np.issubdtype(mask_arr.dtype, np.number) or not bool(np.isin(mask_arr, (0, 1)).all()):
            raise ValueError(f"Mask must be bool or binary {{0, 1}}, got dtype={mask_arr.dtype}")
        mask_arr = mask_arr.astype(bool)
    return rgb_arr, mask_arr


def _record_crop_hw_and_pads(record: Mapping[str, Any]) -> tuple[int, int, int, int]:
    if "crop_h" in record and record["crop_h"] is not None:
        crop_h = int(record["crop_h"])
        if "crop_height" in record and record["crop_height"] is not None and int(record["crop_height"]) != crop_h:
            raise ValueError(f"Conflicting crop_h ({crop_h}) and crop_height ({record['crop_height']})")
    elif "crop_height" in record and record["crop_height"] is not None:
        crop_h = int(record["crop_height"])
    else:
        raise KeyError("record missing 'crop_h' / 'crop_height'")

    if "crop_w" in record and record["crop_w"] is not None:
        crop_w = int(record["crop_w"])
        if "crop_width" in record and record["crop_width"] is not None and int(record["crop_width"]) != crop_w:
            raise ValueError(f"Conflicting crop_w ({crop_w}) and crop_width ({record['crop_width']})")
    elif "crop_width" in record and record["crop_width"] is not None:
        crop_w = int(record["crop_width"])
    else:
        raise KeyError("record missing 'crop_w' / 'crop_width'")

    pad_top = int(record.get("pad_top") or 0)
    pad_left = int(record.get("pad_left") or 0)
    return crop_h, crop_w, pad_top, pad_left


def recover_tight_rectangle(
    canvas_rgb: np.ndarray,
    native_mask: np.ndarray,
    record: Mapping[str, Any],
    *,
    require_black_outside: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a native tight rectangle or recover it from a schema 1.2.0 square.

    Strips square border padding so rectangular buckets never carry unnecessary square padding.
    Accepts either `crop_h`/`crop_w` or `crop_height`/`crop_width` in `record`.
    """
    rgb_arr, mask_bool = _validate_rgb_and_mask(canvas_rgb, native_mask)
    crop_h, crop_w, pad_top, pad_left = _record_crop_hw_and_pads(record)
    if crop_h < 1 or crop_w < 1:
        raise ValueError(f"crop_h and crop_w must be >= 1, got ({crop_h}, {crop_w})")

    layout = record.get("storage_layout")
    if layout == "native_tight_rect_v1":
        if any(
            record.get(key) is not None
            for key in ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right", "dx", "dy")
        ):
            raise ValueError("native_tight_rect_v1 record must have null square padding fields")
        if "stored_height" in record and record["stored_height"] != crop_h:
            raise ValueError(f"stored_height {record['stored_height']} != crop_h {crop_h}")
        if "stored_width" in record and record["stored_width"] != crop_w:
            raise ValueError(f"stored_width {record['stored_width']} != crop_w {crop_w}")
        if rgb_arr.shape[:2] != (crop_h, crop_w):
            raise ValueError(f"Expected tight rectangle ({crop_h}, {crop_w}), got {rgb_arr.shape[:2]}")
        if require_black_outside and bool(rgb_arr[~mask_bool].any()):
            raise ValueError("Non-zero RGB pixel detected outside foreground mask")
        return rgb_arr, mask_bool
    if layout is not None:
        raise ValueError(f"Unsupported storage_layout: {layout!r}")

    if (rgb_arr.shape[:2] == (crop_h, crop_w)
            and all(record.get(key) is None
                    for key in ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right"))):
        if require_black_outside and bool(rgb_arr[~mask_bool].any()):
            raise ValueError("Non-zero RGB pixel detected outside foreground mask")
        return rgb_arr, mask_bool

    s = max(crop_h, crop_w)
    if rgb_arr.shape[:2] != (s, s):
        raise ValueError(f"Expected square canvas ({s}, {s}), got {rgb_arr.shape[:2]}")
    if record.get("canvas_size") is not None:
        if int(record["canvas_size"]) != s:
            raise ValueError(f"record canvas_size {record['canvas_size']} != max(crop_h, crop_w)={s}")
        if record.get("pad_top") is None or record.get("pad_left") is None:
            raise ValueError("Square canvas record missing pad_top or pad_left")

    expected_top = (s - crop_h) // 2
    expected_left = (s - crop_w) // 2
    if (pad_top, pad_left) != (expected_top, expected_left):
        raise ValueError(
            f"Padding mismatch: got (pad_top={pad_top}, pad_left={pad_left}), "
            f"expected ({expected_top}, {expected_left})"
        )
    if record.get("pad_bottom") is not None and int(record["pad_bottom"]) != s - crop_h - pad_top:
        raise ValueError("pad_bottom mismatch")
    if record.get("pad_right") is not None and int(record["pad_right"]) != s - crop_w - pad_left:
        raise ValueError("pad_right mismatch")

    rect_rgb = rgb_arr[pad_top : pad_top + crop_h, pad_left : pad_left + crop_w].copy()
    rect_mask = mask_bool[pad_top : pad_top + crop_h, pad_left : pad_left + crop_w].copy()

    if int(rect_mask.sum()) != int(mask_bool.sum()):
        raise ValueError("Centred canvas mask contains foreground pixels inside square padding border")
    if require_black_outside and bool(rgb_arr[~mask_bool].any()):
        raise ValueError("Non-zero RGB pixel detected outside foreground mask")

    return rect_rgb, rect_mask


def compute_aspect_preserving_geometry(
    src_hw: tuple[int, int],
    target_hw: tuple[int, int],
) -> AspectGeometry:
    """Compute uniform aspect-preserving resize and centered padding for ``(h, w) -> (H, W)``."""
    h, w = src_hw
    H, W = target_hw
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 1 for v in (h, w, H, W)):
        raise ValueError(f"Expected positive integer dimensions, got src={src_hw!r}, target={target_hw!r}")
    h, w, H, W = int(h), int(w), int(H), int(W)
    scale = min(H / h, W / w)
    new_h = max(1, min(H, round(h * scale)))
    new_w = max(1, min(W, round(w * scale)))
    pad_top = (H - new_h) // 2
    pad_bottom = H - new_h - pad_top
    pad_left = (W - new_w) // 2
    pad_right = W - new_w - pad_left
    return AspectGeometry(
        src_h=h,
        src_w=w,
        target_h=H,
        target_w=W,
        scale=float(scale),
        new_h=new_h,
        new_w=new_w,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        pad_left=pad_left,
        pad_right=pad_right,
    )


def _resolve_cv2_interp(interpolation: str, scale: float) -> int:
    if interpolation not in ALLOWED_INTERPOLATIONS:
        raise ValueError(f"Unsupported interpolation {interpolation!r}; expected {ALLOWED_INTERPOLATIONS}")
    if interpolation == "auto":
        if abs(scale - 1.0) < 1e-12:
            return cv2.INTER_NEAREST
        return cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "area": cv2.INTER_AREA,
    }[interpolation]


def _place_centered(
    content_rgb: np.ndarray,
    content_mask: np.ndarray,
    geom: AspectGeometry,
    *,
    content_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    canvas_rgb = np.zeros((geom.target_h, geom.target_w, 3), dtype=np.uint8)
    canvas_mask = np.zeros((geom.target_h, geom.target_w), dtype=bool)
    valid = np.zeros((geom.target_h, geom.target_w), dtype=bool)

    y0, y1 = geom.pad_top, geom.pad_top + geom.new_h
    x0, x1 = geom.pad_left, geom.pad_left + geom.new_w
    canvas_rgb[y0:y1, x0:x1] = content_rgb
    canvas_mask[y0:y1, x0:x1] = content_mask
    valid[y0:y1, x0:x1] = True

    soft = None
    if content_weight is not None:
        soft = np.zeros((geom.target_h, geom.target_w), dtype=np.float32)
        soft[y0:y1, x0:x1] = content_weight.astype(np.float32, copy=False)
    return canvas_rgb, canvas_mask, valid, soft


def resample_foreground(
    rgb: np.ndarray,
    mask: np.ndarray,
    target_hw: tuple[int, int],
    *,
    resample_mode: str = "mask_aware_foreground_resampling",
    interpolation: str = "auto",
    mask_threshold: float | None = None,
    eps: float = 1e-4,
) -> ResampleResult:
    """Resample `(rgb, mask)` onto centered `(H, W)` canvas under one of the 4 audited variants."""
    if resample_mode not in RESAMPLE_MODES:
        raise ValueError(f"Unsupported resample_mode {resample_mode!r}; expected one of {RESAMPLE_MODES}")
    rgb_arr, mask_bool = _validate_rgb_and_mask(rgb, mask)
    geom = compute_aspect_preserving_geometry(rgb_arr.shape[:2], target_hw)

    if interpolation == "auto" and geom.new_h == geom.src_h and geom.new_w == geom.src_w:
        interp_flag = cv2.INTER_NEAREST
    else:
        interp_flag = _resolve_cv2_interp(interpolation, geom.scale)

    dsize = (geom.new_w, geom.new_h)
    thresh = 0.5 if mask_threshold is None else float(mask_threshold)

    if geom.new_h == geom.src_h and geom.new_w == geom.src_w and interpolation in ("auto", "nearest"):
        # Exact identity copy when dimensions are unchanged under nearest/auto.
        fg_copy = rgb_arr.copy()
        if resample_mode in ("shared_foreground_resampling", "mask_aware_foreground_resampling"):
            fg_copy = np.where(mask_bool[..., None], fg_copy, np.uint8(0))
        out_rgb, out_mask, valid, soft = _place_centered(
            fg_copy, mask_bool.copy(), geom, content_weight=mask_bool.astype(np.float32)
        )
        return ResampleResult(
            rgb=out_rgb,
            mask=out_mask,
            valid_content_mask=valid,
            geometry=geom,
            resample_mode=resample_mode,
            interpolation=interpolation,
            soft_weight=soft,
        )

    if resample_mode == "standard_rgb_interp":
        # Standard RGB interpolation directly on rgb (can bleed background into foreground and vice versa).
        rgb_interp_flag = cv2.INTER_LINEAR if interpolation == "auto" and geom.scale >= 1.0 else (
            cv2.INTER_AREA if interpolation == "auto" else interp_flag
        )
        resized_rgb = cv2.resize(rgb_arr, dsize, interpolation=rgb_interp_flag)
        resized_mask = cv2.resize(mask_bool.astype(np.uint8), dsize, interpolation=cv2.INTER_NEAREST) > 0
        soft_w = resized_mask.astype(np.float32)
    elif resample_mode == "mask_interp":
        # Continuous mask interpolation + unmasked standard RGB interpolation.
        rgb_interp_flag = cv2.INTER_LINEAR if interpolation == "auto" and geom.scale >= 1.0 else (
            cv2.INTER_AREA if interpolation == "auto" else interp_flag
        )
        resized_rgb = cv2.resize(rgb_arr, dsize, interpolation=rgb_interp_flag)
        soft_w = cv2.resize(mask_bool.astype(np.float32), dsize, interpolation=rgb_interp_flag)
        resized_mask = soft_w >= thresh
    elif resample_mode == "shared_foreground_resampling":
        # Coherent same-grid interpolation of black-masked foreground and mask (no weight division).
        fg_only = np.where(mask_bool[..., None], rgb_arr, np.uint8(0)).astype(np.float32)
        shared_flag = cv2.INTER_AREA if (interpolation == "auto" and geom.scale < 1.0) else (
            cv2.INTER_LINEAR if interpolation == "auto" else interp_flag
        )
        fg_interp = cv2.resize(fg_only, dsize, interpolation=shared_flag)
        soft_w = cv2.resize(mask_bool.astype(np.float32), dsize, interpolation=shared_flag)
        resized_mask = soft_w >= thresh
        resized_rgb = np.where(
            resized_mask[..., None],
            np.clip(np.rint(fg_interp), 0.0, 255.0).astype(np.uint8),
            np.uint8(0),
        )
    else:
        # mask_aware_foreground_resampling: premultiplied F * M normalized by interpolated mask weight w >= eps.
        mask_f = mask_bool.astype(np.float32)
        premult = rgb_arr.astype(np.float32) * mask_f[..., None]
        ma_flag = cv2.INTER_AREA if (interpolation == "auto" and geom.scale < 1.0) else (
            cv2.INTER_LINEAR if interpolation == "auto" else interp_flag
        )
        num = cv2.resize(premult, dsize, interpolation=ma_flag)
        soft_w = cv2.resize(mask_f, dsize, interpolation=ma_flag)
        if ma_flag == cv2.INTER_CUBIC:
            # Guard against bicubic negative overshoot in weights.
            soft_w = np.clip(soft_w, 0.0, 1.0)

        if mask_threshold is not None:
            eff_thresh = float(mask_threshold)
        elif geom.scale >= 1.0:
            eff_thresh = 0.5
        else:
            # Preserve thin 1px strokes and tiny isolated objects under area downscaling.
            eff_thresh = max(float(eps), min(0.5, 0.45 * (geom.scale ** 2)))
            if ma_flag == cv2.INTER_CUBIC:
                eff_thresh = max(eff_thresh, 0.05)

        resized_mask = (soft_w > 0) & (soft_w >= eff_thresh)
        denom = np.maximum(soft_w[..., None], float(eps))
        if mask_threshold is None and not resized_mask.any() and soft_w.max() > 0:
            # Extreme shrink can put every positive pixel below epsilon.
            index = np.unravel_index(soft_w.argmax(), soft_w.shape)
            resized_mask[index] = True
            denom[index] = soft_w[index]
        unpremult = np.where(resized_mask[..., None], num / denom, 0.0)
        resized_rgb = np.where(
            resized_mask[..., None],
            np.clip(np.rint(unpremult), 0.0, 255.0).astype(np.uint8),
            np.uint8(0),
        )

    out_rgb, out_mask, valid, out_soft = _place_centered(
        resized_rgb, resized_mask, geom, content_weight=soft_w
    )
    return ResampleResult(
        rgb=out_rgb,
        mask=out_mask,
        valid_content_mask=valid,
        geometry=geom,
        resample_mode=resample_mode,
        interpolation=interpolation,
        soft_weight=out_soft,
    )


def _reference_nearest_fg(rgb: np.ndarray, mask: np.ndarray, geom: AspectGeometry) -> np.ndarray:
    """Nearest valid foreground RGB at each rescaled content pixel (for boundary color-bleed audit)."""
    _, indices = distance_transform_edt(~mask, return_indices=True)
    nearest_rgb = rgb[indices[0], indices[1]]
    content = cv2.resize(nearest_rgb, (geom.new_w, geom.new_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((geom.target_h, geom.target_w, 3), dtype=np.uint8)
    canvas[geom.pad_top : geom.pad_top + geom.new_h, geom.pad_left : geom.pad_left + geom.new_w] = content
    return canvas


def _boundary_band(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask.copy()
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    band = mask & ~eroded
    return band if band.any() else mask


def _component_retention_metrics(
    src_mask: np.ndarray,
    out_mask: np.ndarray,
    geom: AspectGeometry,
    *,
    small_area_threshold: int = 25,
) -> dict[str, Any]:
    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(src_mask.astype(np.uint8), connectivity=8)
    dt_inside = distance_transform_edt(src_mask)
    thin_total = 0
    thin_survived = 0
    small_total = 0
    small_retained = 0

    out_content = out_mask[geom.pad_top : geom.pad_top + geom.new_h, geom.pad_left : geom.pad_left + geom.new_w]
    for cid in range(1, n_comp):
        x, y, w, h, area = [int(v) for v in stats[cid]]
        comp_mask = labels == cid
        max_dt = float(dt_inside[comp_mask].max())
        is_thin = (min(w, h) <= 2) or (max_dt <= 1.2)
        is_small = area <= int(small_area_threshold)

        scaled_footprint = cv2.resize(
            comp_mask.astype(np.float32),
            (geom.new_w, geom.new_h),
            interpolation=cv2.INTER_AREA if geom.scale < 1.0 else cv2.INTER_LINEAR,
        ) > 0.0
        if not scaled_footprint.any():
            sy = min(geom.new_h - 1, max(0, round((y + h * 0.5) * geom.scale)))
            sx = min(geom.new_w - 1, max(0, round((x + w * 0.5) * geom.scale)))
            scaled_footprint[sy, sx] = True

        survived = bool((out_content & scaled_footprint).any())
        if is_thin:
            thin_total += 1
            thin_survived += int(survived)
        if is_small:
            small_total += 1
            small_retained += int(survived)

    return {
        "total_components": max(0, n_comp - 1),
        "thin_component_count": thin_total,
        "thin_component_survived": thin_survived,
        "thin_component_survival": (thin_survived / thin_total) if thin_total else None,
        "small_object_count": small_total,
        "small_object_retained": small_retained,
        "small_object_retention": (small_retained / small_total) if small_total else None,
    }


def audit_resampling(
    rgb: np.ndarray,
    mask: np.ndarray,
    target_hw: tuple[int, int],
    *,
    alt_background: np.ndarray | None = None,
    noise_background: np.ndarray | None = None,
    interpolation: str = "auto",
    small_area_threshold: int = 25,
) -> dict[str, Any]:
    """Audit all four resampling variants on boundary contamination, retention, alignment, and E4/E5 parity."""
    rgb_arr, mask_bool = _validate_rgb_and_mask(rgb, mask)
    if not mask_bool.any():
        raise ValueError("audit_resampling requires a non-empty foreground mask")
    geom = compute_aspect_preserving_geometry(rgb_arr.shape[:2], target_hw)

    if alt_background is None:
        alt_bg = np.zeros_like(rgb_arr)
        alt_bg[:, :] = np.array([0, 255, 0], dtype=np.uint8)
    else:
        alt_bg = np.asarray(alt_background, dtype=np.uint8)
        if alt_bg.shape != rgb_arr.shape:
            raise ValueError(f"alt_background shape {alt_bg.shape} != {rgb_arr.shape}")

    if noise_background is None:
        rng = np.random.Generator(np.random.PCG64(42))
        native_noise = rng.integers(0, 2, size=rgb_arr.shape, dtype=np.uint8) * np.uint8(255)
        target_noise = rng.integers(0, 2, size=(geom.target_h, geom.target_w, 3), dtype=np.uint8) * np.uint8(255)
    else:
        target_noise = np.asarray(noise_background, dtype=np.uint8)
        if target_noise.shape != (geom.target_h, geom.target_w, 3):
            raise ValueError(f"noise_background shape {target_noise.shape} != {(geom.target_h, geom.target_w, 3)}")
        native_noise = cv2.resize(target_noise, (geom.src_w, geom.src_h), interpolation=cv2.INTER_NEAREST)

    e4_src = np.where(mask_bool[..., None], rgb_arr, np.uint8(0))
    alt_src = np.where(mask_bool[..., None], rgb_arr, alt_bg)
    e5_native_src = np.where(mask_bool[..., None], rgb_arr, native_noise)
    ref_fg = _reference_nearest_fg(rgb_arr, mask_bool, geom)

    ideal_area_mask = cv2.resize(
        mask_bool.astype(np.float32),
        (geom.new_w, geom.new_h),
        interpolation=cv2.INTER_AREA if geom.scale < 1.0 else cv2.INTER_LINEAR,
    ) > 0.0

    results: dict[str, Any] = {}
    for mode in RESAMPLE_MODES:
        res_e4 = resample_foreground(e4_src, mask_bool, target_hw, resample_mode=mode, interpolation=interpolation)
        res_alt = resample_foreground(alt_src, mask_bool, target_hw, resample_mode=mode, interpolation=interpolation)

        if mode in ("standard_rgb_interp", "mask_interp"):
            # Unmasked pipelines interpolate pre-composited images directly.
            res_e5_pre = resample_foreground(
                e5_native_src, mask_bool, target_hw, resample_mode=mode, interpolation=interpolation
            )
            e4_out = res_e4.rgb
            e5_out = res_e5_pre.rgb
        else:
            e4_out = np.where(res_e4.mask[..., None], res_e4.rgb, np.uint8(0))
            e5_out = np.where(res_e4.mask[..., None], res_e4.rgb, target_noise)

        m_out = res_e4.mask
        band = _boundary_band(m_out)
        if m_out.any():
            bg_bleed_mae = float(
                np.abs(res_alt.rgb[band].astype(np.float32) - res_e4.rgb[band].astype(np.float32)).mean()
            )
            fg_error_mae = float(
                np.abs(res_e4.rgb[band].astype(np.float32) - ref_fg[band].astype(np.float32)).mean()
            )
            e4_e5_fg_diff_max = int(
                np.abs(e4_out[m_out].astype(np.int16) - e5_out[m_out].astype(np.int16)).max()
            )
            e4_e5_equal = bool(np.array_equal(e4_out[m_out], e5_out[m_out]))
        else:
            bg_bleed_mae = 0.0
            fg_error_mae = 0.0
            e4_e5_fg_diff_max = 0
            e4_e5_equal = True

        nonzero_outside_mask = int((e4_out[~m_out] != 0).any(axis=-1).sum())
        outside_valid_fg = int(m_out[~res_e4.valid_content_mask].sum())
        out_content_mask = m_out[geom.pad_top : geom.pad_top + geom.new_h, geom.pad_left : geom.pad_left + geom.new_w]
        inter = int((out_content_mask & ideal_area_mask).sum())
        union = int((out_content_mask | ideal_area_mask).sum())
        mask_iou = (inter / union) if union else 1.0

        comp_metrics = _component_retention_metrics(
            mask_bool, m_out, geom, small_area_threshold=small_area_threshold
        )
        results[mode] = {
            "boundary_bg_bleed_mae": bg_bleed_mae,
            "boundary_fg_error_mae": fg_error_mae,
            "boundary_color_contamination": max(bg_bleed_mae, fg_error_mae),
            "nonzero_outside_mask_pixels": nonzero_outside_mask,
            "outside_valid_content_pixels": outside_valid_fg,
            "mask_area_out": int(m_out.sum()),
            "mask_iou_vs_area": float(mask_iou),
            "mask_image_aligned": (
                outside_valid_fg == 0
                and res_e4.rgb.shape == (geom.target_h, geom.target_w, 3)
                and m_out.shape == (geom.target_h, geom.target_w)
            ),
            "e4_e5_foreground_equal": e4_e5_equal,
            "e4_e5_foreground_max_diff": e4_e5_fg_diff_max,
            **comp_metrics,
        }

    return {
        "review_status": PENDING_REVIEW_STATUS,
        "target_hw": [geom.target_h, geom.target_w],
        "src_hw": [geom.src_h, geom.src_w],
        "scale": geom.scale,
        "interpolation": interpolation,
        "variants": results,
    }
