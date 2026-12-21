"""One independent prompt, in-memory verification, compact masks, and per-instance checks."""
from vision import (  # Import before pyarrow on Windows so torch/c10.dll initializes cleanly.
    ARCH,
    DINO,
    HASH,
    SAM,
    centre,
    crop,
    expand,
    filter_mask,
    geometry,
    np,
    region,
    sha,
)
from storage import (
    atomic,
    pack_mask,
    png,
    reconstruct_native_mask,
    unpack_mask,
    write,
)
import csv
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
from PIL import Image

from storage import DEFAULT_SCHEMA_PATH, load_schema

TABLES, SCHEMA_SPEC = load_schema()
META = TABLES["metadata"]
TABLES_V12, SCHEMA_SPEC_V12 = load_schema(schema_version="1.2.0")
META_V12 = TABLES_V12["metadata"]

_FINAL_NONEMPTY_FIELDS = (
    "crop_bbox_xyxy",
    "crop_x0",
    "crop_y0",
    "crop_w",
    "crop_h",
    "canvas_size",
    "pad_top",
    "pad_bottom",
    "pad_left",
    "pad_right",
    "dx",
    "dy",
    "final_image_path",
    "final_image_sha256",
    "mask_height",
    "mask_width",
    "mask_packed_sha256",
)

_FINAL_NONEMPTY_FIELDS_V13 = (
    "crop_bbox_xyxy",
    "crop_x0",
    "crop_y0",
    "crop_w",
    "crop_h",
    "stored_height",
    "stored_width",
    "final_image_path",
    "final_image_sha256",
    "mask_height",
    "mask_width",
    "mask_packed_sha256",
)

_SQUARE_ONLY_FIELDS = (
    "canvas_size",
    "pad_top",
    "pad_bottom",
    "pad_left",
    "pad_right",
    "dx",
    "dy",
)


def _resolve_strategy_and_pv(filtering_strategy: str, preprocessing_version: str | None) -> tuple[str, str]:
    strategy = str(filtering_strategy)
    if strategy not in ("C0", "C2"):
        raise ValueError(f"Unsupported filtering_strategy: {filtering_strategy!r}")
    pv = ("1.3" if strategy == "C0" else "1.2") if preprocessing_version is None else str(preprocessing_version)
    if (strategy, pv) not in (("C0", "1.3"), ("C2", "1.2")):
        raise ValueError(
            f"Incompatible filtering_strategy={strategy!r} and preprocessing_version={pv!r}"
        )
    return strategy, pv


def schema(schema_version: str = "1.3.0") -> pa.Schema:
    """Return the canonical PyArrow metadata schema for the requested version."""
    sv = str(schema_version)
    if sv == "1.3.0":
        return META
    if sv == "1.2.0":
        return META_V12
    raise ValueError(f"Unsupported schema_version: {schema_version!r}")


def verify(root: Path | str, rec: dict[str, Any], mask_packed: bytes | None = None) -> None:
    """Verify final file SHA-256 digests, empty/non-empty invariants, packed mask, and Arrow schema."""
    root_path = Path(root)
    for rel_path, digest in rec["files"].items():
        if sha(root_path / rel_path) != digest:
            raise IOError(rel_path)

    m = rec["meta"]
    sv = str(m.get("schema_version", "1.2.0"))
    if sv not in ("1.2.0", "1.3.0"):
        raise ValueError(f"Unsupported schema_version: {sv!r}")
    target_schema = META if sv == "1.3.0" else META_V12

    nonempty = int(m["expanded_mask_area_px"]) > 0
    if (mask_packed is not None) != nonempty:
        raise ValueError(
            f"mask_packed presence ({mask_packed is not None}) inconsistent with "
            f"expanded_mask_area_px ({m['expanded_mask_area_px']})"
        )

    if sv == "1.3.0":
        if m.get("storage_layout") != "native_tight_rect_v1":
            raise ValueError(f"v1.3.0 requires storage_layout='native_tight_rect_v1', got {m.get('storage_layout')!r}")
        for sq_key in _SQUARE_ONLY_FIELDS:
            if m.get(sq_key) is not None:
                raise ValueError(f"v1.3.0 field {sq_key!r} must be None, got {m.get(sq_key)!r}")
        for key in _FINAL_NONEMPTY_FIELDS_V13:
            val = m.get(key)
            if nonempty and val is None:
                raise ValueError(f"Missing required non-empty field {key!r}")
            if not nonempty and val is not None:
                raise ValueError(f"Field {key!r} must be None for empty mask")

        if nonempty:
            ch, cw = int(m["crop_h"]), int(m["crop_w"])
            if ch < 1 or cw < 1:
                raise ValueError("crop_w and crop_h must be >= 1")
            if (
                int(m["stored_height"]) != ch
                or int(m["stored_width"]) != cw
                or int(m["mask_height"]) != ch
                or int(m["mask_width"]) != cw
            ):
                raise ValueError("stored_height/stored_width/mask_height/mask_width must match crop_h/crop_w")
            if int(m["foreground_pixel_count"]) != int(m["expanded_mask_area_px"]):
                raise ValueError("foreground_pixel_count != expanded_mask_area_px")
            if int(m["background_pixel_count"]) != ch * cw - int(m["foreground_pixel_count"]):
                raise ValueError("background_pixel_count mismatch")
            expected_bbox = [
                int(m["crop_x0"]),
                int(m["crop_y0"]),
                int(m["crop_x0"]) + cw,
                int(m["crop_y0"]) + ch,
            ]
            if list(m["crop_bbox_xyxy"]) != expected_bbox:
                raise ValueError("crop_bbox_xyxy inconsistent with crop_x0/y0/w/h")
            img_rel = m["final_image_path"]
            if img_rel not in rec["files"] or rec["files"][img_rel] != m["final_image_sha256"]:
                raise ValueError("final_image_path / final_image_sha256 missing or inconsistent with files")
            unpacked = unpack_mask(
                mask_packed,
                ch,
                cw,
                expected_sha256=m["mask_packed_sha256"],
                expected_fg_count=int(m["foreground_pixel_count"]),
                bit_order=m["mask_bit_order"],
                encoding_version=m["mask_encoding_version"],
            )
            if not (unpacked[0, :].any() and unpacked[-1, :].any() and unpacked[:, 0].any() and unpacked[:, -1].any()):
                raise ValueError("Unpacked mask does not satisfy tight rectangular bounds")
            with Image.open(root_path / img_rel) as im:
                if im.format != "PNG" or im.mode != "RGB" or im.size != (cw, ch):
                    raise ValueError(
                        f"Stored PNG geometry mismatch for {img_rel}: format={im.format}, mode={im.mode}, size={im.size}, expected=({cw}, {ch})"
                    )
                if np.asarray(im, dtype=np.uint8)[~unpacked].any():
                    raise ValueError(f"Non-zero background RGB pixel in {img_rel}")
        else:
            if rec["files"]:
                raise ValueError("Empty mask record must have no retained files")
            if int(m["foreground_pixel_count"]) != 0 or int(m["background_pixel_count"]) != 0:
                raise ValueError("Empty mask must have zero foreground and background pixel counts")
            if (
                m.get("qc_status") != "REJECTED"
                or m.get("disposition") != "REJECTED"
                or m.get("active_membership") is not False
                or m.get("extraction_failure_reason") != "EMPTY_MASK"
                or m.get("mask_encoding_version") != "packbits_v1"
                or m.get("mask_bit_order") != "big"
            ):
                raise ValueError("Empty mask metadata invariant mismatch")
    else:
        for key in _FINAL_NONEMPTY_FIELDS:
            val = m.get(key)
            if nonempty and val is None:
                raise ValueError(f"Missing required non-empty field {key!r}")
            if not nonempty and val is not None:
                raise ValueError(f"Field {key!r} must be None for empty mask")

        if nonempty:
            s = int(m["canvas_size"])
            if s < 1 or int(m["mask_height"]) != s or int(m["mask_width"]) != s:
                raise ValueError("mask_height, mask_width, and canvas_size must match and be >= 1")
            if int(m["foreground_pixel_count"]) != int(m["expanded_mask_area_px"]):
                raise ValueError("foreground_pixel_count != expanded_mask_area_px")
            if int(m["background_pixel_count"]) != s * s - int(m["foreground_pixel_count"]):
                raise ValueError("background_pixel_count mismatch")
            if int(m["crop_w"]) < 1 or int(m["crop_h"]) < 1:
                raise ValueError("crop_w and crop_h must be >= 1")
            expected_bbox = [
                int(m["crop_x0"]),
                int(m["crop_y0"]),
                int(m["crop_x0"]) + int(m["crop_w"]),
                int(m["crop_y0"]) + int(m["crop_h"]),
            ]
            if list(m["crop_bbox_xyxy"]) != expected_bbox:
                raise ValueError("crop_bbox_xyxy inconsistent with crop_x0/y0/w/h")
            if int(m["dx"]) != int(m["pad_left"]) - int(m["crop_x0"]) or int(m["dy"]) != int(m["pad_top"]) - int(m["crop_y0"]):
                raise ValueError("dx/dy translation mismatch")
            img_rel = m["final_image_path"]
            if img_rel not in rec["files"] or rec["files"][img_rel] != m["final_image_sha256"]:
                raise ValueError("final_image_path / final_image_sha256 missing or inconsistent with files")
            unpack_mask(
                mask_packed,
                int(m["mask_height"]),
                int(m["mask_width"]),
                expected_sha256=m["mask_packed_sha256"],
                expected_fg_count=int(m["foreground_pixel_count"]),
                bit_order=m["mask_bit_order"],
                encoding_version=m["mask_encoding_version"],
            )
        else:
            if rec["files"]:
                raise ValueError("Empty mask record must have no retained files")
            if int(m["foreground_pixel_count"]) != 0 or int(m["background_pixel_count"]) != 0:
                raise ValueError("Empty mask must have zero foreground and background pixel counts")
            if m.get("qc_status") != "REJECTED" or m.get("disposition") != "REJECTED":
                raise ValueError("Empty mask must have qc_status == REJECTED and disposition == REJECTED")

    strategy = m.get("component_filtering_strategy")
    if strategy == "C0":
        if m.get("preprocessing_version") != "1.3":
            raise ValueError(f"C0 requires preprocessing_version='1.3', got {m.get('preprocessing_version')!r}")
        if m.get("feature_extractor_architecture") != "none":
            raise ValueError(f"C0 requires feature_extractor_architecture='none', got {m.get('feature_extractor_architecture')!r}")
        if m.get("feature_extractor_checkpoint") != "none":
            raise ValueError(f"C0 requires feature_extractor_checkpoint='none', got {m.get('feature_extractor_checkpoint')!r}")
        if m.get("similarity_threshold") is not None:
            raise ValueError(f"C0 requires similarity_threshold=None, got {m.get('similarity_threshold')!r}")
        if len(m.get("component_similarity_scores") or {}) != 0:
            raise ValueError("C0 requires empty component_similarity_scores")
        if len(m.get("component_rejection_reasons") or {}) != 0:
            raise ValueError("C0 requires empty component_rejection_reasons")
        if len(m.get("rejected_component_ids") or []) != 0:
            raise ValueError("C0 requires empty rejected_component_ids")
        if int(m["component_filtered_mask_area_px"]) != int(m["raw_mask_area_px"]):
            raise ValueError("C0 requires component_filtered_mask_area_px == raw_mask_area_px")
        if "SIMILARITY_UNCERTAIN" in (m.get("qc_flags") or []):
            raise ValueError("C0 forbids SIMILARITY_UNCERTAIN QC flag")
        validate_c0_metadata(m, rec["parts"])
    elif strategy == "C2":
        if m.get("preprocessing_version") != "1.2":
            raise ValueError(f"C2 requires preprocessing_version='1.2', got {m.get('preprocessing_version')!r}")
        if m.get("feature_extractor_architecture") != ARCH:
            raise ValueError(f"C2 requires feature_extractor_architecture={ARCH!r}, got {m.get('feature_extractor_architecture')!r}")
        if m.get("feature_extractor_checkpoint") != f"{DINO}:{HASH[DINO]}":
            raise ValueError("C2 feature_extractor_checkpoint mismatch")
    else:
        raise ValueError(f"Unsupported component_filtering_strategy: {strategy!r}")

    row = {**m, "mask_packed": mask_packed}
    if set(row) != set(target_schema.names):
        raise ValueError("Metadata field mismatch")
    if any(row.get(f.name) is None and not f.nullable for f in target_schema):
        missing = [f.name for f in target_schema if row.get(f.name) is None and not f.nullable]
        raise ValueError(f"Missing required field(s): {missing}")
    pa.Table.from_pylist([row], schema=target_schema).validate(full=True)


def validate_c0_metadata(m, parts):
    """Validate retained-component and boundary accounting without storing raw masks."""
    raw = int(m["raw_mask_area_px"])
    filtered = int(m["component_filtered_mask_area_px"])
    expanded = int(m["expanded_mask_area_px"])
    radius = int(raw >= 4096) + int(raw >= 32768)
    if not (
        0 <= raw == filtered <= expanded <= int(m["orig_width"]) * int(m["orig_height"])
        and expanded == int(m["foreground_pixel_count"])
        and int(m["boundary_expansion_radius_px"]) == radius
        and int(m["additional_retained_px"]) == expanded - raw
        and (radius != 0 or expanded == raw)
        and 0 <= int(m["pixels_extending_outside_bbox"]) <= expanded
    ):
        raise ValueError("C0 area/dilation accounting mismatch")
    ids = [part["id"] for part in parts]
    expected_ids = [f"{m['instance_id']}__comp_{i:03d}" for i in range(1, len(parts) + 1)]
    areas = [int(part["area"]) for part in parts]
    if not (
        ids == expected_ids == list(m["accepted_component_ids"])
        and len(parts) == int(m["connected_component_count"])
        and (ids[0] if ids else None) == m["reference_component_id"]
        and ids[1:] == list(m["secondary_component_ids"])
        and sum(areas) == raw
        and all(area > 0 for area in areas)
        and int(m["largest_component_area_px"]) == (areas[0] if areas else 0)
        and np.isclose(float(m["largest_component_fraction"]), (areas[0] / raw if areas else 0), rtol=1e-6, atol=1e-8)
        and all(part["keep"] is True and part["score"] is None
                and part["reason"] == "PASS_C0_RAW_MASK_ALL_COMPONENTS" for part in parts)
    ):
        raise ValueError("C0 component retention metadata mismatch")


def extract(
    models: Any,
    root: Path | str,
    rgb: np.ndarray,
    source: dict[str, Any],
    b: dict[str, Any],
    classes: dict[str, list[Any]],
    *,
    run_id: str = "smoke",
    schema_version: str = "1.3.0",
    preprocessing_version: str | None = None,
    filtering_strategy: str = "C0",
) -> tuple[dict[str, Any], bytes | None]:
    """Run HQ-SAM 2, component filtering (C0 or legacy C2), and D_adapt in memory; return (rec, mask_packed)."""
    sv = str(schema_version)
    if sv not in ("1.3.0", "1.2.0"):
        raise ValueError(f"Unsupported schema_version: {schema_version!r}")
    strategy, pv = _resolve_strategy_and_pv(filtering_strategy, preprocessing_version)
    if strategy == "C0":
        assert getattr(models, "net", None) is None, "DINOv2 model must be None under C0"
        if getattr(models, "filtering_strategy", "C0") != "C0":
            raise ValueError(f"Models filtering_strategy={models.filtering_strategy!r} incompatible with C0")

    root_path = Path(root)
    sid, split, w = source["source_image_id"], source["split"], source["wnid"]
    iid, box = b["instance_id"], [int(v) for v in b["xy"]]
    peers = [a["xy"] for a in source["boxes"] if a != b]

    raw, score, stability = models.predict(box)
    h, width = rgb.shape[:2]
    if raw.shape != (h, width) or not np.isfinite([score, stability]).all():
        raise ValueError("Invalid SAM output")
    raw = np.asarray(raw, dtype=bool)

    flags: list[str] = []
    if score < 0.70:
        flags.append("LOW_PRED_IOU")
    if source["warning"]:
        flags.append("CORRUPT_JPEG_DECODE")

    f, parts, vectors = filter_mask(
        rgb,
        raw,
        box,
        peers,
        iid,
        None if strategy == "C0" else models.features,
        flags,
        filtering_strategy=strategy,
    )
    f = np.asarray(f, dtype=bool)
    if (f & ~raw).any():
        raise ValueError("Filtered pixels outside raw mask")
    if strategy == "C0":
        if not np.array_equal(f, raw):
            raise ValueError("C0 requires component-filtered mask to equal raw mask")
        rejected_mask = np.zeros_like(raw, dtype=bool)
    else:
        rejected_mask = raw & ~f

    e, radius = expand(f, rejected_mask)
    e = np.asarray(e, dtype=bool)
    if (e & rejected_mask).any() or (f & ~e).any():
        raise ValueError("Expansion invariant failure")

    files: dict[str, str] = {}
    if e.any():
        if sv == "1.3.0":
            ys, xs = np.where(e)
            cy0, cy1 = int(ys.min()), int(ys.max()) + 1
            cx0, cx1 = int(xs.min()), int(xs.max()) + 1
            coords = [cx0, cy0, cx1, cy1]
            ch, cw = cy1 - cy0, cx1 - cx0
            crop_mask = e[cy0:cy1, cx0:cx1].copy()
            crop_rgb = rgb[cy0:cy1, cx0:cx1].copy()
            crop_rgb[~crop_mask] = 0

            if (
                not (crop_mask[0, :].any() and crop_mask[-1, :].any() and crop_mask[:, 0].any() and crop_mask[:, -1].any())
                or int(crop_mask.sum()) != int(e.sum())
                or not np.array_equal(crop_rgb[crop_mask], rgb[e])
                or bool(crop_rgb[~crop_mask].any())
            ):
                raise ValueError("Tight rectangular crop invariant")

            packed = pack_mask(crop_mask)
            mask_packed_bytes = packed["mask_packed"]
            mask_h = packed["mask_height"]
            mask_w = packed["mask_width"]
            mask_enc_ver = packed["mask_encoding_version"]
            mask_bit_ord = packed["mask_bit_order"]
            fg_count = packed["foreground_pixel_count"]
            mask_sha = packed["mask_packed_sha256"]

            unpacked_check = unpack_mask(
                mask_packed_bytes,
                mask_h,
                mask_w,
                expected_sha256=mask_sha,
                expected_fg_count=fg_count,
                bit_order=mask_bit_ord,
                encoding_version=mask_enc_ver,
            )
            if not np.array_equal(unpacked_check, crop_mask):
                raise ValueError("Packed mask round-trip mismatch")
            reconstructed_check = reconstruct_native_mask(
                unpacked_check,
                h,
                width,
                cy0,
                cx0,
                ch,
                cw,
                None,
                None,
            )
            if not np.array_equal(reconstructed_check, e):
                raise ValueError("Reconstructed native mask mismatch")

            img = f"images/{split}/{w}/{iid}.png"
            png(root_path / img, crop_rgb)
            img_sha = sha(root_path / img)
            files[img] = img_sha
            stored_h, stored_w = ch, cw
            s = t = bot = l = right = dx = dy = None
            bg_count = ch * cw - fg_count
        else:
            coords, rgba = crop(rgb, e)
            im, centred_mask, (t, bot, l, right) = centre(rgba)
            centred_mask = np.asarray(centred_mask, dtype=bool)
            s = int(centred_mask.shape[0])
            ch, cw = int(rgba.shape[0]), int(rgba.shape[1])
            cx0, cy0, cx1, cy1 = [int(v) for v in coords]

            if (
                int(centred_mask.sum()) != int(e.sum())
                or not np.array_equal(im[centred_mask], rgb[e])
                or bool(im[~centred_mask].any())
                or not np.array_equal(centred_mask[t : t + ch, l : l + cw], e[region(coords)])
                or max(ch, cw) != s
                or not (0 <= bot - t <= 1)
                or not (0 <= right - l <= 1)
            ):
                raise ValueError("Centring invariant")

            packed = pack_mask(centred_mask)
            mask_packed_bytes = packed["mask_packed"]
            mask_h = packed["mask_height"]
            mask_w = packed["mask_width"]
            mask_enc_ver = packed["mask_encoding_version"]
            mask_bit_ord = packed["mask_bit_order"]
            fg_count = packed["foreground_pixel_count"]
            mask_sha = packed["mask_packed_sha256"]

            unpacked_check = unpack_mask(
                mask_packed_bytes,
                mask_h,
                mask_w,
                expected_sha256=mask_sha,
                expected_fg_count=fg_count,
                bit_order=mask_bit_ord,
                encoding_version=mask_enc_ver,
            )
            if not np.array_equal(unpacked_check, centred_mask):
                raise ValueError("Packed mask round-trip mismatch")
            reconstructed_check = reconstruct_native_mask(
                unpacked_check,
                h,
                width,
                cy0,
                cx0,
                ch,
                cw,
                t,
                l,
            )
            if not np.array_equal(reconstructed_check, e):
                raise ValueError("Reconstructed native mask mismatch")

            img = f"images/{split}/{w}/{iid}.png"
            png(root_path / img, im)
            img_sha = sha(root_path / img)
            files[img] = img_sha
            stored_h = stored_w = None
            bg_count = s * s - fg_count
            dx = int(l - cx0)
            dy = int(t - cy0)
    else:
        coords = cx0 = cy0 = cw = ch = stored_h = stored_w = s = t = bot = l = right = dx = dy = None
        img = img_sha = None
        mask_packed_bytes = None
        mask_h = mask_w = None
        mask_enc_ver = "packbits_v1"
        mask_bit_ord = "big"
        fg_count = 0
        bg_count = 0
        mask_sha = None

    ids = [a["id"] for a in parts]
    accepted = [a["id"] for a in parts if a["keep"]]
    rejected = {a["id"]: a["reason"] for a in parts if not a["keep"]}
    area = int(parts[0]["area"]) if parts else 0
    trunc = bool(b["truncated"]) or bool(e[[0, -1]].any() or e[:, [0, -1]].any())
    if trunc:
        flags.append("TRUNCATED")

    raw_area = int(raw.sum())
    filtered_area = int(f.sum())
    expanded_area = int(e.sum())
    qc_status = "REJECTED" if not e.any() else ("FLAGGED_FOR_REVIEW" if flags else "PASS")
    disposition = qc_status

    class_id, class_name = classes[w]
    meta = {
        "instance_id": iid,
        "source_image_id": sid,
        "source_split": split,
        "source_image_sha256": source["sha"],
        "source_image_dhash": source["dhash"],
        "wnid": w,
        "class_id": int(class_id),
        "class_name": str(class_name),
        "box_idx": int(b["idx"]),
        "num_target_boxes_in_image": len(peers) + 1,
        "original_bbox_xyxy": [int(v) for v in b["raw"]],
        "corrected_bbox_xyxy": box,
        "bbox_dim_corrected": bool(b["corrected"]),
        "exif_orientation_corrected": bool(source["corrected"]),
        "orig_width": int(width),
        "orig_height": int(h),
        "crop_bbox_xyxy": [int(v) for v in coords] if coords is not None else None,
        "raw_mask_area_px": raw_area,
        "component_filtered_mask_area_px": filtered_area,
        "expanded_mask_area_px": expanded_area,
        "hq_sam2_pred_iou": float(score),
        "hq_sam2_stability_score": float(stability),
        "connectivity_convention": "1px_8_connected",
        "connected_component_count": len(ids),
        "reference_component_id": ids[0] if ids else None,
        "largest_component_area_px": area,
        "largest_component_fraction": float(area / max(1, raw_area)),
        "secondary_component_ids": ids[1:],
        "component_similarity_scores": {} if strategy == "C0" else {a["id"]: float(a["score"]) for a in parts[1:]},
        "similarity_threshold": None if strategy == "C0" else (0.3 if vectors else None),
        "accepted_component_ids": accepted,
        "rejected_component_ids": [] if strategy == "C0" else list(rejected),
        "component_rejection_reasons": {} if strategy == "C0" else rejected,
        "component_filtering_strategy": strategy,
        "feature_extractor_architecture": "none" if strategy == "C0" else ARCH,
        "feature_extractor_checkpoint": "none" if strategy == "C0" else f"{DINO}:{HASH[DINO]}",
        "boundary_expansion_strategy": "D_adapt",
        "boundary_expansion_radius_px": int(radius),
        "additional_retained_px": expanded_area - filtered_area,
        "pixels_extending_outside_bbox": expanded_area - int(e[region(box)].sum()),
        "is_occluded": len(accepted) > 1,
        "is_truncated": trunc,
        "is_duplicate_candidate": False,
        "duplicate_peer_instance_ids": [],
        "source_near_duplicate_flag": False,
        "jpeg_decode_warning": bool(source["warning"]),
        "qc_status": qc_status,
        "qc_flags": sorted(set(flags)),
        "segmentation_model": "hq_sam2",
        "segmentation_checkpoint": SAM,
        "segmentation_checkpoint_sha256": HASH[SAM],
        "crop_x0": cx0,
        "crop_y0": cy0,
        "crop_w": cw,
        "crop_h": ch,
        "canvas_size": s,
        "pad_top": t,
        "pad_bottom": bot,
        "pad_left": l,
        "pad_right": right,
        "dx": dx,
        "dy": dy,
        "final_image_path": img,
        "final_image_sha256": img_sha,
        "background_pixel_count": int(bg_count),
        "mask_packed": None,
        "mask_height": mask_h,
        "mask_width": mask_w,
        "mask_encoding_version": mask_enc_ver,
        "mask_bit_order": mask_bit_ord,
        "foreground_pixel_count": int(fg_count),
        "mask_packed_sha256": mask_sha,
        "disposition": disposition,
        "schema_version": sv,
        "preprocessing_version": pv,
        "run_id": str(run_id),
        "bbox_image_path": source.get("image", ""),
        "bbox_annotation_path": source.get("xml", ""),
        "source_xml_sha256": source.get("xml_sha", ""),
        "xml_ordinal": b.get("ordinal", b["idx"]),
        "active_membership": bool(e.any()),
        "extraction_failure_reason": None if e.any() else "EMPTY_MASK",
    }
    if sv == "1.3.0":
        meta["storage_layout"] = "native_tight_rect_v1"
        meta["stored_height"] = stored_h
        meta["stored_width"] = stored_w

    before_geom = tuple(int(v) for v in geometry(f))
    after_geom = tuple(int(v) for v in geometry(e))
    result: dict[str, Any] = {
        "meta": meta,
        "parts": parts,
        "files": files,
        "before": before_geom,
        "after": after_geom,
        "peer_gt": None,
    }
    verify(root_path, result, mask_packed_bytes)
    return result, mask_packed_bytes


def review(
    rows: Sequence[tuple[dict[str, Any], bytes | None]],
    near: bool,
    quarantine: bool,
) -> list[list[Any]]:
    """Run within-image duplicate and QC review using in-memory reconstructed native masks."""
    native_masks: list[np.ndarray | None] = []
    for rec, mask_packed in rows:
        m = rec["meta"]
        if int(m["expanded_mask_area_px"]) > 0:
            if mask_packed is None:
                raise ValueError(f"Missing mask_packed for non-empty instance {m['instance_id']}")
            cm = unpack_mask(
                mask_packed,
                int(m["mask_height"]),
                int(m["mask_width"]),
                expected_sha256=m["mask_packed_sha256"],
                expected_fg_count=int(m["foreground_pixel_count"]),
                bit_order=m["mask_bit_order"],
                encoding_version=m["mask_encoding_version"],
            )
            native_masks.append(
                reconstruct_native_mask(
                    cm,
                    int(m["orig_height"]),
                    int(m["orig_width"]),
                    int(m["crop_y0"]),
                    int(m["crop_x0"]),
                    int(m["crop_h"]),
                    int(m["crop_w"]),
                    m.get("pad_top"),
                    m.get("pad_left"),
                )
            )
        else:
            native_masks.append(None)

    duplicates: set[str] = set()
    pairs: list[list[Any]] = []
    for i, (a, _) in enumerate(rows):
        m = a["meta"]
        p = native_masks[i]
        for j in range(i):
            b, _ = rows[j]
            n = b["meta"]
            q = native_masks[j]
            x, y, u, v = m["corrected_bbox_xyxy"]
            X, Y, U, V = n["corrected_bbox_xyxy"]
            inter = max(0, min(u, U) - max(x, X)) * max(0, min(v, V) - max(y, Y))
            aa, ab = (u - x) * (v - y), (U - X) * (V - Y)
            iou, containment = inter / (aa + ab - inter), inter / min(aa, ab)
            if iou >= 0.05:
                m["is_occluded"] = n["is_occluded"] = True
            if p is None or q is None:
                mi = 0.0
                same = False
            else:
                mi = float((p & q).sum() / max(1, (p | q).sum()))
                same = (
                    m["wnid"] == n["wnid"]
                    and m["original_bbox_xyxy"] == n["original_bbox_xyxy"]
                    and iou == 1
                    and mi == 1
                )
            if iou >= 0.5 or containment >= 0.9 or mi >= 0.7:
                if same:
                    duplicates.add(m["instance_id"])
                pairs.append(
                    [
                        m["instance_id"],
                        n["instance_id"],
                        float(iou),
                        float(containment),
                        mi,
                        "confirmed" if same else "unresolved",
                    ]
                )
                for r, other in ((m, n), (n, m)):
                    if other["instance_id"] not in r["duplicate_peer_instance_ids"]:
                        r["duplicate_peer_instance_ids"].append(other["instance_id"])
                    r["is_duplicate_candidate"] = True

    for a, _ in rows:
        m = a["meta"]
        m["source_near_duplicate_flag"] = bool(near)
        for condition, flag in (
            (near, "SOURCE_DUPLICATE_CANDIDATE"),
            (m["is_occluded"], "POSSIBLE_OCCLUSION"),
            (m["is_duplicate_candidate"], "DUPLICATE_BOX"),
            (quarantine, "QUARANTINE"),
        ):
            if condition and flag not in m["qc_flags"]:
                m["qc_flags"].append(flag)
        if int(m["expanded_mask_area_px"]) > 0:
            if m["qc_flags"]:
                m["qc_status"] = "FLAGGED_FOR_REVIEW"
            m["disposition"] = (
                "duplicate"
                if m["instance_id"] in duplicates
                else "quarantine"
                if quarantine
                else m["qc_status"]
            )
        else:
            m["qc_status"] = "REJECTED"
            m["disposition"] = "REJECTED"
        m["active_membership"] = m["disposition"] in ("PASS", "FLAGGED_FOR_REVIEW")
    return pairs


def diagnose_instance(
    models: Any,
    source_rgb: np.ndarray,
    source_row: dict[str, Any],
    box: dict[str, Any],
    classes: dict[str, list[Any]],
    out_dir: Path | str,
    *,
    run_id: str = "",
    schema_version: str = "1.3.0",
    preprocessing_version: str | None = None,
    filtering_strategy: str = "C0",
) -> Path:
    """Regenerate intermediate masks, foregrounds, component metadata, and (under C2) embeddings for a single instance."""
    sv = str(schema_version)
    if sv not in ("1.3.0", "1.2.0"):
        raise ValueError(f"Unsupported schema_version: {schema_version!r}")
    strategy, pv = _resolve_strategy_and_pv(filtering_strategy, preprocessing_version)
    if strategy == "C0":
        assert getattr(models, "net", None) is None, "DINOv2 model must be None under C0"
        if getattr(models, "filtering_strategy", "C0") != "C0":
            raise ValueError(f"Models filtering_strategy={models.filtering_strategy!r} incompatible with C0")

    sid = source_row["source_image_id"]
    split = source_row.get("split", source_row.get("source_split"))
    w = source_row["wnid"]
    iid = box["instance_id"]
    xy = [int(v) for v in box["xy"]]
    peers = [a["xy"] for a in source_row["boxes"] if a != box]

    raw, score, stability = models.predict(xy)
    h, width = source_rgb.shape[:2]
    if raw.shape != (h, width) or not np.isfinite([score, stability]).all():
        raise ValueError("Invalid SAM output")
    raw = np.asarray(raw, dtype=bool)

    flags: list[str] = []
    if score < 0.70:
        flags.append("LOW_PRED_IOU")
    if source_row.get("warning"):
        flags.append("CORRUPT_JPEG_DECODE")

    f, parts, vectors = filter_mask(
        source_rgb,
        raw,
        xy,
        peers,
        iid,
        None if strategy == "C0" else models.features,
        flags,
        filtering_strategy=strategy,
    )
    f = np.asarray(f, dtype=bool)
    if (f & ~raw).any():
        raise ValueError("Filtered pixels outside raw mask")
    if strategy == "C0":
        if not np.array_equal(f, raw):
            raise ValueError("C0 requires component-filtered mask to equal raw mask")
        rejected_mask = np.zeros_like(raw, dtype=bool)
    else:
        rejected_mask = raw & ~f

    e, radius = expand(f, rejected_mask)
    e = np.asarray(e, dtype=bool)
    if (e & rejected_mask).any() or (f & ~e).any():
        raise ValueError("Expansion invariant failure")

    inst_dir = Path(out_dir) / iid
    inst_dir.mkdir(parents=True, exist_ok=True)

    for name, m in (("raw", raw), ("component_filtered", f), ("boundary_expanded", e)):
        png(inst_dir / "masks" / f"{name}.png", m)
        if m.any():
            _, rgba = crop(source_rgb, m)
            png(inst_dir / "foregrounds" / f"{name}.png", rgba)
    if strategy == "C0":
        with Image.open(inst_dir / "masks" / "raw.png") as raw_im, Image.open(inst_dir / "masks" / "component_filtered.png") as filt_im:
            if not np.array_equal(np.asarray(raw_im), np.asarray(filt_im)):
                raise ValueError("C0 raw.png and component_filtered.png pixel mismatch")

    if e.any():
        if sv == "1.3.0":
            ys, xs = np.where(e)
            cy0, cy1 = int(ys.min()), int(ys.max()) + 1
            cx0, cx1 = int(xs.min()), int(xs.max()) + 1
            coords = [cx0, cy0, cx1, cy1]
            crop_mask = e[cy0:cy1, cx0:cx1].copy()
            crop_rgb = source_rgb[cy0:cy1, cx0:cx1].copy()
            crop_rgb[~crop_mask] = 0
            png(inst_dir / "masks" / "final_mask.png", crop_mask)
            png(inst_dir / "final_rgb.png", crop_rgb)
        else:
            coords, rgba = crop(source_rgb, e)
            im, centred_mask, _ = centre(rgba)
            png(inst_dir / "masks" / "centred.png", centred_mask)
            png(inst_dir / "final_rgb.png", im)
    else:
        coords = None

    with atomic(inst_dir / "components" / "components.csv") as stream:
        text = io.TextIOWrapper(stream, encoding="utf8", newline="")
        writer = csv.writer(text)
        writer.writerow(["instance", "id", "label", "area", "inside", "box", "centroid", "peer", "distance", "score", "keep", "reason"])
        for part in parts:
            writer.writerow([iid, *part.values()])
        text.flush()
        text.detach()

    if vectors and strategy != "C0":
        with atomic(inst_dir / "components" / "embeddings.npz") as stream:
            np.savez_compressed(stream, **vectors)

    class_id, class_name = classes[w]
    summary = {
        "schema_version": sv,
        "preprocessing_version": pv,
        "component_filtering_strategy": strategy,
        "boundary_expansion_strategy": "D_adapt",
        "feature_extractor_architecture": "none" if strategy == "C0" else ARCH,
        "feature_extractor_checkpoint": "none" if strategy == "C0" else f"{DINO}:{HASH[DINO]}",
        "zero_dinov2": strategy == "C0",
        "run_id": str(run_id or "diagnostic"),
        "instance_id": iid,
        "source_image_id": sid,
        "source_split": split,
        "wnid": w,
        "class_id": int(class_id),
        "class_name": str(class_name),
        "empty_mask": not bool(e.any()),
        "crop_bbox_xyxy": [int(v) for v in coords] if coords is not None else None,
        "raw_mask_area_px": int(raw.sum()),
        "component_filtered_mask_area_px": int(f.sum()),
        "expanded_mask_area_px": int(e.sum()),
        "boundary_expansion_radius_px": int(radius),
        "hq_sam2_pred_iou": float(score),
        "hq_sam2_stability_score": float(stability),
        "connected_component_count": len(parts),
        "accepted_component_ids": [a["id"] for a in parts if a["keep"]],
        "rejected_component_ids": [a["id"] for a in parts if not a["keep"]],
        "qc_flags": sorted(set(flags)),
        "reproducibility_caveat": (
            "Diagnostic regeneration depends on matching checkpoints, decoding, and runtime environment; "
            "bit-exact regeneration across different hardware or runtime environments is not guaranteed."
        ),
    }
    if sv == "1.3.0":
        summary["storage_layout"] = "native_tight_rect_v1"
        summary["stored_height"] = int(coords[3] - coords[1]) if coords is not None else None
        summary["stored_width"] = int(coords[2] - coords[0]) if coords is not None else None
    write(inst_dir / "diagnostic_summary.json", json.dumps(summary, indent=2).encode("utf8"))
    return inst_dir
