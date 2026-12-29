"""Real-data geometry analysis, foreground/canvas separation, and class-wise dispersion.

Supports both:
1. Full ``ImageNet-BBox`` + ``ImageNet-Instance-Foreground`` Parquet manifests
   (including ``C:/OSR-Training/acquisition/smoke-v1.2``), separating tight foreground
   rectangles ``(crop_h, crop_w)``, stored square canvases ``(canvas_size, canvas_size)``,
   genuine foreground pixel counts, internal non-object background, and external
   padding on square or bucketed canvases.
2. Verified external audit SQLite + localization XML archives
   (``C:/OSR-Training/acquisition/inventory/dataset-audit/`` + CLS-LOC XMLs + devkit),
   reporting ``train`` and ``validation`` strictly separately.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sqlite3
import tarfile
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.io import loadmat

from ablation import fit as fit_aspect_dims
from source_geometry import project as project_box
from storage import unpack_mask

PERCENTILES: tuple[int, ...] = (5, 25, 50, 75, 95, 99)
_TRAIN_STEM_RE = re.compile(r"(n[0-9]{8})_[0-9]+")
_VAL_STEM_RE = re.compile(r"ILSVRC2012_val_([0-9]{8})")
_ELIGIBLE_DISPOSITIONS = {"PASS", "FLAGGED_FOR_REVIEW"}


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    import os
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def write_parquet_atomic(table: pa.Table, path: Path | str, *, compression: str = "zstd") -> Path:
    """Write a PyArrow table atomically with Zstandard compression."""
    import os
    import tempfile

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out.parent, prefix=out.name + ".", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            pq.write_table(table, handle, compression=compression)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return out


def summarize_array(values: np.ndarray | Sequence[float]) -> dict[str, float | int]:
    """Compute exact distribution summary statistics for a non-empty 1D numeric array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("summarize_array requires a non-empty 1D numeric sequence")
    if not np.isfinite(arr).all():
        raise ValueError("summarize_array encountered non-finite values")
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    pcts = np.percentile(arr, PERCENTILES)
    p5, p25, p50, p75, p95, p99 = (float(v) for v in pcts)
    iqr = float(p75 - p25)
    cv = float(std / abs(mean)) if mean != 0.0 else 0.0
    return {
        "count": int(arr.size),
        "mean": mean,
        "std": std,
        "median": p50,
        "iqr": iqr,
        "cv": cv,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p5": p5,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p95": p95,
        "p99": p99,
    }


def square_padding_fractions(
    heights: np.ndarray,
    widths: np.ndarray,
    *,
    target_square: int | None = None,
) -> np.ndarray:
    """Compute per-sample external square padding fraction ``1 - (h' * w') / S^2``.

    When ``target_square is None``, computes native square-canvas padding with
    ``S = max(h, w)``. When ``target_square`` is a positive int ``S``, computes
    exact aspect-preserving rounded fit onto ``(S, S)``.
    """
    h = np.asarray(heights, dtype=np.float64)
    w = np.asarray(widths, dtype=np.float64)
    if h.shape != w.shape or h.ndim != 1 or h.size == 0:
        raise ValueError("heights and widths must be matching non-empty 1D arrays")
    if (h <= 0).any() or (w <= 0).any() or not np.isfinite(h).all() or not np.isfinite(w).all():
        raise ValueError("heights and widths must be positive and finite")
    if target_square is None:
        s = np.maximum(h, w)
        return 1.0 - (h * w) / (s * s)
    if isinstance(target_square, bool) or not isinstance(target_square, int) or target_square < 1:
        raise ValueError(f"target_square must be a positive int, got {target_square!r}")
    s_f = float(target_square)
    scale = np.minimum(s_f / h, s_f / w)
    new_h = np.clip(np.rint(h * scale), 1.0, s_f)
    new_w = np.clip(np.rint(w * scale), 1.0, s_f)
    return 1.0 - (new_h * new_w) / (s_f * s_f)


def load_devkit_classes(devkit_dir: Path | str) -> tuple[dict[int, dict[str, str]], dict[str, str], list[str]]:
    """Load official 1,000 leaf WNIDs, class names, and 50,000 ordered validation WNIDs."""
    dev = Path(devkit_dir)
    meta_path = dev / "meta.mat"
    gt_path = dev / "ILSVRC2012_validation_ground_truth.txt"
    if not meta_path.is_file() or not gt_path.is_file():
        raise FileNotFoundError(f"Missing devkit files under {dev}")
    synsets = loadmat(meta_path, squeeze_me=True, struct_as_record=False)["synsets"]
    id_to_info: dict[int, dict[str, str]] = {}
    wnid_to_name: dict[str, str] = {}
    for s in synsets:
        if int(s.num_children) == 0:
            cid = int(s.ILSVRC2012_ID)
            wnid = str(s.WNID).strip()
            words = str(s.words).strip()
            id_to_info[cid] = {"wnid": wnid, "class_name": words}
            wnid_to_name[wnid] = words
    if len(id_to_info) != 1000 or set(id_to_info) != set(range(1, 1001)) or len(wnid_to_name) != 1000:
        raise ValueError("Devkit synset mapping is incomplete or invalid")
    val_labels = [
        id_to_info[int(line.strip())]["wnid"]
        for line in gt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(val_labels) != 50000:
        raise ValueError(f"Expected 50,000 validation labels, got {len(val_labels)}")
    return id_to_info, wnid_to_name, val_labels


def _resolve_audit_sqlite(audit_dir: Path, split: str, expected_rows: int | None) -> Path:
    prefix = "train-" if split == "train" else "validation-"
    candidates = sorted(audit_dir.glob(f"{prefix}*.sqlite"))
    if not candidates:
        raise FileNotFoundError(f"No {split} SQLite audit file found in {audit_dir}")
    best_path: Path | None = None
    best_count = -1
    for cand in candidates:
        con = sqlite3.connect(f"file:{cand}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT COUNT(*) FROM images").fetchone()
            cnt = int(row[0]) if row else 0
        finally:
            con.close()
        if expected_rows is not None and cnt == expected_rows:
            return cand
        if cnt > best_count:
            best_count = cnt
            best_path = cand
    if expected_rows is not None:
        raise ValueError(
            f"No {split} audit SQLite in {audit_dir} has expected {expected_rows} rows "
            f"(largest found: {best_path} with {best_count} rows)"
        )
    assert best_path is not None
    return best_path


def _extract_split_audit_geometry(
    split: str,
    sqlite_path: Path,
    xml_archive: Path,
    class_set: set[str],
    val_labels: Sequence[str] | None,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    try:
        img_map: dict[str, tuple[str, int, int, int]] = {}
        for stem, wnid, w, h, o in con.execute("SELECT stem, wnid, width, height, orientation FROM images"):
            if w is not None and h is not None and o is not None:
                img_map[stem] = (wnid, int(w), int(h), int(o))
    finally:
        con.close()

    src_id: list[str] = []
    src_wnid: list[str] = []
    src_h: list[int] = []
    src_w: list[int] = []
    src_raw_h: list[int] = []
    src_raw_w: list[int] = []
    src_orient: list[int] = []
    src_num_boxes: list[int] = []

    box_inst: list[str] = []
    box_sid: list[str] = []
    box_wnid: list[str] = []
    box_idx: list[int] = []
    box_h: list[int] = []
    box_w: list[int] = []
    box_src_h: list[int] = []
    box_src_w: list[int] = []
    box_x1: list[int] = []
    box_y1: list[int] = []
    box_x2: list[int] = []
    box_y2: list[int] = []
    box_dim_corr: list[bool] = []
    box_trunc: list[bool] = []

    counts: Counter[str] = Counter()
    seen_stems: set[str] = set()

    tar_mode = "r|gz" if str(xml_archive).lower().endswith((".gz", ".tgz")) else "r|*"
    with tarfile.open(xml_archive, tar_mode) as tar:
        for member in tar:
            if not member.isfile():
                continue
            posix = PurePosixPath(member.name.replace("\\", "/"))
            if posix.is_absolute() or ".." in posix.parts or ":" in member.name:
                raise ValueError(f"Unsafe tar path: {member.name!r}")
            if posix.suffix.lower() != ".xml":
                continue
            stem = posix.stem
            counts["annotation_files"] += 1
            if stem in seen_stems:
                raise ValueError(f"Duplicate XML stem: {stem}")
            seen_stems.add(stem)

            if split == "train":
                match = _TRAIN_STEM_RE.fullmatch(stem)
                wnid = match[1] if match else None
                if wnid not in class_set or len(posix.parts) < 2 or posix.parent.name != wnid:
                    counts["invalid_annotations"] += 1
                    continue
            else:
                match = _VAL_STEM_RE.fullmatch(stem)
                if val_labels is None or not match or not 1 <= int(match[1]) <= len(val_labels):
                    counts["invalid_annotations"] += 1
                    continue
                wnid = val_labels[int(match[1]) - 1]

            stream = tar.extractfile(member)
            if stream is None:
                counts["invalid_annotations"] += 1
                continue
            with stream:
                xml_bytes = stream.read()
            try:
                root = ET.fromstring(xml_bytes)
                if root.tag != "annotation":
                    raise ValueError("INVALID_XML_ROOT")
                if PurePosixPath(root.findtext("filename", "").strip()).stem != stem:
                    raise ValueError("XML_ID_MISMATCH")
                dims = tuple(int(root.findtext("size/" + k, "")) for k in ("width", "height"))
                if min(dims) <= 0:
                    raise ValueError("INVALID_XML_DIMENSIONS")
            except (ET.ParseError, ValueError):
                counts["invalid_annotations"] += 1
                continue

            counts["structurally_valid_annotations"] += 1
            img_info = img_map.get(stem)
            if img_info is None:
                counts["orphaned_or_unreadable"] += 1
                continue
            _img_wnid, raw_w, raw_h, orient = img_info
            # EXIF orientations >= 5 transpose width and height in ImageOps.exif_transpose
            transposed_w, transposed_h = (raw_h, raw_w) if orient >= 5 else (raw_w, raw_h)
            dim_corr = dims != (raw_w, raw_h)

            valid_boxes_for_img: list[tuple[int, int, int, int, bool]] = []
            cand_count = 0
            for obj in root.findall("object"):
                counts["objects"] += 1
                obj_wnid = obj.findtext("name")
                if obj_wnid not in class_set or obj_wnid != wnid:
                    counts["mismatched_or_invalid_object_wnid"] += 1
                    continue
                try:
                    raw_box = [int(obj.findtext("bndbox/" + k, "")) for k in ("xmin", "ymin", "xmax", "ymax")]
                except (ValueError, TypeError):
                    counts["invalid_raw_box"] += 1
                    continue
                if raw_box[2] <= raw_box[0] or raw_box[3] <= raw_box[1]:
                    counts["nonpositive_box"] += 1
                    continue
                cand_count += 1
                try:
                    corr = project_box(raw_box, (raw_w, raw_h), dims, orient)
                except ValueError:
                    counts["invalid_projected_boxes"] += 1
                    continue
                trunc = (obj.findtext("truncated") or "").strip() == "1"
                valid_boxes_for_img.append((corr[0], corr[1], corr[2], corr[3], trunc))

            if cand_count:
                counts["candidate_images"] += 1
                counts["candidate_boxes"] += cand_count
            else:
                counts["annotations_without_target_box"] += 1

            if valid_boxes_for_img:
                counts["policy_eligible_images"] += 1
                counts["policy_eligible_boxes"] += len(valid_boxes_for_img)
                src_id.append(stem)
                src_wnid.append(wnid)
                src_h.append(transposed_h)
                src_w.append(transposed_w)
                src_raw_h.append(raw_h)
                src_raw_w.append(raw_w)
                src_orient.append(orient)
                src_num_boxes.append(len(valid_boxes_for_img))

                for b_idx, (x1, y1, x2, y2, trunc) in enumerate(valid_boxes_for_img):
                    bw = x2 - x1
                    bh = y2 - y1
                    box_inst.append(f"{stem}__box_{b_idx:02d}")
                    box_sid.append(stem)
                    box_wnid.append(wnid)
                    box_idx.append(b_idx)
                    box_h.append(bh)
                    box_w.append(bw)
                    box_src_h.append(transposed_h)
                    box_src_w.append(transposed_w)
                    box_x1.append(x1)
                    box_y1.append(y1)
                    box_x2.append(x2)
                    box_y2.append(y2)
                    box_dim_corr.append(dim_corr)
                    box_trunc.append(trunc)

    sources_table = pa.table(
        {
            "source_image_id": pa.array(src_id, type=pa.string()),
            "wnid": pa.array(src_wnid, type=pa.string()),
            "split": pa.array([split] * len(src_id), type=pa.string()),
            "height": pa.array(src_h, type=pa.int32()),
            "width": pa.array(src_w, type=pa.int32()),
            "raw_height": pa.array(src_raw_h, type=pa.int32()),
            "raw_width": pa.array(src_raw_w, type=pa.int32()),
            "orientation": pa.array(src_orient, type=pa.int32()),
            "num_boxes": pa.array(src_num_boxes, type=pa.int32()),
        }
    )
    boxes_table = pa.table(
        {
            "instance_id": pa.array(box_inst, type=pa.string()),
            "source_image_id": pa.array(box_sid, type=pa.string()),
            "wnid": pa.array(box_wnid, type=pa.string()),
            "split": pa.array([split] * len(box_inst), type=pa.string()),
            "box_idx": pa.array(box_idx, type=pa.int32()),
            "height": pa.array(box_h, type=pa.int32()),
            "width": pa.array(box_w, type=pa.int32()),
            "source_height": pa.array(box_src_h, type=pa.int32()),
            "source_width": pa.array(box_src_w, type=pa.int32()),
            "x1": pa.array(box_x1, type=pa.int32()),
            "y1": pa.array(box_y1, type=pa.int32()),
            "x2": pa.array(box_x2, type=pa.int32()),
            "y2": pa.array(box_y2, type=pa.int32()),
            "xml_dim_corrected": pa.array(box_dim_corr, type=pa.bool_()),
            "truncated": pa.array(box_trunc, type=pa.bool_()),
        }
    )
    return sources_table, boxes_table, {
        "split": split,
        "sqlite_path": str(sqlite_path),
        "xml_archive": str(xml_archive),
        "decoded_images_in_sqlite": len(img_map),
        "counts": dict(counts),
    }


def load_audit_geometry(
    audit_dir: Path | str = "C:/OSR-Training/acquisition/inventory/dataset-audit",
    devkit_dir: Path | str = "C:/OSR-Training/acquisition/devkit/data",
    train_xml: Path | str = "C:/OSR-Training/acquisition/downloads/completed/ILSVRC2012_bbox_train_v2.tar.gz",
    val_xml: Path | str = "C:/OSR-Training/acquisition/external/ILSVRC2012_bbox_val_v3.tgz",
    *,
    split: str = "both",
    verify_expected_counts: bool = True,
) -> dict[str, Any]:
    """Read-only loader joining verified audit SQLite image dims with corrected XML boxes."""
    if split not in {"train", "validation", "both"}:
        raise ValueError(f"Unsupported split: {split!r}")
    audit_path = Path(audit_dir)
    _, wnid_to_name, val_labels = load_devkit_classes(devkit_dir)
    class_set = set(wnid_to_name.keys())
    out: dict[str, Any] = {"wnid_to_name": wnid_to_name, "splits": {}}

    if split in {"train", "both"}:
        tr_sql = _resolve_audit_sqlite(audit_path, "train", 1281167 if verify_expected_counts else None)
        s_tbl, b_tbl, recon = _extract_split_audit_geometry(
            "train", tr_sql, Path(train_xml), class_set, None
        )
        if verify_expected_counts:
            if s_tbl.num_rows != 523115 or b_tbl.num_rows != 592214:
                raise ValueError(
                    f"Train audit reconciliation mismatch: sources={s_tbl.num_rows} (exp 523115), "
                    f"boxes={b_tbl.num_rows} (exp 592214)"
                )
        out["splits"]["train"] = {"sources": s_tbl, "boxes": b_tbl, "reconciliation": recon}

    if split in {"validation", "both"}:
        va_sql = _resolve_audit_sqlite(audit_path, "validation", 50000 if verify_expected_counts else None)
        s_tbl, b_tbl, recon = _extract_split_audit_geometry(
            "validation", va_sql, Path(val_xml), class_set, val_labels
        )
        if verify_expected_counts:
            if s_tbl.num_rows != 49921 or b_tbl.num_rows != 80364:
                raise ValueError(
                    f"Validation audit reconciliation mismatch: sources={s_tbl.num_rows} (exp 49921), "
                    f"boxes={b_tbl.num_rows} (exp 80364)"
                )
        out["splits"]["validation"] = {"sources": s_tbl, "boxes": b_tbl, "reconciliation": recon}

    return out


def load_foreground_parquet_geometry(
    metadata_parquet: Path | str,
    *,
    split_filter: str | None = None,
    eligible_only: bool = True,
    verify_masks: bool = False,
) -> tuple[pa.Table, dict[str, Any]]:
    """Load ``ImageNet-Instance-Foreground`` Parquet and separate foreground/padding geometry.

    Supports schema ``1.3.0`` (``native_tight_rect_v1``) and legacy schema ``1.2.0``
    ``metadata.parquet`` tables.
    """
    path = Path(metadata_parquet)
    if not path.is_file():
        raise FileNotFoundError(f"Missing foreground metadata parquet: {path}")

    base_cols = [
        "instance_id",
        "source_image_id",
        "source_split",
        "wnid",
        "class_name",
        "box_idx",
        "orig_width",
        "orig_height",
        "corrected_bbox_xyxy",
        "crop_bbox_xyxy",
        "crop_w",
        "crop_h",
        "foreground_pixel_count",
        "background_pixel_count",
        "disposition",
        "active_membership",
    ]
    optional_cols = [
        "canvas_size",
        "pad_top",
        "pad_bottom",
        "pad_left",
        "pad_right",
        "schema_version",
        "storage_layout",
        "stored_height",
        "stored_width",
    ]
    mask_cols = [
        "mask_packed",
        "mask_height",
        "mask_width",
        "mask_encoding_version",
        "mask_bit_order",
        "mask_packed_sha256",
    ]
    rows: list[dict[str, Any]] = []
    total_rows = 0
    skipped_empty_mask = 0
    skipped_split = 0
    skipped_disposition = 0
    masks_verified = 0

    with pq.ParquetFile(path) as pf:
        available = set(pf.schema_arrow.names)
        missing_base = sorted(set(base_cols) - available)
        if missing_base:
            raise ValueError(f"Foreground metadata missing required columns: {missing_base}")
        if "canvas_size" not in available and "storage_layout" not in available:
            raise ValueError("Foreground metadata missing required columns: ['canvas_size' or 'storage_layout']")
        read_cols = [*base_cols, *(col for col in optional_cols if col in available)]
        if verify_masks:
            missing_mask = sorted(set(mask_cols) - available)
            if missing_mask:
                raise ValueError(f"Mask verification requires columns: {missing_mask}")
            read_cols.extend(mask_cols)

        for batch in pf.iter_batches(columns=read_cols, batch_size=8192):
            total_rows += batch.num_rows
            for rec in batch.to_pylist():
                if split_filter is not None and rec["source_split"] != split_filter:
                    skipped_split += 1
                    continue
                if eligible_only and (
                    rec["disposition"] not in _ELIGIBLE_DISPOSITIONS or not bool(rec["active_membership"])
                ):
                    skipped_disposition += 1
                    continue

                layout = rec.get("storage_layout")
                schema_ver = rec.get("schema_version")
                if layout is not None and layout != "native_tight_rect_v1":
                    raise ValueError(f"Unsupported storage_layout for {rec['instance_id']}: {layout!r}")
                if schema_ver == "1.3.0" and "storage_layout" in available and layout != "native_tight_rect_v1":
                    raise ValueError(
                        f"Schema 1.3.0 row {rec['instance_id']} has invalid storage_layout={layout!r}"
                    )
                if schema_ver == "1.2.0" and layout == "native_tight_rect_v1":
                    raise ValueError(
                        f"Conflicting schema_version='1.2.0' and storage_layout='native_tight_rect_v1' for {rec['instance_id']}"
                    )

                cw = rec["crop_w"]
                ch = rec["crop_h"]
                cs_raw = rec.get("canvas_size")
                fg_px = int(rec["foreground_pixel_count"])
                is_v13 = (layout == "native_tight_rect_v1") or (schema_ver == "1.3.0")

                if is_v13:
                    if cw is None or ch is None or cw <= 0 or ch <= 0 or fg_px <= 0:
                        skipped_empty_mask += 1
                        continue
                    cw, ch = int(cw), int(ch)
                    if any(rec.get(k) is not None for k in ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right")):
                        raise ValueError(
                            f"Unexpected non-null square padding fields for v1.3.0 row {rec['instance_id']}"
                        )
                    if "stored_height" in available and rec.get("stored_height") != ch:
                        raise ValueError(
                            f"stored_height {rec.get('stored_height')} != crop_h {ch} for {rec['instance_id']}"
                        )
                    if "stored_width" in available and rec.get("stored_width") != cw:
                        raise ValueError(
                            f"stored_width {rec.get('stored_width')} != crop_w {cw} for {rec['instance_id']}"
                        )
                    # Counterfactual centered square comparison metrics (not stored on disk in v1.3.0).
                    cs = max(ch, cw)
                    pt = (cs - ch) // 2
                    pb = cs - ch - pt
                    pl = (cs - cw) // 2
                    pr = cs - cw - pl
                else:
                    if cw is None or ch is None or cs_raw is None or cw <= 0 or ch <= 0 or fg_px <= 0:
                        skipped_empty_mask += 1
                        continue
                    cw, ch, cs = int(cw), int(ch), int(cs_raw)
                    if any(rec.get(k) is None for k in ("pad_top", "pad_bottom", "pad_left", "pad_right")):
                        raise ValueError(f"Missing square padding geometry for {rec['instance_id']}")
                    pt = int(rec["pad_top"])
                    pb = int(rec["pad_bottom"])
                    pl = int(rec["pad_left"])
                    pr = int(rec["pad_right"])
                    if pt + ch + pb != cs or pl + cw + pr != cs or cs != max(ch, cw):
                        raise ValueError(
                            f"Inconsistent tight-rectangle padding geometry for {rec['instance_id']}: "
                            f"crop=({ch},{cw}), canvas={cs}, pads=({pt},{pb},{pl},{pr})"
                        )

                orig_w = int(rec["orig_width"])
                orig_h = int(rec["orig_height"])
                tight_rect_area = ch * cw
                square_canvas_area = cs * cs
                internal_bg_px = tight_rect_area - fg_px
                external_pad_px = square_canvas_area - tight_rect_area
                if internal_bg_px < 0 or external_pad_px < 0:
                    raise ValueError(f"Negative background or padding pixels for {rec['instance_id']}")
                expected_bg = (tight_rect_area - fg_px) if is_v13 else (square_canvas_area - fg_px)
                if int(rec["background_pixel_count"]) != expected_bg:
                    raise ValueError(f"background_pixel_count mismatch for {rec['instance_id']}")

                if verify_masks:
                    mask = unpack_mask(
                        rec["mask_packed"],
                        int(rec["mask_height"]),
                        int(rec["mask_width"]),
                        bit_order=str(rec["mask_bit_order"]),
                        encoding_version=str(rec["mask_encoding_version"]),
                        expected_sha256=rec["mask_packed_sha256"],
                        expected_fg_count=fg_px,
                    )
                    if is_v13:
                        if mask.shape != (ch, cw):
                            raise ValueError(
                                f"Mask shape {mask.shape} != ({ch}, {cw}) for {rec['instance_id']}"
                            )
                        tight_mask = mask
                    else:
                        if mask.shape != (cs, cs):
                            raise ValueError(
                                f"Mask shape {mask.shape} != ({cs}, {cs}) for {rec['instance_id']}"
                            )
                        tight_mask = mask[pt : pt + ch, pl : pl + cw]
                        if int(tight_mask.sum()) != fg_px:
                            raise ValueError(
                                f"Foreground pixels leaked into square padding for {rec['instance_id']}"
                            )
                    if not (
                        tight_mask[0, :].any()
                        and tight_mask[-1, :].any()
                        and tight_mask[:, 0].any()
                        and tight_mask[:, -1].any()
                    ):
                        raise ValueError(f"Recovered crop ({ch}, {cw}) is not tight for {rec['instance_id']}")
                    masks_verified += 1

                bx1, by1, bx2, by2 = [int(v) for v in rec["corrected_bbox_xyxy"]]
                box_w = max(1, bx2 - bx1)
                box_h = max(1, by2 - by1)

                rows.append(
                    {
                        "instance_id": rec["instance_id"],
                        "source_image_id": rec["source_image_id"],
                        "split": rec["source_split"],
                        "wnid": rec["wnid"],
                        "class_name": rec["class_name"],
                        "box_idx": int(rec["box_idx"]),
                        "height": ch,
                        "width": cw,
                        "canvas_size": cs,
                        "pad_top": pt,
                        "pad_bottom": pb,
                        "pad_left": pl,
                        "pad_right": pr,
                        "source_height": orig_h,
                        "source_width": orig_w,
                        "xml_box_height": box_h,
                        "xml_box_width": box_w,
                        "foreground_area": fg_px,
                        "tight_rect_area": tight_rect_area,
                        "square_canvas_area": square_canvas_area,
                        "internal_non_object_bg_px": internal_bg_px,
                        "external_square_padding_px": external_pad_px,
                        "external_square_padding_fraction": external_pad_px / square_canvas_area,
                        "total_non_fg_square_fraction": 1.0 - (fg_px / square_canvas_area),
                        "foreground_occupancy_tight_rect": fg_px / tight_rect_area,
                        "foreground_occupancy_square_canvas": fg_px / square_canvas_area,
                        "foreground_occupancy_source": fg_px / (orig_h * orig_w),
                    }
                )

    out_table = pa.Table.from_pylist(rows) if rows else pa.table({})
    summary = {
        "total_rows_in_parquet": total_rows,
        "retained_foreground_rows": len(rows),
        "skipped_split": skipped_split,
        "skipped_disposition_or_inactive": skipped_disposition,
        "skipped_empty_or_rejected_mask": skipped_empty_mask,
        "masks_verified": masks_verified,
    }
    return out_table, summary


def _extract_col_dict(data: pa.Table | Mapping[str, Sequence[Any]]) -> dict[str, np.ndarray]:
    if isinstance(data, pa.Table):
        cols = {}
        for name in data.column_names:
            col = data.column(name)
            if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
                cols[name] = np.asarray(col.to_pylist(), dtype=object)
            else:
                cols[name] = col.to_numpy(zero_copy_only=False)
        return cols
    return {k: np.asarray(v) for k, v in data.items()}


def _build_derived_metrics(
    cols: Mapping[str, np.ndarray],
    *,
    target_square: int = 224,
) -> tuple[dict[str, np.ndarray], bool, bool]:
    h = np.asarray(cols["height"], dtype=np.float64)
    w = np.asarray(cols["width"], dtype=np.float64)
    if h.size == 0 or h.shape != w.shape or (h <= 0).any() or (w <= 0).any():
        raise ValueError("Dataset must contain non-empty positive height and width arrays")

    aspect = w / h
    log_aspect = np.log(aspect)
    area = h * w
    metrics: dict[str, np.ndarray] = {
        "height": h,
        "width": w,
        "aspect_ratio": aspect,
        "log_aspect_ratio": log_aspect,
        "area": area,
        "native_square_padding_fraction": square_padding_fractions(h, w, target_square=None),
        f"square_{target_square}_padding_fraction": square_padding_fractions(h, w, target_square=target_square),
    }

    has_foreground = "foreground_area" in cols
    if has_foreground:
        fg = np.asarray(cols["foreground_area"], dtype=np.float64)
        rect_area = h * w
        sq_area = np.maximum(h, w) ** 2
        internal_bg = rect_area - fg
        external_pad = sq_area - rect_area
        metrics.update(
            {
                "foreground_area": fg,
                "internal_non_object_bg_px": internal_bg,
                "external_square_padding_px": external_pad,
                "foreground_occupancy_tight_rect": fg / rect_area,
                "foreground_occupancy_square_canvas": fg / sq_area,
                "total_non_fg_square_fraction": 1.0 - fg / sq_area,
            }
        )
        if "source_height" in cols and "source_width" in cols:
            sh_fg = np.asarray(cols["source_height"], dtype=np.float64)
            sw_fg = np.asarray(cols["source_width"], dtype=np.float64)
            metrics["foreground_occupancy_source"] = fg / (sh_fg * sw_fg)

    has_source_dims = "source_height" in cols and "source_width" in cols
    if has_source_dims:
        sh = np.asarray(cols["source_height"], dtype=np.float64)
        sw = np.asarray(cols["source_width"], dtype=np.float64)
        src_aspect = sw / sh
        metrics.update(
            {
                "width_ratio": w / sw,
                "height_ratio": h / sh,
                "area_ratio": (h * w) / (sh * sw),
                "aspect_delta": aspect - src_aspect,
                "abs_aspect_delta": np.abs(aspect - src_aspect),
                "log_aspect_delta": log_aspect - np.log(src_aspect),
            }
        )

    return metrics, has_foreground, has_source_dims


def compute_geometry_statistics(
    data: pa.Table | Mapping[str, Sequence[Any]],
    *,
    class_names: Mapping[str, str] | None = None,
    target_square: int = 224,
) -> dict[str, Any]:
    """Compute overall and per-class (1,000 WNID) geometry statistics in O(N log N)."""
    cols = _extract_col_dict(data)
    wnids = np.asarray(cols["wnid"], dtype=object)
    if wnids.size == 0:
        raise ValueError("Cannot compute geometry statistics on empty dataset")

    metrics, has_foreground, has_source_dims = _build_derived_metrics(cols, target_square=target_square)
    overall = {name: summarize_array(arr) for name, arr in metrics.items()}

    unique_wnids, inverse = np.unique(wnids, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse)
    starts = np.empty(len(unique_wnids), dtype=np.int64)
    starts[0] = 0
    if len(unique_wnids) > 1:
        np.cumsum(counts[:-1], out=starts[1:])

    has_source_id = "source_image_id" in cols
    source_ids = np.asarray(cols["source_image_id"], dtype=object) if has_source_id else None

    sorted_metrics = {name: arr[order] for name, arr in metrics.items()}
    sorted_sids = source_ids[order] if source_ids is not None else None

    per_class: list[dict[str, Any]] = []
    for idx, wnid in enumerate(unique_wnids.tolist()):
        s = int(starts[idx])
        e = s + int(counts[idx])
        row: dict[str, Any] = {
            "wnid": wnid,
            "class_name": (class_names.get(wnid, "") if class_names else ""),
            "count": int(counts[idx]),
        }
        if sorted_sids is not None:
            row["source_count"] = int(len(set(sorted_sids[s:e].tolist())))
        for name, sorted_arr in sorted_metrics.items():
            stats = summarize_array(sorted_arr[s:e])
            for stat_key, stat_val in stats.items():
                if stat_key != "count":
                    row[f"{name}_{stat_key}"] = stat_val
        per_class.append(row)

    return {
        "total_samples": int(wnids.size),
        "num_classes": int(len(unique_wnids)),
        "has_foreground_metrics": has_foreground,
        "has_source_comparison": has_source_dims,
        "target_square": target_square,
        "overall": overall,
        "per_class": per_class,
    }


def _snap_dimension_to_grid(
    aspect: float,
    target_area: int,
    alignment: int,
    min_side: int,
    max_side: int,
    area_tolerance: float,
) -> tuple[int, int]:
    low = math.ceil(min_side / alignment)
    high = max_side // alignment
    if high < low:
        raise ValueError("Empty feasible side range")
    candidates = [
        (h, w)
        for h in range(low * alignment, high * alignment + 1, alignment)
        for w in range(low * alignment, high * alignment + 1, alignment)
        if abs(h * w - target_area) <= target_area * area_tolerance
    ]
    if not candidates:
        raise ValueError("No aligned candidate dimensions satisfy area_tolerance")
    log_r = math.log(aspect)
    return min(candidates, key=lambda hw: (abs(math.log(hw[1] / hw[0]) - log_r), hw[0], hw[1]))


def evaluate_classwise_mean_dimensions(
    heights: np.ndarray | Sequence[float],
    widths: np.ndarray | Sequence[float],
    wnids: Sequence[str],
    *,
    target_area: int = 50176,
    alignment: int = 16,
    min_side: int = 64,
    max_side: int = 512,
    area_tolerance: float = 0.05,
    class_names: Mapping[str, str] | None = None,
    extreme_aspect_fold_threshold: float = 2.0,
    high_padding_failure_threshold: float = 0.35,
) -> dict[str, Any]:
    """Evaluate §14 class-wise mean dimensions, oracle padding reduction, and dispersion.

    Explicitly marks class-label routing as invalid for inference/evaluation due to
    label leakage and batch homogeneity bias.
    """
    h = np.asarray(heights, dtype=np.float64)
    w = np.asarray(widths, dtype=np.float64)
    w_arr = np.asarray(wnids, dtype=object)
    if h.ndim != 1 or h.size == 0 or h.shape != w.shape or h.shape != w_arr.shape:
        raise ValueError("heights, widths, and wnids must be non-empty 1D aligned arrays")
    if (h <= 0).any() or (w <= 0).any() or not np.isfinite(h).all() or not np.isfinite(w).all():
        raise ValueError("heights and widths must be positive and finite")

    aspect = w / h
    log_aspect = np.log(aspect)

    base_s = round(math.sqrt(target_area))
    base_pad_fracs = square_padding_fractions(h, w, target_square=base_s)
    base_pad_px = (base_s * base_s) * base_pad_fracs

    unique_wnids, inverse = np.unique(w_arr, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse)
    starts = np.empty(len(unique_wnids), dtype=np.int64)
    starts[0] = 0
    if len(unique_wnids) > 1:
        np.cumsum(counts[:-1], out=starts[1:])

    h_ord = h[order]
    w_ord = w[order]
    ar_ord = aspect[order]
    lar_ord = log_aspect[order]
    base_pf_ord = base_pad_fracs[order]

    oracle_pad_fracs_all = np.empty_like(h_ord)
    oracle_pad_px_all = np.empty_like(h_ord)
    oracle_area_all = np.empty_like(h_ord)

    per_class: list[dict[str, Any]] = []
    log_fold = math.log(extreme_aspect_fold_threshold)

    for idx, wnid in enumerate(unique_wnids.tolist()):
        s = int(starts[idx])
        e = s + int(counts[idx])
        hc = h_ord[s:e]
        wc = w_ord[s:e]
        arc = ar_ord[s:e]
        larc = lar_ord[s:e]

        mean_h = float(hc.mean())
        mean_w = float(wc.mean())
        med_h = float(np.median(hc))
        med_w = float(np.median(wc))
        mean_ar = float(arc.mean())
        med_ar = float(np.median(arc))
        mean_lar = float(larc.mean())
        med_lar = float(np.median(larc))
        ratio_of_means = mean_w / mean_h

        # Snap oracle class target using mean log-aspect (geometric class aspect) onto aligned grid
        tgt_h, tgt_w = _snap_dimension_to_grid(
            math.exp(mean_lar), target_area, alignment, min_side, max_side, area_tolerance
        )
        scale_c = np.minimum(tgt_h / hc, tgt_w / wc)
        nh_c = np.clip(np.rint(hc * scale_c), 1.0, float(tgt_h))
        nw_c = np.clip(np.rint(wc * scale_c), 1.0, float(tgt_w))
        tgt_area_c = float(tgt_h * tgt_w)
        pad_px_c = tgt_area_c - nh_c * nw_c
        pad_frac_c = pad_px_c / tgt_area_c

        oracle_pad_fracs_all[s:e] = pad_frac_c
        oracle_pad_px_all[s:e] = pad_px_c
        oracle_area_all[s:e] = tgt_area_c

        p5_ar, p25_ar, p75_ar, p95_ar = (float(x) for x in np.percentile(arc, (5, 25, 75, 95)))
        p25_h, p75_h = (float(x) for x in np.percentile(hc, (25, 75)))
        p25_w, p75_w = (float(x) for x in np.percentile(wc, (25, 75)))

        cv_h = float(hc.std() / mean_h)
        cv_w = float(wc.std() / mean_w)
        cv_ar = float(arc.std() / mean_ar)
        std_lar = float(larc.std())
        fail_gt35 = float((pad_frac_c > high_padding_failure_threshold).mean())
        mismatch_2x = float((np.abs(larc - med_lar) > log_fold).mean())

        base_mean_pf_c = float(base_pf_ord[s:e].mean())
        oracle_mean_pf_c = float(pad_frac_c.mean())

        per_class.append(
            {
                "wnid": wnid,
                "class_name": (class_names.get(wnid, "") if class_names else ""),
                "count": int(counts[idx]),
                "mean_height": mean_h,
                "mean_width": mean_w,
                "median_height": med_h,
                "median_width": med_w,
                "mean_aspect_ratio": mean_ar,
                "median_aspect_ratio": med_ar,
                "ratio_of_means_w_over_h": ratio_of_means,
                "mean_log_aspect": mean_lar,
                "oracle_target_height": tgt_h,
                "oracle_target_width": tgt_w,
                "baseline_square_mean_padding": base_mean_pf_c,
                "oracle_class_mean_padding": oracle_mean_pf_c,
                "theoretical_padding_reduction": base_mean_pf_c - oracle_mean_pf_c,
                "cv_height": cv_h,
                "cv_width": cv_w,
                "cv_aspect_ratio": cv_ar,
                "std_log_aspect": std_lar,
                "iqr_height": p75_h - p25_h,
                "iqr_width": p75_w - p25_w,
                "iqr_aspect_ratio": p75_ar - p25_ar,
                "p5_p95_aspect_fold": p95_ar / max(p5_ar, 1e-12),
                "oracle_failure_fraction_gt35pct": fail_gt35,
                "extreme_aspect_mismatch_fraction_gt2x": mismatch_2x,
            }
        )

    baseline_mean_pad = float(base_pad_fracs.mean())
    baseline_agg_pad = float(base_pad_px.sum() / (h.size * base_s * base_s))
    oracle_mean_pad = float(oracle_pad_fracs_all.mean())
    oracle_agg_pad = float(oracle_pad_px_all.sum() / oracle_area_all.sum())

    by_cv = sorted(per_class, key=lambda r: (-r["cv_aspect_ratio"], r["wnid"]))
    by_fail = sorted(per_class, key=lambda r: (-r["oracle_failure_fraction_gt35pct"], -r["std_log_aspect"]))

    return {
        "num_classes": len(per_class),
        "num_samples": int(h.size),
        "budget_config": {
            "baseline_square": [base_s, base_s],
            "target_area": target_area,
            "alignment": alignment,
            "min_side": min_side,
            "max_side": max_side,
            "area_tolerance": area_tolerance,
        },
        "overall": {
            "baseline_square_mean_padding_fraction": baseline_mean_pad,
            "baseline_square_aggregate_padding_fraction": baseline_agg_pad,
            "oracle_class_mean_padding_fraction": oracle_mean_pad,
            "oracle_class_aggregate_padding_fraction": oracle_agg_pad,
            "theoretical_mean_padding_reduction": baseline_mean_pad - oracle_mean_pad,
            "theoretical_aggregate_padding_reduction": baseline_agg_pad - oracle_agg_pad,
            "mean_intra_class_cv_aspect_ratio": float(np.mean([r["cv_aspect_ratio"] for r in per_class])),
            "median_intra_class_cv_aspect_ratio": float(np.median([r["cv_aspect_ratio"] for r in per_class])),
            "mean_intra_class_std_log_aspect": float(np.mean([r["std_log_aspect"] for r in per_class])),
            "mean_oracle_failure_fraction_gt35pct": float(
                np.mean([r["oracle_failure_fraction_gt35pct"] for r in per_class])
            ),
            "mean_extreme_aspect_mismatch_fraction_gt2x": float(
                np.mean([r["extreme_aspect_mismatch_fraction_gt2x"] for r in per_class])
            ),
        },
        "highest_dispersion_classes_top20": by_cv[:20],
        "lowest_dispersion_classes_top20": list(reversed(by_cv[-20:])),
        "highest_oracle_failure_classes_top20": by_fail[:20],
        "per_class": per_class,
        "leakage_and_bias_policy": {
            "class_labels_forbidden_at_inference_and_eval": True,
            "reasons": [
                "Label leakage: ground-truth WNIDs are unobservable at inference and unavailable for unknown OSR test samples.",
                "Batch homogeneity bias: routing by class forces single-class homogeneous batches, biasing BatchNorm statistics, gradient diversity, and aspect-class shortcut learning.",
                "Intra-class dispersion: high within-class aspect/pose variance (e.g., close-ups vs full-body, portrait vs landscape crops) causes a single class mean (H_c, W_c) to fail on a substantial fraction of instances.",
            ],
            "approved_routing_signal": "Observable sample dimensions (height, width) only, with mixed-class bucket batches.",
        },
    }
