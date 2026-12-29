"""Two-stage deterministic seeded stratified QC sampling & real extraction under schema 1.3.0.

Samples from real audited ImageNet-1K CLS-LOC metadata and official TAR/XML archives,
runs C0 + D_adapt (or legacy C2) v1.3.0 extraction in an isolated temporary workspace,
and writes quantitative summaries plus 4-panel representative visual contact sheets
strictly to an external analysis directory (default ``C:/OSR-Training/analysis/v1.3-c0/qc_sample/``)
without auto-excluding flagged instances or claiming unperformed manual review.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch  # Import torch before numpy/pyarrow/cv2 on Windows (prevents c10.dll WinError 1114)
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image, ImageDraw
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys

SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from workspace import live_path, check_config_paths

from build import resolve_methodology  # noqa: E402
from instance import extract, review  # noqa: E402
from storage import decode, ingest, load_instance_rgb_and_mask, pack_mask, unpack_mask, write  # noqa: E402
from vision import Models, expected_hashes, initialize, seed, sha  # noqa: E402

DEFAULT_ANALYSIS_DIR = Path("C:/OSR-Training/analysis/v1.2")
DEFAULT_C0_OUTPUT_DIR = Path("C:/OSR-Training/analysis/v1.3-c0/qc_sample")
DEFAULT_C2_OUTPUT_DIR = Path("C:/OSR-Training/analysis/v1.3/qc_sample")
DEFAULT_OUTPUT_DIR = DEFAULT_C0_OUTPUT_DIR


def _check_safe_output_dir(out_dir: Path) -> None:
    resolved = live_path(out_dir)
    forbidden = [
        REPO_ROOT.resolve(),
        Path("C:/OSR-Training/acquisition"),
        Path("C:/OSR-Training/v1.3-c0"),
    ]
    for fp in forbidden:
        if resolved == fp or resolved.is_relative_to(fp):
            raise ValueError(f"Refusing to write QC sample outputs inside protected path {fp}: {resolved}")


def _extract_selected_xmls(tar_path: Path, stems: set[str], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    if not stems:
        return found
    mode = "r|gz" if str(tar_path).lower().endswith((".gz", ".tgz")) else "r|*"
    with tarfile.open(tar_path, mode) as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name.replace("\\", "/")
            if not name.lower().endswith(".xml"):
                continue
            stem = Path(name).stem
            if stem not in stems:
                continue
            stream = tf.extractfile(member)
            if stream is None:
                continue
            with stream:
                dst = out_dir / f"{stem}.xml"
                write(dst, stream.read())
                found[stem] = dst
            if len(found) == len(stems):
                break
    return found


def _extract_selected_jpegs(tar_path: Path, stems_by_split_wnid: dict[str, set[str]], out_dir: Path, *, nested: bool) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_stems = {s for ss in stems_by_split_wnid.values() for s in ss}
    needed_wnids = {w for w, ss in stems_by_split_wnid.items() if ss}
    extracted: dict[str, Path] = {}
    if not all_stems:
        return extracted
    with tarfile.open(tar_path, "r:*") as outer:
        for member in outer:
            if not member.isfile():
                continue
            fname = Path(member.name.replace("\\", "/")).name
            if nested:
                if not fname.lower().endswith(".tar"):
                    continue
                wnid = fname[:-4]
                if wnid not in needed_wnids:
                    continue
                inner_stream = outer.extractfile(member)
                if inner_stream is None:
                    continue
                with inner_stream, tarfile.open(fileobj=inner_stream, mode="r:") as inner:
                    for sub in inner:
                        if not sub.isfile():
                            continue
                        sub_name = Path(sub.name.replace("\\", "/")).name
                        stem = Path(sub_name).stem
                        if stem not in all_stems:
                            continue
                        sf = inner.extractfile(sub)
                        if sf is None:
                            continue
                        with sf:
                            dst = out_dir / wnid / sub_name
                            write(dst, sf.read())
                            extracted[stem] = dst
                        if len(extracted) == len(all_stems):
                            return extracted
            else:
                if not fname.lower().endswith(".JPEG".lower()):
                    continue
                stem = Path(fname).stem
                if stem not in all_stems:
                    continue
                f = outer.extractfile(member)
                if f is None:
                    continue
                with f:
                    dst = out_dir / fname
                    write(dst, f.read())
                    extracted[stem] = dst
                if len(extracted) == len(all_stems):
                    return extracted
    return extracted


def _load_classes(devkit_dir: Path) -> dict[str, list[Any]]:
    meta = loadmat(devkit_dir / "meta.mat", squeeze_me=True, struct_as_record=False)["synsets"]
    return {s.WNID: [int(s.ILSVRC2012_ID), str(s.words)] for s in meta if int(s.num_children) == 0}


def _box_iou_and_containment(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = b1
    X1, Y1, X2, Y2 = b2
    ix1, iy1 = max(x1, X1), max(y1, Y1)
    ix2, iy2 = min(x2, X2), min(y2, Y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0, 0.0
    a1 = max(1, (x2 - x1) * (y2 - y1))
    a2 = max(1, (X2 - X1) * (Y2 - Y1))
    return inter / float(a1 + a2 - inter), inter / float(min(a1, a2))


def _select_stage_a_pool(
    analysis_dir: Path,
    *,
    stage_a_seed: int,
    pool_target_boxes: int = 200,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = np.random.Generator(np.random.PCG64(stage_a_seed))
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for split_name, prefix in (("train", "train"), ("validation", "val")):
        src_pq = analysis_dir / f"{prefix}_eligible_sources.parquet"
        box_pq = analysis_dir / f"{prefix}_eligible_boxes.parquet"
        if not src_pq.is_file() or not box_pq.is_file():
            raise FileNotFoundError(f"Missing audited eligible parquet under {analysis_dir}: {src_pq} / {box_pq}")

        src_tbl = pq.read_table(src_pq)
        src_map = {
            r["source_image_id"]: (int(r["num_boxes"]), int(r["orientation"]))
            for r in src_tbl.to_pylist()
        }

        box_tbl = pq.read_table(box_pq)
        by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in box_tbl.to_pylist():
            by_source[r["source_image_id"]].append(r)

        for sid, s_boxes in by_source.items():
            num_boxes, orientation = src_map[sid]
            has_overlap = False
            if len(s_boxes) >= 2:
                coords = [(int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])) for b in s_boxes]
                for i in range(len(coords)):
                    for j in range(i):
                        iou, cont = _box_iou_and_containment(coords[i], coords[j])
                        if iou >= 0.05 or cont >= 0.50:
                            has_overlap = True
                            break
                    if has_overlap:
                        break

            for b in s_boxes:
                bw, bh = int(b["width"]), int(b["height"])
                sw, sh = int(b["source_width"]), int(b["source_height"])
                x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
                area = bw * bh
                log2_ar = math.log2(bw / max(1, bh))
                min_side = min(bw, bh)
                entry = {
                    "instance_id": b["instance_id"],
                    "source_image_id": sid,
                    "split": split_name,
                    "wnid": b["wnid"],
                    "box_idx": int(b["box_idx"]),
                    "num_boxes": num_boxes,
                    "orientation": orientation,
                    "area": area,
                    "min_side": min_side,
                    "log2_ar": log2_ar,
                    "truncated": bool(b["truncated"]),
                    "xml_dim_corrected": bool(b["xml_dim_corrected"]),
                    "edge_touching": (x1 == 0 or y1 == 0 or x2 >= sw or y2 >= sh),
                    "overlapping_peer": has_overlap,
                }
                if area < 1024:
                    buckets[f"{split_name}:small_box_lt_1024"].append(entry)
                if area < 4096:
                    buckets[f"{split_name}:small_box_lt_4096"].append(entry)
                if min_side < 32:
                    buckets[f"{split_name}:thin_box_side_lt_32"].append(entry)
                if log2_ar <= -1.5:
                    buckets[f"{split_name}:extreme_ar_tall"].append(entry)
                if log2_ar >= 1.5:
                    buckets[f"{split_name}:extreme_ar_wide"].append(entry)
                if has_overlap:
                    buckets[f"{split_name}:overlapping_peer"].append(entry)
                if num_boxes >= 3:
                    buckets[f"{split_name}:multi_box_ge3"].append(entry)
                if num_boxes == 1:
                    buckets[f"{split_name}:single_box"].append(entry)
                if entry["truncated"]:
                    buckets[f"{split_name}:xml_truncated"].append(entry)
                if entry["edge_touching"]:
                    buckets[f"{split_name}:edge_touching"].append(entry)
                if orientation != 1 or entry["xml_dim_corrected"]:
                    buckets[f"{split_name}:oriented_or_dim_corr"].append(entry)

    # Deterministically draw stratified candidates across all observable strata
    n_strata = max(1, len(buckets))
    per_stratum = max(6, math.ceil(pool_target_boxes / n_strata))
    selected_by_id: dict[str, dict[str, Any]] = {}
    stratum_draw_counts: dict[str, int] = {}

    for stratum in sorted(buckets):
        candidates = sorted(buckets[stratum], key=lambda r: r["instance_id"])
        perm = rng.permutation(len(candidates))
        taken = 0
        for idx in perm:
            cand = candidates[int(idx)]
            iid = cand["instance_id"]
            if iid not in selected_by_id:
                selected_by_id[iid] = {**cand, "stage_a_strata": [stratum]}
                taken += 1
            else:
                selected_by_id[iid]["stage_a_strata"].append(stratum)
            if taken >= per_stratum:
                break
        stratum_draw_counts[stratum] = taken

    pool = sorted(selected_by_id.values(), key=lambda r: r["instance_id"])
    return pool, stratum_draw_counts


def _classify_post_extraction_strata(
    meta: dict[str, Any],
    mask: np.ndarray | None,
    fg_rgb: np.ndarray | None,
    *,
    filtering_strategy: str = "C0",
) -> list[str]:
    tags: list[str] = []
    exp_area = int(meta["expanded_mask_area_px"])
    filt_area = int(meta["component_filtered_mask_area_px"])
    if exp_area == 0 or mask is None or fg_rgb is None:
        tags.append("empty_or_failed")
        return tags

    if exp_area < 25 or "SMALL_COMPONENT" in (meta.get("qc_flags") or []):
        tags.append("small_lt_25px")
    if exp_area < 1024:
        tags.append("small_lt_1024")

    # Thin component / structure check on final mask via EDT
    dt = distance_transform_edt(mask)
    max_dt = float(dt[mask].max()) if mask.any() else 0.0
    ch, cw = int(meta["crop_h"]), int(meta["crop_w"])
    if min(ch, cw) <= 2 or max_dt <= 1.5:
        tags.append("thin_component")

    log2_ar = math.log2(cw / max(1, ch))
    if log2_ar <= -1.5 or log2_ar >= 1.5:
        tags.append("extreme_ar")

    if len(meta.get("accepted_component_ids") or []) > 1:
        tags.append("disconnected_multi_comp")

    n_boxes = int(meta["num_target_boxes_in_image"])
    if n_boxes == 1:
        tags.append("single_object_scene")
    else:
        tags.append("multi_object_scene")

    qc_flags = set(meta.get("qc_flags") or [])
    if bool(meta.get("is_duplicate_candidate")) or "POSSIBLE_OCCLUSION" in qc_flags:
        tags.append("overlapping_boxes")
    if bool(meta.get("is_occluded")) or bool(meta.get("is_truncated")):
        tags.append("occluded_or_truncated")
    if "TRUNCATED" in qc_flags:
        tags.append("boundary_touching")

    if float(meta["hq_sam2_pred_iou"]) < 0.70 or "LOW_PRED_IOU" in qc_flags:
        tags.append("low_pred_iou")

    if filtering_strategy != "C0":
        scores = dict(meta.get("component_similarity_scores") or {})
        if any(0.260 <= float(s) < 0.340 for s in scores.values()) or "SIMILARITY_UNCERTAIN" in qc_flags:
            tags.append("ambiguous_sim")
        if len(meta.get("rejected_component_ids") or []) > 0:
            tags.append("guarded_rejected_components")

    r = int(meta["boundary_expansion_radius_px"])
    tags.append(f"dilation_r{r}")
    if (3072 <= filt_area <= 5120) or (28672 <= filt_area <= 36864):
        tags.append("dilation_boundary_area")

    black_px = int((fg_rgb[mask] == 0).all(axis=1).sum())
    if black_px > 0:
        tags.append("black_fg_pixels")

    return tags


class _CapturePredictModels:
    """Thin wrapper that captures raw HQ-SAM 2 masks during extract() with zero extra GPU calls."""

    def __init__(self, inner: Models):
        self._inner = inner
        self.net = inner.net
        self.filtering_strategy = inner.filtering_strategy
        self.last_raw_mask: np.ndarray | None = None

    def encode(self, rgb: np.ndarray) -> None:
        self._inner.encode(rgb)

    def predict(self, box):
        raw, score, stability = self._inner.predict(box)
        self.last_raw_mask = np.asarray(raw, dtype=bool).copy()
        return raw, score, stability

    def features(self, rgb, labels, order):
        return self._inner.features(rgb, labels, order)


def _render_qc_contact_sheets(
    selected_records: list[dict[str, Any]],
    source_rgb_cache: dict[str, np.ndarray],
    fg_dir: Path,
    visuals_dir: Path,
    *,
    filtering_strategy: str = "C0",
) -> list[str]:
    visuals_dir.mkdir(parents=True, exist_ok=True)
    sheet_paths: list[str] = []
    per_sheet = 10
    tile_w, tile_h = 210, 165
    header_h = 24
    row_h = 182
    sheet_w = tile_w * 4 + 390

    panel_titles = (
        "orig+bbox",
        "raw==filtered C0" if filtering_strategy == "C0" else "filtered C2",
        "D_adapt boundary",
        "final tight-rect RGB",
    )

    for sheet_idx in range(0, len(selected_records), per_sheet):
        chunk = selected_records[sheet_idx : sheet_idx + per_sheet]
        sheet = Image.new("RGB", (sheet_w, header_h + row_h * len(chunk)), "#1e1e1e")
        draw_sheet = ImageDraw.Draw(sheet)

        for col_i, title in enumerate(panel_titles):
            draw_sheet.text((col_i * tile_w + 10, 4), title, fill="#a8d8ff")
        draw_sheet.text((tile_w * 4 + 16, 4), "C0 QC Metadata & Strata", fill="#a8d8ff")

        for r_idx, item in enumerate(chunk):
            meta = item["meta"]
            sid = meta["source_image_id"]
            src_rgb = source_rgb_cache[sid]
            orig_im = Image.fromarray(src_rgb.copy())
            d_orig = ImageDraw.Draw(orig_im)
            d_orig.rectangle(meta["corrected_bbox_xyxy"], outline="orange", width=3)
            if meta["crop_bbox_xyxy"] is not None:
                d_orig.rectangle(meta["crop_bbox_xyxy"], outline="cyan", width=2)

            if meta["final_image_path"] and int(meta["expanded_mask_area_px"]) > 0:
                fg_rgb, fg_mask = load_instance_rgb_and_mask(fg_dir, item["parquet_row"], verify_hashes=False)
                cx0, cy0, cx1, cy1 = [int(v) for v in meta["crop_bbox_xyxy"]]
                raw_packed = item.get("raw_mask_packed")
                if raw_packed is not None:
                    raw_full = unpack_mask(
                        raw_packed,
                        int(meta["orig_height"]),
                        int(meta["orig_width"]),
                    )
                    raw_crop = raw_full[cy0:cy1, cx0:cx1]
                else:
                    raw_crop = fg_mask
                raw_im = Image.fromarray(raw_crop.astype(np.uint8) * 255, mode="L").convert("RGB")
                boundary_vis = np.zeros((*fg_mask.shape, 3), dtype=np.uint8)
                boundary_vis[:] = np.array([16, 16, 16], dtype=np.uint8)
                boundary_vis[raw_crop] = np.array([110, 220, 120], dtype=np.uint8)
                added_boundary = fg_mask & ~raw_crop
                boundary_vis[added_boundary] = np.array([255, 215, 40], dtype=np.uint8)
                boundary_im = Image.fromarray(boundary_vis, mode="RGB")
                fg_im = Image.fromarray(fg_rgb, mode="RGB")
            else:
                raw_im = Image.new("RGB", (128, 128), "#441111")
                boundary_im = Image.new("RGB", (128, 128), "#441111")
                fg_im = Image.new("RGB", (128, 128), "#441111")
                for empty_tile in (raw_im, boundary_im, fg_im):
                    ImageDraw.Draw(empty_tile).text((12, 54), "EMPTY_MASK", fill="white")

            y0 = header_h + r_idx * row_h + 6
            for col_i, tile in enumerate((orig_im, raw_im, boundary_im, fg_im)):
                t = tile.copy()
                t.thumbnail((tile_w - 10, tile_h))
                sheet.paste(t, (col_i * tile_w + 8, y0))

            text_x = tile_w * 4 + 16
            strata_str = ", ".join(item["strata"][:6])
            if len(item["strata"]) > 6:
                strata_str += f" (+{len(item['strata']) - 6})"
            flags_str = ", ".join(meta.get("qc_flags") or ["NONE"])
            lines = [
                f"{meta['instance_id']} [{meta['source_split']}]",
                f"wnid={meta['wnid']} ({meta['class_name'][:28]})",
                f"crop={meta['crop_h']}x{meta['crop_w']} fg={meta['foreground_pixel_count']}px r={meta['boundary_expansion_radius_px']} (+{meta['additional_retained_px']}px)",
                f"raw==filt={meta['raw_mask_area_px']==meta['component_filtered_mask_area_px']} ({meta['raw_mask_area_px']}) strat={meta.get('component_filtering_strategy')}",
                f"pred_iou={meta['hq_sam2_pred_iou']:.3f} comp={meta['connected_component_count']} black_fg={item['black_fg_px']}px",
                f"flags: {flags_str[:46]}",
                f"strata: {strata_str[:46]}",
            ]
            for l_i, line in enumerate(lines):
                draw_sheet.text((text_x, y0 + l_i * 21), line, fill="#e6e6e6")

        out_png = visuals_dir / f"qc_contact_sheet_{sheet_idx // per_sheet + 1:02d}.png"
        sheet.save(out_png, format="PNG")
        sheet_paths.append(str(out_png))
    return sheet_paths


def run_qc_sample(
    *,
    config_path: Path = Path("configs/production.yaml"),
    analysis_dir: Path = DEFAULT_ANALYSIS_DIR,
    output_dir: Path | None = DEFAULT_OUTPUT_DIR,
    pool_size: int = 200,
    target_sample_size: int = 84,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not (50 <= target_sample_size <= 100):
        raise ValueError(f"target_sample_size must be in [50, 100], got {target_sample_size}")

    cfg = yaml.safe_load(live_path(config_path).read_text(encoding="utf-8"))
    check_config_paths(cfg)
    schema_version, preprocessing_version, filtering_strategy, expansion_strategy = resolve_methodology(cfg)
    if cfg["reproducibility"]["master_seed"] != 42:
        raise ValueError("Master seed must be 42")

    resolved_output_dir = (
        Path(output_dir)
        if output_dir is not None
        else (DEFAULT_C0_OUTPUT_DIR if filtering_strategy == "C0" else DEFAULT_C2_OUTPUT_DIR)
    )
    _check_safe_output_dir(resolved_output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = resolved_output_dir

    initialize()
    for name, digest in expected_hashes(filtering_strategy).items():
        if sha(Path(cfg["weights"]) / name) != digest:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {name}")

    stage_a_seed = seed("qc_sample_v13_stage_a", run="v1.3", stream="candidate_pool")
    stage_b_seed = seed("qc_sample_v13_stage_b", run="v1.3", stream="qc_selection")

    pool_entries, stage_a_stratum_draws = _select_stage_a_pool(
        analysis_dir, stage_a_seed=stage_a_seed, pool_target_boxes=pool_size
    )
    classes = _load_classes(Path(cfg["devkit"]))

    stems_by_split: dict[str, dict[str, set[str]]] = {"train": defaultdict(set), "validation": defaultdict(set)}
    source_meta_by_sid: dict[str, tuple[str, str]] = {}
    for entry in pool_entries:
        sid = entry["source_image_id"]
        sp = entry["split"]
        w = entry["wnid"]
        stems_by_split[sp][w].add(sid)
        source_meta_by_sid[sid] = (sp, w)

    selected_final: list[dict[str, Any]] = []
    pool_records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix="qc_work_") as tmp_str:
        tmp = Path(tmp_str)
        img_stage = tmp / "images"
        xml_stage = tmp / "xml"
        bbox_dir = tmp / "ImageNet-BBox"
        fg_dir = tmp / "ImageNet-Instance-Foreground"
        bbox_dir.mkdir(parents=True, exist_ok=True)
        fg_dir.mkdir(parents=True, exist_ok=True)

        extracted_jpegs: dict[str, Path] = {}
        extracted_xmls: dict[str, Path] = {}
        for sp, archive_key, xml_key, nested in (
            ("train", "train_archive", "train_xml", True),
            ("validation", "validation_archive", "validation_xml", False),
        ):
            sp_stems = {s for ss in stems_by_split[sp].values() for s in ss}
            if not sp_stems:
                continue
            extracted_jpegs.update(
                _extract_selected_jpegs(Path(cfg[archive_key]), stems_by_split[sp], img_stage / sp, nested=nested)
            )
            extracted_xmls.update(_extract_selected_xmls(Path(cfg[xml_key]), sp_stems, xml_stage / sp))

        raw_models = Models(
            Path(cfg["repo"]).resolve(),
            Path(cfg["weights"]),
            filtering_strategy=filtering_strategy,
        )
        if filtering_strategy == "C0":
            assert raw_models.net is None, "DINOv2 model must be None under C0"
        models = _CapturePredictModels(raw_models)
        source_rgb_cache: dict[str, np.ndarray] = {}
        pool_instance_ids = {e["instance_id"] for e in pool_entries}
        stage_a_lookup = {e["instance_id"]: e["stage_a_strata"] for e in pool_entries}

        for sid in sorted(source_meta_by_sid):
            sp, w = source_meta_by_sid[sid]
            if sid not in extracted_jpegs or sid not in extracted_xmls:
                raise RuntimeError(f"Missing extracted archive input for selected Stage A source {sid}")
            item = (sid, sp, w, extracted_jpegs[sid], extracted_xmls[sid])
            src_row = ingest(item, classes, bbox_dir)
            if src_row["error"]:
                raise RuntimeError(f"Ingest failed for selected Stage A source {sid}: {src_row['error']}")
            rgb = decode((bbox_dir / src_row["image"]).read_bytes())[0]
            source_rgb_cache[sid] = rgb
            models.encode(rgb)

            src_extracted: list[tuple[dict[str, Any], bytes | None, bytes | None]] = []
            for box in src_row["boxes"]:
                rec, mask_packed = extract(
                    models,
                    fg_dir,
                    rgb,
                    src_row,
                    box,
                    classes,
                    run_id="qc_sample_v13",
                    schema_version=schema_version,
                    preprocessing_version=preprocessing_version,
                    filtering_strategy=filtering_strategy,
                )
                raw_m = models.last_raw_mask
                raw_packed = pack_mask(raw_m)["mask_packed"] if (raw_m is not None and raw_m.any()) else None
                src_extracted.append((rec, mask_packed, raw_packed))

            review([(rec, mp) for rec, mp, _ in src_extracted], near=False, quarantine=False)
            for rec, mask_packed, raw_packed in src_extracted:
                meta = rec["meta"]
                iid = meta["instance_id"]
                if iid not in pool_instance_ids:
                    continue
                parquet_row = {**meta, "mask_packed": mask_packed}
                if meta["final_image_path"] and int(meta["expanded_mask_area_px"]) > 0:
                    fg_rgb, fg_mask = load_instance_rgb_and_mask(fg_dir, parquet_row, verify_hashes=True)
                    black_fg_px = int((fg_rgb[fg_mask] == 0).all(axis=1).sum())
                else:
                    fg_rgb, fg_mask = None, None
                    black_fg_px = 0
                strata = _classify_post_extraction_strata(
                    meta, fg_mask, fg_rgb, filtering_strategy=filtering_strategy
                )
                pool_records.append(
                    {
                        "instance_id": iid,
                        "meta": meta,
                        "parquet_row": parquet_row,
                        "raw_mask_packed": raw_packed,
                        "strata": strata,
                        "stage_a_strata": stage_a_lookup[iid],
                        "black_fg_px": black_fg_px,
                    }
                )

        missing_pool = pool_instance_ids - {r["instance_id"] for r in pool_records}
        if missing_pool:
            raise RuntimeError(f"Missing extracted Stage A pool instances: {sorted(missing_pool)[:10]}")

        # Stage B: Deterministically select target_sample_size in [50, 100] covering every observed stratum
        pool_records.sort(key=lambda r: r["instance_id"])
        rng_b = np.random.Generator(np.random.PCG64(stage_b_seed))
        perm_b = rng_b.permutation(len(pool_records))
        shuffled_pool = [pool_records[int(i)] for i in perm_b]

        observed_by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in shuffled_pool:
            for st in rec["strata"]:
                observed_by_stratum[st].append(rec)

        selected_ids: set[str] = set()
        selected_per_stratum: Counter[str] = Counter()
        # Pass 1: 1-per-stratum across all sorted observed strata to prevent starvation
        for st in sorted(observed_by_stratum):
            if len(selected_final) >= target_sample_size:
                break
            if selected_per_stratum[st] >= 1:
                continue
            for rec in observed_by_stratum[st]:
                if rec["instance_id"] not in selected_ids:
                    selected_ids.add(rec["instance_id"])
                    selected_final.append(rec)
                    for tag in rec["strata"]:
                        selected_per_stratum[tag] += 1
                    break

        # Pass 2: top up to 4 instances per observed post-extraction stratum
        for st in sorted(observed_by_stratum):
            if len(selected_final) >= target_sample_size:
                break
            for rec in observed_by_stratum[st]:
                if selected_per_stratum[st] >= 4 or len(selected_final) >= target_sample_size:
                    break
                if rec["instance_id"] not in selected_ids:
                    selected_ids.add(rec["instance_id"])
                    selected_final.append(rec)
                    for tag in rec["strata"]:
                        selected_per_stratum[tag] += 1

        # Pass 3: fill up to target_sample_size across remaining shuffled pool
        for rec in shuffled_pool:
            if len(selected_final) >= target_sample_size:
                break
            if rec["instance_id"] not in selected_ids:
                selected_ids.add(rec["instance_id"])
                selected_final.append(rec)

        if not (50 <= len(selected_final) <= 100):
            raise RuntimeError(
                f"Stage B selected {len(selected_final)} instances, outside required [50, 100] range"
            )

        selected_final.sort(key=lambda r: r["instance_id"])
        visuals = _render_qc_contact_sheets(
            selected_final,
            source_rgb_cache,
            fg_dir,
            output_dir / "visuals",
            filtering_strategy=filtering_strategy,
        )

    # Build quantitative summaries & tabular exports
    pool_stratum_counts = Counter(st for r in pool_records for st in r["strata"])
    selected_stratum_counts = Counter(st for r in selected_final for st in r["strata"])

    def _summary_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        nonempty = [r for r in items if int(r["meta"]["expanded_mask_area_px"]) > 0]
        occs = [
            int(r["meta"]["foreground_pixel_count"]) / (int(r["meta"]["crop_h"]) * int(r["meta"]["crop_w"]))
            for r in nonempty
        ]
        ious = [float(r["meta"]["hq_sam2_pred_iou"]) for r in items]
        radii = Counter(int(r["meta"]["boundary_expansion_radius_px"]) for r in nonempty)
        disps = Counter(str(r["meta"]["disposition"]) for r in items)
        splits = Counter(str(r["meta"]["source_split"]) for r in items)
        return {
            "total_instances": len(items),
            "unique_sources": len({r["meta"]["source_image_id"] for r in items}),
            "unique_wnids": len({r["meta"]["wnid"] for r in items}),
            "nonempty_instances": len(nonempty),
            "empty_instances": len(items) - len(nonempty),
            "split_counts": dict(splits),
            "disposition_counts": dict(disps),
            "dilation_radius_counts": {str(k): v for k, v in sorted(radii.items())},
            "mean_pred_iou": float(np.mean(ious)) if ious else None,
            "mean_tight_rect_occupancy": float(np.mean(occs)) if occs else None,
            "instances_with_black_fg_pixels": sum(1 for r in nonempty if r["black_fg_px"] > 0),
            "total_black_fg_pixels": sum(r["black_fg_px"] for r in nonempty),
        }

    # Write Parquet & CSV of selected instances
    table_rows = []
    csv_rows = []
    for rec in selected_final:
        m = rec["meta"]
        ch = int(m["crop_h"]) if m["crop_h"] is not None else None
        cw = int(m["crop_w"]) if m["crop_w"] is not None else None
        occ = (int(m["foreground_pixel_count"]) / (ch * cw)) if (ch and cw) else None
        row_flat = {
            "instance_id": m["instance_id"],
            "source_image_id": m["source_image_id"],
            "source_split": m["source_split"],
            "wnid": m["wnid"],
            "class_name": m["class_name"],
            "schema_version": m["schema_version"],
            "preprocessing_version": m["preprocessing_version"],
            "component_filtering_strategy": m["component_filtering_strategy"],
            "boundary_expansion_strategy": m["boundary_expansion_strategy"],
            "storage_layout": m["storage_layout"],
            "crop_h": ch,
            "crop_w": cw,
            "stored_height": m["stored_height"],
            "stored_width": m["stored_width"],
            "foreground_pixel_count": int(m["foreground_pixel_count"]),
            "tight_rect_occupancy": occ,
            "hq_sam2_pred_iou": float(m["hq_sam2_pred_iou"]),
            "hq_sam2_stability_score": float(m["hq_sam2_stability_score"]),
            "boundary_expansion_radius_px": int(m["boundary_expansion_radius_px"]),
            "additional_retained_px": int(m["additional_retained_px"]),
            "pixels_extending_outside_bbox": int(m["pixels_extending_outside_bbox"]),
            "connected_component_count": int(m["connected_component_count"]),
            "accepted_component_count": len(m.get("accepted_component_ids") or []),
            "rejected_component_count": len(m.get("rejected_component_ids") or []),
            "black_fg_pixels": int(rec["black_fg_px"]),
            "qc_status": m["qc_status"],
            "disposition": m["disposition"],
            "qc_flags": "|".join(m.get("qc_flags") or []),
            "stage_a_strata": "|".join(rec["stage_a_strata"]),
            "post_extraction_strata": "|".join(rec["strata"]),
        }
        csv_rows.append(row_flat)
        table_rows.append(row_flat)

    pq_tbl = pa.Table.from_pylist(table_rows)
    pq.write_table(pq_tbl, output_dir / "qc_sample_instances.parquet", compression="zstd")
    with (output_dir / "qc_sample_instances.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    manifest = {
        "schema_version": schema_version,
        "preprocessing_version": preprocessing_version,
        "component_filtering_strategy": filtering_strategy,
        "boundary_expansion_strategy": expansion_strategy,
        "zero_dinov2": filtering_strategy == "C0",
        "storage_layout": "native_tight_rect_v1",
        "master_seed": 42,
        "seed_algorithm": "sha256_seed_v1",
        "stage_a_seed": stage_a_seed,
        "stage_b_seed": stage_b_seed,
        "stage_a_pool_size": len(pool_records),
        "stage_a_stratum_draws": stage_a_stratum_draws,
        "stage_b_selected_count": len(selected_final),
        "observed_pool_stratum_counts": dict(sorted(pool_stratum_counts.items())),
        "selected_stratum_counts": dict(sorted(selected_stratum_counts.items())),
        "auto_excluded_count": 0,
        "manual_review_performed": False,
        "visual_contact_sheets": visuals,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    quant_summary = {
        "schema_version": schema_version,
        "preprocessing_version": preprocessing_version,
        "component_filtering_strategy": filtering_strategy,
        "boundary_expansion_strategy": expansion_strategy,
        "zero_dinov2": filtering_strategy == "C0",
        "stage_a_pool": _summary_stats(pool_records),
        "stage_b_selected_sample": _summary_stats(selected_final),
        "observed_pool_stratum_counts": dict(sorted(pool_stratum_counts.items())),
        "selected_stratum_counts": dict(sorted(selected_stratum_counts.items())),
        "auto_excluded_count": 0,
        "manual_review_performed": False,
    }
    write(output_dir / "qc_sample_manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    write(output_dir / "qc_quantitative_summary.json", (json.dumps(quant_summary, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"stage_a_pool": len(pool_records), "stage_b_selected": len(selected_final), "output_dir": str(output_dir)}, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/production.yaml"))
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--pool-size", type=int, default=200)
    parser.add_argument("--target-sample-size", type=int, default=84)
    args = parser.parse_args(argv)
    for value in vars(args).values():
        if isinstance(value, Path):
            live_path(value)
    run_qc_sample(
        config_path=args.config,
        analysis_dir=args.analysis_dir,
        output_dir=args.output_dir,
        pool_size=args.pool_size,
        target_sample_size=args.target_sample_size,
    )


if __name__ == "__main__":
    main()
