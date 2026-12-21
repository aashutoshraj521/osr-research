"""Post-construction audit & reconciliation gate for ImageNet-BBox and ImageNet-Instance-Foreground (§23).

Verifies both permanent datasets built under ``src/build.py`` across schema ``1.3.0``
(native tight rectangular) and legacy schema ``1.2.0`` (centered square):
- Streams Parquet manifests in bounded-memory batches via ``pyarrow.parquet.ParquetFile``.
- Reconciles every eligible source and target bounding box against verified inputs.
- Reconstructs foreground RGB pixels directly from decoded original source images and
  asserts zero pixel loss, black non-foreground pixels, tight crop bounds, and no
  external padding in schema 1.3.0.
- Verifies all-failed-instances source preservation, active split CSVs vs metadata
  dispositions, exact per-split counts (523,115 / 592,214 train; 49,921 / 80,364 val),
  and audited identity reconciliation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import torch  # noqa: F401 — import torch before numpy/pyarrow on Windows (prevents c10.dll WinError 1114)
import numpy as np
import pyarrow.parquet as pq
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys

SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from storage import decode, load_instance_rgb_and_mask  # noqa: E402

EXPECTED_TRAIN_SOURCES = 523_115
EXPECTED_TRAIN_BOXES = 592_214
EXPECTED_VAL_SOURCES = 49_921
EXPECTED_VAL_BOXES = 80_364
EXPECTED_TOTAL_SOURCES = EXPECTED_TRAIN_SOURCES + EXPECTED_VAL_SOURCES  # 573,036
EXPECTED_TOTAL_BOXES = EXPECTED_TRAIN_BOXES + EXPECTED_VAL_BOXES  # 672,578

DEFAULT_ANALYSIS_DIR = Path("D:/OSR-Datasets-v1.2-analysis")

_NULL_SQUARE_FIELDS_V13 = (
    "canvas_size",
    "pad_top",
    "pad_bottom",
    "pad_left",
    "pad_right",
    "dx",
    "dy",
)

_NULL_EMPTY_FIELDS_V13 = (
    "crop_bbox_xyxy",
    "crop_x0",
    "crop_y0",
    "crop_w",
    "crop_h",
    "stored_height",
    "stored_width",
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


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _dir_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _stream_parquet_column_set(path: Path, col_name: str, batch_size: int = 8192) -> set[str]:
    out: set[str] = set()
    with pq.ParquetFile(path) as pf:
        for batch in pf.iter_batches(batch_size=batch_size, columns=[col_name]):
            out.update(batch.column(col_name).to_pylist())
    return out


def verify_constructed_datasets(
    *,
    config_path: Path | str = Path("D:/osr_v13.yaml"),
    dataset_root: Path | str | None = None,
    smoke: bool = False,
    sample_check_limit: int | None = 500,
    full_pixel_check: bool = False,
    analysis_dir: Path | str | None = DEFAULT_ANALYSIS_DIR,
) -> dict[str, Any]:
    """Audit and reconcile constructed ImageNet-BBox and ImageNet-Instance-Foreground datasets."""
    cfg_path = Path(config_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if dataset_root is not None:
        root = Path(dataset_root).resolve()
    else:
        dest = Path(cfg["destination"]).resolve()
        pv = str(cfg.get("preprocessing_version", ""))
        strat = str(cfg.get("component_filtering_strategy", ""))
        if pv == "1.3" or strat == "C0":
            default_smoke_dir = "smoke-v1.3-c0"
        elif str(cfg.get("schema_version", "1.2.0")) == "1.3.0":
            default_smoke_dir = "smoke-v1.3"
        else:
            default_smoke_dir = "smoke-v1.2"
        root = (dest / str(cfg.get("smoke_dir", default_smoke_dir))) if smoke else dest

    bbox_dir = root / "ImageNet-BBox"
    fg_dir = root / "ImageNet-Instance-Foreground"
    errors: list[str] = []

    src_pq_path = bbox_dir / "metadata" / "source_manifest.parquet"
    box_pq_path = bbox_dir / "metadata" / "bounding_box_manifest.parquet"
    fg_pq_path = fg_dir / "annotations" / "metadata.parquet"

    required_files = [
        src_pq_path,
        box_pq_path,
        bbox_dir / "metadata" / "class_mapping.json",
        fg_pq_path,
        fg_dir / "reports" / "REPRODUCIBILITY_MANIFEST.json",
        fg_dir / "reports" / "CENTRING_VERIFICATION.csv",
    ]
    for req in required_files:
        if not req.is_file():
            errors.append(f"Missing required artifact: {req}")

    if errors:
        return {
            "status": "INCOMPLETE_OR_MISSING",
            "smoke": bool(smoke),
            "dataset_root": str(root),
            "passed": False,
            "errors": errors,
        }

    repro = json.loads((fg_dir / "reports" / "REPRODUCIBILITY_MANIFEST.json").read_text(encoding="utf-8"))
    centring_rows = _read_csv_rows(fg_dir / "reports" / "CENTRING_VERIFICATION.csv")
    rect_csv_path = fg_dir / "reports" / "RECTANGULAR_CROP_VERIFICATION.csv"
    rect_rows = _read_csv_rows(rect_csv_path) if rect_csv_path.is_file() else None
    failed_rows = _read_csv_rows(fg_dir / "reports" / "FAILED_INSTANCES.csv")
    excluded_rows = _read_csv_rows(fg_dir / "reports" / "EXCLUDED_IMAGES.csv")
    source_stats_rows = _read_csv_rows(fg_dir / "reports" / "SOURCE_DATASET_STATISTICS.csv")
    split_train = _read_csv_rows(fg_dir / "splits" / "train.csv")
    split_val = _read_csv_rows(fg_dir / "splits" / "validation.csv")

    # 1. Stream source_manifest.parquet
    # Keep compact tuple per source: (split, wnid, image_rel, xml_rel, sha, xml_sha)
    src_info: dict[str, tuple[str, str, str, str, str, str]] = {}
    src_total_rows = 0
    src_split_counts: Counter[str] = Counter()
    quarantined_sources = 0
    src_dup_ids = 0
    missing_src_files = 0
    with pq.ParquetFile(src_pq_path) as pf_src:
        for batch in pf_src.iter_batches(
            batch_size=8192,
            columns=["source_image_id", "split", "wnid", "image", "xml", "sha", "xml_sha", "error"],
        ):
            for r in batch.to_pylist():
                src_total_rows += 1
                sid = r["source_image_id"]
                if sid in src_info:
                    src_dup_ids += 1
                sp = r["split"]
                src_split_counts[sp] += 1
                src_info[sid] = (sp, r["wnid"], r["image"], r["xml"], r["sha"], r["xml_sha"])
                if r.get("error"):
                    quarantined_sources += 1
                if not (bbox_dir / r["image"]).is_file() or not (bbox_dir / r["xml"]).is_file():
                    missing_src_files += 1

    if src_dup_ids:
        errors.append(f"Duplicate source_image_id ({src_dup_ids}) in ImageNet-BBox source_manifest.parquet")
    if missing_src_files:
        errors.append(f"{missing_src_files} source_manifest entries missing JPEG or XML files in ImageNet-BBox")

    # 2. Stream bounding_box_manifest.parquet
    box_ids: set[str] = set()
    box_total_rows = 0
    box_dup_ids = 0
    box_split_counts: Counter[str] = Counter()
    src_box_counts: Counter[str] = Counter()
    box_fk_mismatches = 0
    with pq.ParquetFile(box_pq_path) as pf_box:
        for batch in pf_box.iter_batches(
            batch_size=8192,
            columns=["instance_id", "source_image_id", "split", "wnid"],
        ):
            for r in batch.to_pylist():
                box_total_rows += 1
                iid = r["instance_id"]
                if iid in box_ids:
                    box_dup_ids += 1
                box_ids.add(iid)
                sid = r["source_image_id"]
                src_box_counts[sid] += 1
                box_split_counts[r["split"]] += 1
                s_rec = src_info.get(sid)
                if s_rec is None or s_rec[0] != r["split"] or s_rec[1] != r["wnid"]:
                    box_fk_mismatches += 1

    if box_dup_ids:
        errors.append(f"Duplicate instance_id ({box_dup_ids}) in ImageNet-BBox bounding_box_manifest.parquet")
    if box_fk_mismatches:
        errors.append(f"{box_fk_mismatches} bounding_box_manifest FK/split/WNID mismatches")

    # All-failed-instances source preservation check: every source in source_manifest must have >=1 box
    sources_without_boxes = [sid for sid in src_info if src_box_counts[sid] < 1]
    if sources_without_boxes:
        errors.append(f"{len(sources_without_boxes)} sources in source_manifest have 0 boxes in bounding_box_manifest")

    multi_instance_hist: Counter[int] = Counter()
    for sid in src_info:
        multi_instance_hist[src_box_counts[sid]] += 1

    # 3. Stream metadata.parquet WITHOUT mask_packed for schema, IDs, counts, splits, and CSV reconciliation
    fg_ids: set[str] = set()
    fg_total_rows = 0
    fg_dup_ids = 0
    fk_mismatches = 0
    class_counts: Counter[str] = Counter()
    qc_status_counts: Counter[str] = Counter()
    qc_flag_counts: Counter[str] = Counter()
    disposition_counts: Counter[str] = Counter()
    schema_versions_seen: set[str] = set()
    preprocessing_versions_seen: set[str] = set()
    filtering_strategies_seen: set[str] = set()
    storage_layouts_seen: set[str] = set()
    duplicate_candidates = 0
    nonempty_count = 0
    empty_or_rejected = 0
    failed_count = 0
    v13_metadata_errors = 0
    c0_invariant_errors = 0
    empty_invariant_errors = 0

    active_expected: dict[str, tuple[str, str, str]] = {}
    centring_expected: dict[str, tuple[str, int]] = {}
    rect_expected: dict[str, tuple[int, int, int, int, int]] = {}
    source_nonempty_counts: Counter[str] = Counter()

    with pq.ParquetFile(fg_pq_path) as pf_meta:
        meta_schema_names = set(pf_meta.schema_arrow.names)
        has_storage_layout_col = "storage_layout" in meta_schema_names
        has_stored_dims_cols = "stored_height" in meta_schema_names and "stored_width" in meta_schema_names
        light_cols = [c for c in pf_meta.schema_arrow.names if c != "mask_packed"]
        for batch in pf_meta.iter_batches(batch_size=8192, columns=light_cols):
            for r in batch.to_pylist():
                fg_total_rows += 1
                iid = r["instance_id"]
                if iid in fg_ids:
                    fg_dup_ids += 1
                fg_ids.add(iid)

                sid = r["source_image_id"]
                s_rec = src_info.get(sid)
                if s_rec is None:
                    fk_mismatches += 1
                else:
                    if (
                        s_rec[0] != r["source_split"]
                        or s_rec[1] != r["wnid"]
                        or s_rec[2] != r["bbox_image_path"]
                        or s_rec[3] != r["bbox_annotation_path"]
                        or s_rec[4] != r["source_image_sha256"]
                        or s_rec[5] != r["source_xml_sha256"]
                    ):
                        fk_mismatches += 1

                sv = str(r.get("schema_version", "1.2.0"))
                schema_versions_seen.add(sv)
                pv = str(r.get("preprocessing_version", "1.2"))
                preprocessing_versions_seen.add(pv)
                strat = str(r.get("component_filtering_strategy") or ("C0" if pv == "1.3" else "C2"))
                filtering_strategies_seen.add(strat)
                if has_storage_layout_col:
                    storage_layouts_seen.add(str(r.get("storage_layout")))

                if pv == "1.3":
                    sim_scores = dict(r.get("component_similarity_scores") or {})
                    rej_reasons = dict(r.get("component_rejection_reasons") or {})
                    rej_ids = list(r.get("rejected_component_ids") or [])
                    flags_list = list(r.get("qc_flags") or [])
                    if (
                        r.get("component_filtering_strategy") != "C0"
                        or r.get("boundary_expansion_strategy") != "D_adapt"
                        or r.get("feature_extractor_architecture") != "none"
                        or r.get("feature_extractor_checkpoint") != "none"
                        or r.get("similarity_threshold") is not None
                        or len(sim_scores) != 0
                        or len(rej_reasons) != 0
                        or len(rej_ids) != 0
                        or int(r["component_filtered_mask_area_px"]) != int(r["raw_mask_area_px"])
                        or "SIMILARITY_UNCERTAIN" in flags_list
                    ):
                        c0_invariant_errors += 1
                elif pv == "1.2":
                    if r.get("component_filtering_strategy") not in (None, "C2"):
                        c0_invariant_errors += 1

                class_counts[r["wnid"]] += 1
                qc_status_counts[str(r.get("qc_status"))] += 1
                disp = str(r.get("disposition"))
                disposition_counts[disp] += 1
                if r.get("is_duplicate_candidate"):
                    duplicate_candidates += 1
                for flag in (r.get("qc_flags") or []):
                    qc_flag_counts[str(flag)] += 1
                if r.get("extraction_failure_reason"):
                    failed_count += 1

                is_nonempty = bool(r.get("final_image_path")) and int(r.get("expanded_mask_area_px", 0)) > 0
                if is_nonempty:
                    nonempty_count += 1
                    source_nonempty_counts[sid] += 1
                    ch = int(r["crop_h"])
                    cw = int(r["crop_w"])
                    fg_px = int(r["foreground_pixel_count"])
                    if sv == "1.3.0":
                        if (
                            not has_storage_layout_col
                            or r.get("storage_layout") != "native_tight_rect_v1"
                            or not has_stored_dims_cols
                            or r.get("stored_height") != ch
                            or r.get("stored_width") != cw
                            or int(r["mask_height"]) != ch
                            or int(r["mask_width"]) != cw
                            or any(r.get(k) is not None for k in _NULL_SQUARE_FIELDS_V13)
                            or int(r["background_pixel_count"]) != ch * cw - fg_px
                        ):
                            v13_metadata_errors += 1
                        centring_expected[iid] = (f"{ch}x{cw}", fg_px)
                        rect_expected[iid] = (cw, ch, int(r["stored_width"]), int(r["stored_height"]), fg_px)
                    else:
                        cs = int(r["canvas_size"])
                        if (
                            int(r["mask_height"]) != cs
                            or int(r["mask_width"]) != cs
                            or int(r["background_pixel_count"]) != cs * cs - fg_px
                        ):
                            v13_metadata_errors += 1
                        centring_expected[iid] = (str(cs), fg_px)

                    is_active = bool(r.get("active_membership"))
                    if disp in ("PASS", "FLAGGED_FOR_REVIEW"):
                        if not is_active:
                            v13_metadata_errors += 1
                        active_expected[iid] = (r["source_split"], r["wnid"], r["final_image_path"])
                    elif is_active:
                        v13_metadata_errors += 1
                else:
                    empty_or_rejected += 1
                    if (
                        disp != "REJECTED"
                        or str(r.get("qc_status")) != "REJECTED"
                        or bool(r.get("active_membership"))
                        or int(r.get("foreground_pixel_count", 0)) != 0
                        or int(r.get("background_pixel_count", 0)) != 0
                    ):
                        empty_invariant_errors += 1
                    if sv == "1.3.0":
                        if (
                            not has_storage_layout_col
                            or r.get("storage_layout") != "native_tight_rect_v1"
                            or any(r.get(k) is not None for k in _NULL_EMPTY_FIELDS_V13)
                        ):
                            empty_invariant_errors += 1

    if fg_dup_ids:
        errors.append(f"Duplicate instance_id ({fg_dup_ids}) in ImageNet-Instance-Foreground metadata.parquet")
    if len(schema_versions_seen) > 1:
        errors.append(f"Mixed schema_version values in metadata.parquet: {sorted(schema_versions_seen)}")
    detected_schema_version = next(iter(schema_versions_seen)) if schema_versions_seen else str(cfg.get("schema_version", "1.2.0"))
    if v13_metadata_errors:
        errors.append(f"{v13_metadata_errors} metadata rows violated schema {detected_schema_version} invariants")
    if c0_invariant_errors:
        errors.append(f"{c0_invariant_errors} metadata rows violated C0/preprocessing_version invariants")
    if empty_invariant_errors:
        errors.append(f"{empty_invariant_errors} empty/rejected rows violated REJECTED/null-field invariants")

    missing_in_fg = box_ids - fg_ids
    extra_in_fg = fg_ids - box_ids
    if missing_in_fg:
        errors.append(f"{len(missing_in_fg)} bounding boxes missing in foreground metadata")
    if extra_in_fg:
        errors.append(f"{len(extra_in_fg)} foreground rows missing in bounding_box_manifest")
    if fk_mismatches:
        errors.append(f"{fk_mismatches} source-to-instance FK/split/WNID/digest mismatches")

    # 4. Active split CSV reconciliation against metadata & dispositions
    split_errors: list[str] = []
    seen_split_ids: set[str] = set()
    observed_split_rows = 0
    for split_name, csv_rows in (("train", split_train), ("validation", split_val)):
        for row in csv_rows:
            observed_split_rows += 1
            iid = row.get("instance_id", "")
            if iid in seen_split_ids:
                split_errors.append(f"Duplicate instance_id {iid!r} in splits/{split_name}.csv")
                continue
            seen_split_ids.add(iid)
            exp = active_expected.get(iid)
            if exp is None:
                split_errors.append(f"Non-active/duplicate/quarantine/rejected instance {iid!r} present in splits/{split_name}.csv")
                continue
            exp_split, exp_wnid, exp_img = exp
            if exp_split != split_name or row.get("wnid") != exp_wnid or row.get("image") != exp_img:
                split_errors.append(f"Split CSV mismatch for {iid!r} in splits/{split_name}.csv")

    missing_from_splits = set(active_expected) - seen_split_ids
    if missing_from_splits:
        split_errors.append(f"{len(missing_from_splits)} active instances missing from splits/*.csv")
    if split_errors:
        errors.append(f"Split reconciliation errors ({len(split_errors)}): sample={split_errors[:5]}")

    # 5. All-failed-instances source preservation (verify JPEG/XML SHA-256 for sources with 0 nonempty outputs)
    all_failed_source_ids = [sid for sid in src_info if source_nonempty_counts[sid] == 0]
    all_failed_source_sha_errors = 0
    for sid in all_failed_source_ids:
        _, _, img_rel, xml_rel, exp_sha, exp_xml_sha = src_info[sid]
        if _sha256_file(bbox_dir / img_rel) != exp_sha or _sha256_file(bbox_dir / xml_rel) != exp_xml_sha:
            all_failed_source_sha_errors += 1
    if all_failed_source_sha_errors:
        errors.append(f"{all_failed_source_sha_errors} all-failed/empty-mask sources failed ImageNet-BBox SHA-256 check")

    # 6. Production exact per-split count & identity reconciliation
    active_train_cnt = len(split_train)
    active_val_cnt = len(split_val)
    dup_disp_cnt = disposition_counts.get("duplicate", 0)
    quar_disp_cnt = disposition_counts.get("quarantine", 0)
    expected_sources: int | None = None
    expected_boxes: int | None = None
    identity_reconciliation: dict[str, Any] = {"mode": "smoke" if smoke else "unverified"}

    if not smoke:
        expected_sources = EXPECTED_TOTAL_SOURCES
        expected_boxes = EXPECTED_TOTAL_BOXES
        train_src_cnt = src_split_counts.get("train", 0)
        val_src_cnt = src_split_counts.get("validation", 0)
        train_box_cnt = box_split_counts.get("train", 0)
        val_box_cnt = box_split_counts.get("validation", 0)

        if train_src_cnt != EXPECTED_TRAIN_SOURCES:
            errors.append(f"Train source count {train_src_cnt} != expected {EXPECTED_TRAIN_SOURCES}")
        if train_box_cnt != EXPECTED_TRAIN_BOXES:
            errors.append(f"Train box count {train_box_cnt} != expected {EXPECTED_TRAIN_BOXES}")
        if val_src_cnt != EXPECTED_VAL_SOURCES:
            errors.append(f"Validation source count {val_src_cnt} != expected {EXPECTED_VAL_SOURCES}")
        if val_box_cnt != EXPECTED_VAL_BOXES:
            errors.append(f"Validation box count {val_box_cnt} != expected {EXPECTED_VAL_BOXES}")
        if src_total_rows != EXPECTED_TOTAL_SOURCES:
            errors.append(f"Stored source count {src_total_rows} != expected verified eligible {EXPECTED_TOTAL_SOURCES}")
        if box_total_rows != EXPECTED_TOTAL_BOXES:
            errors.append(f"Processed bbox count {box_total_rows} != expected verified eligible {EXPECTED_TOTAL_BOXES}")
        if fg_total_rows != box_total_rows:
            errors.append(f"Foreground metadata row count {fg_total_rows} != bbox count {box_total_rows}")
        if box_total_rows != nonempty_count + empty_or_rejected + failed_count:
            errors.append(
                f"Box accounting mismatch: valid_boxes={box_total_rows} != extracted({nonempty_count}) + empty({empty_or_rejected}) + failed({failed_count})"
            )
        if failed_count != 0 or len(failed_rows) != 0:
            errors.append(f"Non-zero failed instances: metadata={failed_count}, FAILED_INSTANCES.csv={len(failed_rows)}")
        if nonempty_count != active_train_cnt + active_val_cnt + dup_disp_cnt + quar_disp_cnt:
            errors.append(
                f"Extracted disposition mismatch: extracted={nonempty_count} != "
                f"active_train({active_train_cnt}) + active_val({active_val_cnt}) + duplicate({dup_disp_cnt}) + quarantine({quar_disp_cnt})"
            )

        # Audited eligible identity reconciliation
        a_dir = Path(analysis_dir) if analysis_dir is not None else None
        audited_files = (
            {
                "train_sources": a_dir / "train_eligible_sources.parquet",
                "train_boxes": a_dir / "train_eligible_boxes.parquet",
                "val_sources": a_dir / "val_eligible_sources.parquet",
                "val_boxes": a_dir / "val_eligible_boxes.parquet",
            }
            if a_dir is not None
            else {}
        )
        if audited_files and all(p.is_file() for p in audited_files.values()):
            aud_train_src = _stream_parquet_column_set(audited_files["train_sources"], "source_image_id")
            aud_val_src = _stream_parquet_column_set(audited_files["val_sources"], "source_image_id")
            aud_train_box = _stream_parquet_column_set(audited_files["train_boxes"], "instance_id")
            aud_val_box = _stream_parquet_column_set(audited_files["val_boxes"], "instance_id")

            actual_all_src = set(src_info.keys())
            aud_all_src = aud_train_src | aud_val_src
            aud_all_box = aud_train_box | aud_val_box

            missing_src_id = len(aud_all_src - actual_all_src)
            extra_src_id = len(actual_all_src - aud_all_src)
            missing_box_id = len(aud_all_box - box_ids)
            extra_box_id = len(box_ids - aud_all_box)
            if missing_src_id or extra_src_id or missing_box_id or extra_box_id:
                errors.append(
                    f"Audited eligible identity mismatch: missing_src={missing_src_id}, extra_src={extra_src_id}, "
                    f"missing_box={missing_box_id}, extra_box={extra_box_id}"
                )
            identity_reconciliation = {
                "mode": "audited_eligible_parquet",
                "analysis_dir": str(a_dir),
                "missing_sources": missing_src_id,
                "extra_sources": extra_src_id,
                "missing_boxes": missing_box_id,
                "extra_boxes": extra_box_id,
            }
        elif source_stats_rows:
            stat_eligible = {r["id"]: int(r["valid_boxes"]) for r in source_stats_rows if not r.get("exclusion")}
            stat_excluded = {r["id"] for r in source_stats_rows if r.get("exclusion")}
            excl_csv_ids = {r["id"] for r in excluded_rows}
            missing_src_id = len(set(stat_eligible) - set(src_info))
            extra_src_id = len(set(src_info) - set(stat_eligible))
            excl_diff = len(stat_excluded ^ excl_csv_ids)
            box_sum_diff = sum(stat_eligible.values()) - box_total_rows
            if missing_src_id or extra_src_id or excl_diff or box_sum_diff:
                errors.append(
                    f"SOURCE_DATASET_STATISTICS reconciliation mismatch: missing_src={missing_src_id}, "
                    f"extra_src={extra_src_id}, excluded_diff={excl_diff}, box_sum_diff={box_sum_diff}"
                )
            identity_reconciliation = {
                "mode": "source_dataset_statistics_csv",
                "missing_sources": missing_src_id,
                "extra_sources": extra_src_id,
                "excluded_diff": excl_diff,
                "box_sum_diff": box_sum_diff,
            }

    # 7. Streaming bounded-memory pixel, source-relative RGB reconstruction, tight-bounds, and mask checks
    target_check_count = nonempty_count if (full_pixel_check or sample_check_limit is None) else min(nonempty_count, sample_check_limit)
    checked_instances = 0
    integrity_errors = 0
    centering_errors = 0
    tight_bounds_errors = 0
    source_rgb_errors = 0
    black_bg_errors = 0
    bbox_file_errors = 0
    checked_sources: set[str] = set()

    # Single-source decoded RGB cache (O(1) image RAM across consecutive multi-box rows)
    last_sid: str | None = None
    last_rgb: np.ndarray | None = None

    with pq.ParquetFile(fg_pq_path) as pf_stream:
        for batch in pf_stream.iter_batches(batch_size=256):
            if checked_instances >= target_check_count:
                break
            for r in batch.to_pylist():
                if checked_instances >= target_check_count:
                    break
                if not (r.get("final_image_path") and int(r.get("expanded_mask_area_px", 0)) > 0):
                    continue

                checked_instances += 1
                sid = r["source_image_id"]
                src_img = bbox_dir / r["bbox_image_path"]
                src_xml = bbox_dir / r["bbox_annotation_path"]

                if sid not in checked_sources:
                    checked_sources.add(sid)
                    if not src_img.is_file() or not src_xml.is_file():
                        bbox_file_errors += 1
                    elif _sha256_file(src_img) != r["source_image_sha256"] or _sha256_file(src_xml) != r["source_xml_sha256"]:
                        bbox_file_errors += 1

                if sid != last_sid:
                    last_sid = sid
                    try:
                        last_rgb = decode(src_img.read_bytes())[0]
                    except Exception:
                        last_rgb = None
                        bbox_file_errors += 1

                try:
                    rgb, mask = load_instance_rgb_and_mask(fg_dir, r, verify_hashes=True)
                except Exception:
                    integrity_errors += 1
                    continue

                sv = str(r.get("schema_version", "1.2.0"))
                ch, cw = int(r["crop_h"]), int(r["crop_w"])
                cx0, cy0 = int(r["crop_x0"]), int(r["crop_y0"])
                orig_h, orig_w = int(r["orig_height"]), int(r["orig_width"])

                if sv == "1.3.0":
                    if rgb.shape != (ch, cw, 3) or mask.shape != (ch, cw):
                        centering_errors += 1
                    elif (
                        r.get("storage_layout") != "native_tight_rect_v1"
                        or r.get("stored_height") != ch
                        or r.get("stored_width") != cw
                        or int(r["mask_height"]) != ch
                        or int(r["mask_width"]) != cw
                        or any(r.get(k) is not None for k in _NULL_SQUARE_FIELDS_V13)
                    ):
                        centering_errors += 1
                    tight_mask = mask
                else:
                    s = int(r["canvas_size"])
                    pt, pl = int(r["pad_top"]), int(r["pad_left"])
                    pb, pr = int(r["pad_bottom"]), int(r["pad_right"])
                    if rgb.shape != (s, s, 3) or mask.shape != (s, s):
                        centering_errors += 1
                    elif pt != (s - ch) // 2 or pl != (s - cw) // 2 or (pt + ch + pb) != s or (pl + cw + pr) != s:
                        centering_errors += 1
                    elif int(mask[pt : pt + ch, pl : pl + cw].sum()) != int(mask.sum()):
                        centering_errors += 1
                    tight_mask = mask[pt : pt + ch, pl : pl + cw]

                if tight_mask.shape != (ch, cw) or not (
                    bool(tight_mask[0, :].any())
                    and bool(tight_mask[-1, :].any())
                    and bool(tight_mask[:, 0].any())
                    and bool(tight_mask[:, -1].any())
                ):
                    tight_bounds_errors += 1

                if int(mask.sum()) != int(r["foreground_pixel_count"]):
                    integrity_errors += 1
                if bool(rgb[~mask].any()):
                    black_bg_errors += 1

                # Source-relative RGB reconstruction check (preserving genuine (0,0,0) foreground pixels)
                if last_rgb is None or last_rgb.shape[:2] != (orig_h, orig_w):
                    source_rgb_errors += 1
                elif cx0 < 0 or cy0 < 0 or cx0 + cw > orig_w or cy0 + ch > orig_h or list(r["crop_bbox_xyxy"]) != [cx0, cy0, cx0 + cw, cy0 + ch]:
                    source_rgb_errors += 1
                else:
                    orig_crop = last_rgb[cy0 : cy0 + ch, cx0 : cx0 + cw]
                    fg_rect_rgb = rgb if sv == "1.3.0" else rgb[int(r["pad_top"]) : int(r["pad_top"]) + ch, int(r["pad_left"]) : int(r["pad_left"]) + cw]
                    if not np.array_equal(fg_rect_rgb[tight_mask], orig_crop[tight_mask]):
                        source_rgb_errors += 1

    last_rgb = None

    # 8. Validate CENTRING_VERIFICATION.csv (and RECTANGULAR_CROP_VERIFICATION.csv if present)
    centring_csv_bad = 0
    seen_centring: dict[str, dict[str, str]] = {}
    for row in centring_rows:
        iid = row.get("id", "")
        if iid in seen_centring:
            centring_csv_bad += 1
        seen_centring[iid] = row
        if str(row.get("exact_alignment")).lower() != "true":
            centring_csv_bad += 1
            continue
        exp_c = centring_expected.get(iid)
        if exp_c is None or row.get("size") != exp_c[0] or str(row.get("pixels")) != str(exp_c[1]):
            centring_csv_bad += 1
    if set(seen_centring) != set(centring_expected):
        centring_csv_bad += abs(len(seen_centring) - len(centring_expected)) + len(set(centring_expected) - set(seen_centring))

    rect_csv_bad = 0
    if detected_schema_version == "1.3.0" and nonempty_count > 0:
        if rect_rows is None:
            rect_csv_bad = nonempty_count
        else:
            seen_rect: set[str] = set()
            for row in rect_rows:
                iid = row.get("id", "")
                seen_rect.add(iid)
                exp_r = rect_expected.get(iid)
                if (
                    exp_r is None
                    or str(row.get("crop_w")) != str(exp_r[0])
                    or str(row.get("crop_h")) != str(exp_r[1])
                    or str(row.get("stored_width")) != str(exp_r[2])
                    or str(row.get("stored_height")) != str(exp_r[3])
                    or str(row.get("pixels")) != str(exp_r[4])
                    or str(row.get("tight_bounds_exact")).lower() != "true"
                ):
                    rect_csv_bad += 1
            if seen_rect != set(rect_expected):
                rect_csv_bad += len(seen_rect ^ set(rect_expected))

    if bbox_file_errors or integrity_errors or centering_errors or tight_bounds_errors or source_rgb_errors or black_bg_errors or centring_csv_bad or rect_csv_bad:
        errors.append(
            f"Integrity failures: bbox_files={bbox_file_errors}, png_mask={integrity_errors}, "
            f"centering={centering_errors}, tight_bounds={tight_bounds_errors}, source_rgb={source_rgb_errors}, "
            f"non_black_bg={black_bg_errors}, centring_csv_bad={centring_csv_bad}, rect_csv_bad={rect_csv_bad}"
        )

    # Storage & throughput telemetry
    bbox_bytes = _dir_bytes(bbox_dir)
    fg_bytes = _dir_bytes(fg_dir)
    state_bytes = os.path.getsize(root / "state.sqlite") if (root / "state.sqlite").is_file() else 0
    duration_s = float(repro.get("seconds", 0.0) or 0.0)
    throughput_boxes_s = (fg_total_rows / duration_s) if duration_s > 0 else None

    cls_counts_vals = list(class_counts.values())
    passed = len(errors) == 0
    return {
        "status": (
            ("SMOKE_VERIFIED" if smoke else "PRODUCTION_COMPLETE_AND_VERIFIED")
            if passed
            else ("SMOKE_FAILED" if smoke else "INCOMPLETE_OR_FAILED")
        ),
        "smoke": bool(smoke),
        "passed": passed,
        "schema_version": detected_schema_version,
        "preprocessing_versions": sorted(preprocessing_versions_seen),
        "component_filtering_strategies": sorted(filtering_strategies_seen),
        "storage_layouts": sorted(storage_layouts_seen) if storage_layouts_seen else ["centered_square_v1.2"],
        "dataset_root": str(root),
        "run_id": repro.get("run_id"),
        "expected_eligible_sources": expected_sources,
        "stored_original_sources": src_total_rows,
        "expected_eligible_boxes": expected_boxes,
        "bounding_boxes_processed": box_total_rows,
        "foreground_metadata_rows": fg_total_rows,
        "successful_nonempty_foreground_instances": nonempty_count,
        "empty_or_rejected_foreground_instances": empty_or_rejected,
        "failed_instances": max(failed_count, len(failed_rows)),
        "excluded_images_csv_rows": len(excluded_rows),
        "all_failed_source_count": len(all_failed_source_ids),
        "per_split_counts": {
            "train_sources": src_split_counts.get("train", 0),
            "train_boxes": box_split_counts.get("train", 0),
            "validation_sources": src_split_counts.get("validation", 0),
            "validation_boxes": box_split_counts.get("validation", 0),
        },
        "active_split_rows": {"train": active_train_cnt, "validation": active_val_cnt},
        "split_reconciliation": {
            "expected_active": len(active_expected),
            "observed_split_rows": observed_split_rows,
            "missing_from_splits": len(missing_from_splits),
            "error_count": len(split_errors),
        },
        "identity_reconciliation": identity_reconciliation,
        "class_distribution": {
            "num_classes": len(class_counts),
            "min_per_class": min(cls_counts_vals) if cls_counts_vals else 0,
            "max_per_class": max(cls_counts_vals) if cls_counts_vals else 0,
            "median_per_class": float(np.median(cls_counts_vals)) if cls_counts_vals else 0.0,
        },
        "multi_instance_source_histogram": {str(k): v for k, v in sorted(multi_instance_hist.items())},
        "duplicate_candidates": duplicate_candidates,
        "quarantined_or_error_sources": quarantined_sources,
        "qc_status_counts": dict(sorted(qc_status_counts.items())),
        "qc_flag_counts": dict(sorted(qc_flag_counts.items())),
        "disposition_counts": dict(sorted(disposition_counts.items())),
        "integrity_checks": {
            "mode": "full" if (full_pixel_check or sample_check_limit is None) else f"sample_{checked_instances}",
            "checked_instances": checked_instances,
            "bbox_file_errors": bbox_file_errors,
            "all_failed_source_sha_errors": all_failed_source_sha_errors,
            "png_mask_errors": integrity_errors,
            "centering_errors": centering_errors,
            "tight_bounds_errors": tight_bounds_errors,
            "source_rgb_reconstruction_errors": source_rgb_errors,
            "non_black_outside_mask_errors": black_bg_errors,
            "centring_csv_mismatch_rows": centring_csv_bad,
            "rect_csv_mismatch_rows": rect_csv_bad,
            "v13_metadata_invariant_errors": v13_metadata_errors,
            "c0_invariant_errors": c0_invariant_errors,
            "empty_invariant_errors": empty_invariant_errors,
            "fk_mismatches": fk_mismatches,
        },
        "storage_bytes": {
            "imagenet_bbox_bytes": bbox_bytes,
            "imagenet_foreground_bytes": fg_bytes,
            "state_sqlite_bytes": state_bytes,
            "total_dataset_bytes": bbox_bytes + fg_bytes + state_bytes,
        },
        "performance": {
            "duration_seconds": duration_s,
            "average_boxes_per_second": throughput_boxes_s,
            "bytes_per_source": repro.get("bytes_per_source"),
        },
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("D:/osr_c0_v13.yaml"))
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full-pixel-check", action="store_true")
    parser.add_argument("--sample-limit", type=int, default=500)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    result = verify_constructed_datasets(
        config_path=args.config,
        dataset_root=args.dataset_root,
        smoke=args.smoke,
        sample_check_limit=None if args.full_pixel_check else args.sample_limit,
        full_pixel_check=args.full_pixel_check,
        analysis_dir=args.analysis_dir,
    )
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n", encoding="utf-8")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
