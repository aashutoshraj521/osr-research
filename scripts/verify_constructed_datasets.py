"""Post-construction audit & reconciliation gate for ImageNet-BBox and ImageNet-Instance-Foreground (§23).

Verifies both permanent datasets built under ``src/build.py``:
- Reconciles every eligible source and target bounding box against verified inputs.
- Checks image, XML, PNG, and packed-mask integrity, exact centering, and black-pixel rules.
- Reports per-class distributions, multi-instance histograms, duplicate/quarantine counts,
  QC flag counts, disk usage, duration, and throughput.
- Fails closed on any integrity mismatch or incomplete production state.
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
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys

SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from storage import load_instance_rgb_and_mask, unpack_mask  # noqa: E402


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


def verify_constructed_datasets(
    *,
    config_path: Path | str = Path("D:/osr_v12.yaml"),
    dataset_root: Path | str | None = None,
    smoke: bool = False,
    sample_check_limit: int | None = 500,
    full_pixel_check: bool = False,
) -> dict[str, Any]:
    """Audit and reconcile constructed ImageNet-BBox and ImageNet-Instance-Foreground datasets."""
    cfg_path = Path(config_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if dataset_root is not None:
        root = Path(dataset_root).resolve()
    else:
        dest = Path(cfg["destination"]).resolve()
        root = (dest / cfg.get("smoke_dir", "smoke-v1.2")) if smoke else dest

    bbox_dir = root / "ImageNet-BBox"
    fg_dir = root / "ImageNet-Instance-Foreground"
    errors: list[str] = []

    required_files = [
        bbox_dir / "metadata" / "source_manifest.parquet",
        bbox_dir / "metadata" / "bounding_box_manifest.parquet",
        bbox_dir / "metadata" / "class_mapping.json",
        fg_dir / "annotations" / "metadata.parquet",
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

    src_tbl = pq.read_table(bbox_dir / "metadata" / "source_manifest.parquet")
    box_tbl = pq.read_table(bbox_dir / "metadata" / "bounding_box_manifest.parquet")
    fg_tbl = pq.read_table(fg_dir / "annotations" / "metadata.parquet")
    repro = json.loads((fg_dir / "reports" / "REPRODUCIBILITY_MANIFEST.json").read_text(encoding="utf-8"))
    centring_rows = _read_csv_rows(fg_dir / "reports" / "CENTRING_VERIFICATION.csv")
    failed_rows = _read_csv_rows(fg_dir / "reports" / "FAILED_INSTANCES.csv")
    excluded_rows = _read_csv_rows(fg_dir / "reports" / "EXCLUDED_IMAGES.csv")
    split_train = _read_csv_rows(fg_dir / "splits" / "train.csv")
    split_val = _read_csv_rows(fg_dir / "splits" / "validation.csv")

    src_rows = src_tbl.to_pylist()
    box_rows = box_tbl.to_pylist()
    fg_rows = fg_tbl.to_pylist()

    src_ids = {r["source_image_id"]: r for r in src_rows}
    box_ids = {r["instance_id"]: r for r in box_rows}
    fg_ids = {r["instance_id"]: r for r in fg_rows}

    if len(src_ids) != len(src_rows):
        errors.append("Duplicate source_image_id in ImageNet-BBox source_manifest.parquet")
    if len(box_ids) != len(box_rows):
        errors.append("Duplicate instance_id in ImageNet-BBox bounding_box_manifest.parquet")
    if len(fg_ids) != len(fg_rows):
        errors.append("Duplicate instance_id in ImageNet-Instance-Foreground metadata.parquet")

    # Source-to-instance FK consistency and 1:1 reconciliation between processed boxes and metadata rows
    missing_in_fg = set(box_ids) - set(fg_ids)
    extra_in_fg = set(fg_ids) - set(box_ids)
    if missing_in_fg:
        errors.append(f"{len(missing_in_fg)} bounding boxes missing in foreground metadata")
    if extra_in_fg:
        errors.append(f"{len(extra_in_fg)} foreground rows missing in bounding_box_manifest")

    fk_mismatches = 0
    for iid, r in fg_ids.items():
        sid = r["source_image_id"]
        if sid not in src_ids:
            fk_mismatches += 1
        elif src_ids[sid]["split"] != r["source_split"] or src_ids[sid]["wnid"] != r["wnid"]:
            fk_mismatches += 1
    if fk_mismatches:
        errors.append(f"{fk_mismatches} source-to-instance FK/split/WNID mismatches")

    # Expected inventory reconciliation
    expected_sources = None
    expected_boxes = None
    if not smoke:
        inv_path = cfg.get("verified_inventory")
        if inv_path and Path(inv_path).is_file():
            inv = json.loads(Path(inv_path).read_text(encoding="utf-8"))
            tr_c = inv.get("train", {})
            va_c = inv.get("validation", {})
            expected_sources = int(tr_c.get("eligible_images", 523115)) + int(va_c.get("eligible_images", 49921))
            expected_boxes = int(tr_c.get("eligible_boxes", 592214)) + int(va_c.get("eligible_boxes", 80364))
        else:
            expected_sources = 573036
            expected_boxes = 672578
        if len(src_rows) < expected_sources:
            errors.append(f"Stored source count {len(src_rows)} < expected verified eligible {expected_sources}")
        if len(box_rows) < expected_boxes:
            errors.append(f"Processed bbox count {len(box_rows)} < expected verified eligible {expected_boxes}")

    # Distribution & QC summaries
    class_counts: Counter[str] = Counter()
    multi_instance_hist: Counter[int] = Counter()
    qc_status_counts: Counter[str] = Counter()
    qc_flag_counts: Counter[str] = Counter()
    disposition_counts: Counter[str] = Counter()
    duplicate_candidates = 0
    quarantined_sources = 0

    src_box_counts: Counter[str] = Counter(r["source_image_id"] for r in box_rows)
    for r in src_rows:
        cnt = src_box_counts[r["source_image_id"]]
        multi_instance_hist[cnt] += 1
        if r.get("error"):
            quarantined_sources += 1

    nonempty_rows = []
    empty_or_rejected = 0
    failed_count = 0
    for r in fg_rows:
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
        if r.get("final_image_path") and int(r.get("foreground_pixel_count", 0)) > 0:
            nonempty_rows.append(r)
        else:
            empty_or_rejected += 1

    # Integrity & centering & foreground preservation check on nonempty instances
    rows_to_check = nonempty_rows if full_pixel_check or sample_check_limit is None else nonempty_rows[:sample_check_limit]
    integrity_errors = 0
    centering_errors = 0
    black_bg_errors = 0
    bbox_file_errors = 0
    checked_sources: set[str] = set()

    for r in rows_to_check:
        sid = r["source_image_id"]
        if sid not in checked_sources:
            checked_sources.add(sid)
            src_img = bbox_dir / r["bbox_image_path"]
            src_xml = bbox_dir / r["bbox_annotation_path"]
            if not src_img.is_file() or not src_xml.is_file():
                bbox_file_errors += 1
            elif _sha256_file(src_img) != r["source_image_sha256"] or _sha256_file(src_xml) != r["source_xml_sha256"]:
                bbox_file_errors += 1

        try:
            rgb, mask = load_instance_rgb_and_mask(fg_dir, r, verify_hashes=True)
        except Exception:
            integrity_errors += 1
            continue

        s = int(r["canvas_size"])
        ch, cw = int(r["crop_h"]), int(r["crop_w"])
        pt, pl = int(r["pad_top"]), int(r["pad_left"])
        pb, pr = int(r["pad_bottom"]), int(r["pad_right"])
        if rgb.shape != (s, s, 3) or mask.shape != (s, s):
            centering_errors += 1
        elif pt != (s - ch) // 2 or pl != (s - cw) // 2 or (pt + ch + pb) != s or (pl + cw + pr) != s:
            centering_errors += 1
        elif int(mask[pt : pt + ch, pl : pl + cw].sum()) != int(mask.sum()):
            centering_errors += 1
        if int(mask.sum()) != int(r["foreground_pixel_count"]):
            integrity_errors += 1
        if bool(rgb[~mask].any()):
            black_bg_errors += 1

    centring_csv_bad = sum(1 for row in centring_rows if str(row.get("exact_alignment")).lower() != "true")
    if bbox_file_errors or integrity_errors or centering_errors or black_bg_errors or centring_csv_bad:
        errors.append(
            f"Integrity failures: bbox_files={bbox_file_errors}, png_mask={integrity_errors}, "
            f"centering={centering_errors}, non_black_bg={black_bg_errors}, centring_csv_bad={centring_csv_bad}"
        )

    # Storage & throughput telemetry
    bbox_bytes = _dir_bytes(bbox_dir)
    fg_bytes = _dir_bytes(fg_dir)
    state_bytes = os.path.getsize(root / "state.sqlite") if (root / "state.sqlite").is_file() else 0
    duration_s = float(repro.get("seconds", 0.0) or 0.0)
    throughput_boxes_s = (len(fg_rows) / duration_s) if duration_s > 0 else None

    active_train_cnt = len(split_train)
    active_val_cnt = len(split_val)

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
        "dataset_root": str(root),
        "run_id": repro.get("run_id"),
        "expected_eligible_sources": expected_sources,
        "stored_original_sources": len(src_rows),
        "expected_eligible_boxes": expected_boxes,
        "bounding_boxes_processed": len(box_rows),
        "foreground_metadata_rows": len(fg_rows),
        "successful_nonempty_foreground_instances": len(nonempty_rows),
        "empty_or_rejected_foreground_instances": empty_or_rejected,
        "failed_instances": max(failed_count, len(failed_rows)),
        "excluded_images_csv_rows": len(excluded_rows),
        "active_split_rows": {"train": active_train_cnt, "validation": active_val_cnt},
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
            "mode": "full" if (full_pixel_check or sample_check_limit is None) else f"sample_{len(rows_to_check)}",
            "checked_instances": len(rows_to_check),
            "bbox_file_errors": bbox_file_errors,
            "png_mask_errors": integrity_errors,
            "centering_errors": centering_errors,
            "non_black_outside_mask_errors": black_bg_errors,
            "centring_csv_mismatch_rows": centring_csv_bad,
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
    parser.add_argument("--config", type=Path, default=Path("D:/osr_v12.yaml"))
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full-pixel-check", action="store_true")
    parser.add_argument("--sample-limit", type=int, default=500)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    result = verify_constructed_datasets(
        config_path=args.config,
        dataset_root=args.dataset_root,
        smoke=args.smoke,
        sample_check_limit=None if args.full_pixel_check else args.sample_limit,
        full_pixel_check=args.full_pixel_check,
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
