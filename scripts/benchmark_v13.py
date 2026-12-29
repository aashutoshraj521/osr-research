"""Timed representative subset resource recalculation under schema 1.3.0 (C0 + D_adapt or legacy C2).

Samples ~128 real eligible sources spanning both ``ILSVRC2012_img_train.tar`` (nested
class tars) and ``ILSVRC2012_img_val.tar`` (flat tar), executes real extraction
+ Parquet/SQLite materialization + full-pixel audit in an isolated temp workspace,
measures per-stage timings, peak GPU VRAM, disk usage, and SQLite overhead,
projects full construction (573,036 sources / 672,578 boxes) & verification duration,
and enforces the hard 125 GPU-hour and NVMe disk-fit / >= 100 GiB reserve gates.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import tarfile
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch  # Import torch before numpy/pyarrow/cv2 on Windows (prevents c10.dll WinError 1114)
import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy.io import loadmat

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys

SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from workspace import live_path, check_config_paths
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import instance as instance_mod  # noqa: E402
from build import (  # noqa: E402
    _ensure_db_schema,
    build_methodology,
    duplicate_index,
    git,
    methodology_digest,
    resolve_methodology,
)
from capacity import estimate_storage  # noqa: E402
from instance import DEFAULT_SCHEMA_PATH, extract, review, verify  # noqa: E402
from reports import audit  # noqa: E402
from storage import ArchiveImage, decode, ingest, write  # noqa: E402
from verify_constructed_datasets import (  # noqa: E402
    EXPECTED_TOTAL_BOXES,
    EXPECTED_TOTAL_SOURCES,
    verify_constructed_datasets,
)
from vision import Models, expected_hashes, initialize, seed, sha  # noqa: E402

DEFAULT_ANALYSIS_DIR = Path("C:/OSR-Training/analysis/v1.2")
DEFAULT_C0_OUTPUT_PATH = Path("C:/OSR-Training/analysis/v1.3-c0/resource_recalc_v13_c0.json")
DEFAULT_C2_OUTPUT_PATH = Path("C:/OSR-Training/analysis/v1.3/resource_recalc_v13.json")
DEFAULT_OUTPUT_PATH = DEFAULT_C0_OUTPUT_PATH
MAX_GPU_HOURS = 125.0
MIN_REQUIRED_FREE_RESERVE_BYTES = 100 * 1024**3  # 100 GiB (107,374,182,400 bytes)


def _dir_sizes(root: Path) -> tuple[int, int]:
    total_logical = 0
    total_alloc = 0
    for p in root.rglob("*"):
        try:
            if p.is_file():
                sz = p.stat().st_size
                total_logical += sz
                total_alloc += ((sz + 4095) // 4096) * 4096
        except FileNotFoundError:
            pass
    return total_logical, total_alloc


def _load_classes(devkit_dir: Path) -> dict[str, list[Any]]:
    meta = loadmat(devkit_dir / "meta.mat", squeeze_me=True, struct_as_record=False)["synsets"]
    return {s.WNID: [int(s.ILSVRC2012_ID), str(s.words)] for s in meta if int(s.num_children) == 0}


def _select_benchmark_sources(
    analysis_dir: Path,
    *,
    train_count: int = 116,
    val_count: int = 12,
) -> list[dict[str, Any]]:
    b_seed = seed("benchmark_v13", run="v1.3", stream="subset")
    rng = np.random.Generator(np.random.PCG64(b_seed))
    selected: list[dict[str, Any]] = []

    for split_name, prefix, target_n in (
        ("train", "train", train_count),
        ("validation", "val", val_count),
    ):
        src_pq = analysis_dir / f"{prefix}_eligible_sources.parquet"
        if not src_pq.is_file():
            raise FileNotFoundError(f"Missing audited eligible source parquet: {src_pq}")
        rows = pq.read_table(src_pq, columns=["source_image_id", "wnid", "split", "height", "width", "num_boxes"]).to_pylist()
        # Sort deterministically by (capped box count, area bin, source_image_id) for systematic stratified sampling
        rows.sort(key=lambda r: (min(int(r["num_boxes"]), 4), (int(r["height"]) * int(r["width"])) // 50000, r["source_image_id"]))
        offset = float(rng.random())
        step = len(rows) / float(target_n)
        chosen_indices = [int((i + offset) * step) for i in range(target_n)]
        for idx in chosen_indices:
            r = rows[min(idx, len(rows) - 1)]
            selected.append(
                {
                    "source_image_id": r["source_image_id"],
                    "wnid": r["wnid"],
                    "split": split_name,
                    "num_boxes": int(r["num_boxes"]),
                }
            )
    return selected


def _index_selected_archive_images(
    archive_path: Path,
    split: str,
    target_stems: set[str],
) -> tuple[dict[str, ArchiveImage], float]:
    """Index ArchiveImage offsets in the official tar archive and measure tar index time."""
    t0 = time.perf_counter()
    needed_wnids = {s.split("_")[0] for s in target_stems} if split == "train" else set()
    found: dict[str, ArchiveImage] = {}
    with tarfile.open(archive_path, "r:") as outer:
        for member in outer:
            if not member.isfile():
                continue
            fname = Path(member.name.replace("\\", "/")).name
            if split == "validation":
                stem = Path(fname).stem
                if stem in target_stems:
                    found[stem] = ArchiveImage(archive_path, member.offset_data, member.size, fname)
                    if len(found) == len(target_stems):
                        break
            else:
                if not fname.endswith(".tar"):
                    continue
                wnid = fname[:-4]
                if wnid not in needed_wnids:
                    continue
                with outer.extractfile(member) as stream, tarfile.open(fileobj=stream, mode="r:") as inner:
                    for sub in inner:
                        if not sub.isfile():
                            continue
                        sub_name = Path(sub.name.replace("\\", "/")).name
                        stem = Path(sub_name).stem
                        if stem in target_stems:
                            found[stem] = ArchiveImage(archive_path, member.offset_data + sub.offset_data, sub.size, sub_name)
                            if len(found) == len(target_stems):
                                return found, time.perf_counter() - t0
    return found, time.perf_counter() - t0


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


class _TimedModels:
    def __init__(self, inner: Models, timings: dict[str, float]):
        self._inner = inner
        self._t = timings

    def encode(self, rgb: np.ndarray) -> None:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self._inner.encode(rgb)
        torch.cuda.synchronize()
        self._t["hq_sam2_encode_s"] += time.perf_counter() - t0

    def predict(self, box):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self._inner.predict(box)
        torch.cuda.synchronize()
        self._t["hq_sam2_predict_s"] += time.perf_counter() - t0
        return out

    def features(self, rgb, labels, order):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self._inner.features(rgb, labels, order)
        torch.cuda.synchronize()
        self._t["dinov2_features_s"] += time.perf_counter() - t0
        return out


def run_benchmark(
    *,
    config_path: Path = Path("configs/production.yaml"),
    analysis_dir: Path = DEFAULT_ANALYSIS_DIR,
    output_path: Path | None = DEFAULT_OUTPUT_PATH,
    train_count: int = 116,
    val_count: int = 12,
) -> dict[str, Any]:
    cfg = yaml.safe_load(live_path(config_path).read_text(encoding="utf-8"))
    check_config_paths(cfg)
    schema_version, preprocessing_version, filtering_strategy, expansion_strategy = resolve_methodology(cfg)
    methodology = build_methodology(schema_version, preprocessing_version, filtering_strategy, expansion_strategy)
    methodology_sha = methodology_digest(methodology)
    if schema_version != "1.3.0":
        raise ValueError(f"benchmark_v13 requires schema_version '1.3.0' in {config_path}")
    if cfg["reproducibility"]["master_seed"] != 42:
        raise ValueError("Master seed must be 42")

    from workspace import build_destination
    build_destination(cfg)
    initialize()
    active_weights = expected_hashes(filtering_strategy)
    for name, digest in active_weights.items():
        if sha(Path(cfg["weights"]) / name) != digest:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {name}")

    selected = _select_benchmark_sources(analysis_dir, train_count=train_count, val_count=val_count)
    classes = _load_classes(Path(cfg["devkit"]))
    train_stems = {r["source_image_id"] for r in selected if r["split"] == "train"}
    val_stems = {r["source_image_id"] for r in selected if r["split"] == "validation"}

    t_idx_start = time.perf_counter()
    train_imgs, train_idx_s = _index_selected_archive_images(Path(cfg["train_archive"]), "train", train_stems)
    val_imgs, val_idx_s = _index_selected_archive_images(Path(cfg["validation_archive"]), "validation", val_stems)
    if len(train_imgs) != len(train_stems) or len(val_imgs) != len(val_stems):
        raise ValueError("Failed to index all selected benchmark images from official TARs")
    archive_images = {**train_imgs, **val_imgs}
    tar_index_s = time.perf_counter() - t_idx_start

    work_parent = output_path.parent if output_path is not None else Path(cfg["destination"]).parent
    work_parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=work_parent, prefix="bench_v13_") as tmp_str:
        tmp = Path(tmp_str)
        xml_stage = tmp / "xml"
        xml_train = _extract_selected_xmls(Path(cfg["train_xml"]), train_stems, xml_stage / "train")
        xml_val = _extract_selected_xmls(Path(cfg["validation_xml"]), val_stems, xml_stage / "validation")
        if len(xml_train) != len(train_stems) or len(xml_val) != len(val_stems):
            raise ValueError("Failed to extract all selected benchmark XMLs from official archives")
        xml_paths = {**xml_train, **xml_val}

        root = tmp / "dataset"
        root.mkdir()
        a, b = root / "ImageNet-BBox", root / "ImageNet-Instance-Foreground"
        for folder in (a / "metadata", b / "annotations"):
            write(folder / "class_mapping.json", json.dumps(classes, sort_keys=True).encode("utf-8"))

        # Cold model load (measured separately from steady-state loop)
        torch.cuda.reset_peak_memory_stats()
        t_load0 = time.perf_counter()
        raw_models = Models(
            Path(cfg["repo"]).resolve(),
            Path(cfg["weights"]),
            filtering_strategy=filtering_strategy,
        )
        if filtering_strategy == "C0":
            assert raw_models.net is None, "DINOv2 model must be None under C0"
        torch.cuda.synchronize()
        cold_model_load_s = time.perf_counter() - t_load0

        # Warmup on one dummy/first validation image in separate scratch before timing
        warm_sid = sorted(val_stems)[0]
        warm_rgb = decode(val_imgs[warm_sid].read_bytes())[0]
        raw_models.encode(warm_rgb)
        raw_models.predict([10, 10, max(20, warm_rgb.shape[1] - 10), max(20, warm_rgb.shape[0] - 10)])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        timings = defaultdict(float)
        timed_models = _TimedModels(raw_models, timings)

        orig_filter_mask = instance_mod.filter_mask
        orig_pack_mask = instance_mod.pack_mask
        orig_unpack_mask = instance_mod.unpack_mask
        orig_reconstruct = instance_mod.reconstruct_native_mask
        orig_png = instance_mod.png

        def timed_filter_mask(*args, **kwargs):
            t0 = time.perf_counter()
            res = orig_filter_mask(*args, **kwargs)
            timings["filter_mask_total_s"] += time.perf_counter() - t0
            return res

        def timed_pack_mask(*args, **kwargs):
            t0 = time.perf_counter()
            res = orig_pack_mask(*args, **kwargs)
            timings["pack_mask_s"] += time.perf_counter() - t0
            return res

        def timed_unpack_mask(*args, **kwargs):
            t0 = time.perf_counter()
            res = orig_unpack_mask(*args, **kwargs)
            timings["pack_mask_roundtrip_s"] += time.perf_counter() - t0
            return res

        def timed_reconstruct(*args, **kwargs):
            t0 = time.perf_counter()
            res = orig_reconstruct(*args, **kwargs)
            timings["pack_mask_roundtrip_s"] += time.perf_counter() - t0
            return res

        def timed_png(*args, **kwargs):
            t0 = time.perf_counter()
            res = orig_png(*args, **kwargs)
            timings["png_write_verify_s"] += time.perf_counter() - t0
            return res

        db = sqlite3.connect(root / "state.sqlite")
        _ensure_db_schema(db)

        peak_sqlite_bytes = 0
        peak_disk_logical = 0
        peak_disk_alloc = 0
        stop_evt = threading.Event()

        def _monitor():
            nonlocal peak_sqlite_bytes, peak_disk_logical, peak_disk_alloc
            while not stop_evt.wait(0.15):
                lg, al = _dir_sizes(root)
                peak_disk_logical = max(peak_disk_logical, lg)
                peak_disk_alloc = max(peak_disk_alloc, al)
                if (root / "state.sqlite").is_file():
                    peak_sqlite_bytes = max(peak_sqlite_bytes, (root / "state.sqlite").stat().st_size)

        watcher = threading.Thread(target=_monitor)
        watcher.start()

        n_sources = len(selected)
        n_boxes = 0
        n_nonempty = 0

        try:
            instance_mod.filter_mask = timed_filter_mask
            instance_mod.pack_mask = timed_pack_mask
            instance_mod.unpack_mask = timed_unpack_mask
            instance_mod.reconstruct_native_mask = timed_reconstruct
            instance_mod.png = timed_png

            t_ingest_loop0 = time.perf_counter()
            ingested_rows = []
            for entry in sorted(selected, key=lambda r: r["source_image_id"]):
                sid = entry["source_image_id"]
                sp = entry["split"]
                w = entry["wnid"]
                arch_img = archive_images[sid]

                # Time archive seek/read into memory bytes separately from copy/ingest
                t_rd0 = time.perf_counter()
                _ = arch_img.read_bytes()
                timings["archive_seek_read_s"] += time.perf_counter() - t_rd0

                t_ing0 = time.perf_counter()
                row = ingest((sid, sp, w, arch_img, xml_paths[sid]), classes, a)
                db.execute("INSERT INTO sources VALUES(?,?)", (sid, json.dumps(row)))
                timings["bbox_ingest_copy_s"] += time.perf_counter() - t_ing0
                ingested_rows.append(row)
            db.commit()
            duplicate_index(db)
            timings["ingest_and_dup_index_s"] = time.perf_counter() - t_ingest_loop0

            t_extract_loop0 = time.perf_counter()
            for row in ingested_rows:
                if row["error"]:
                    raise RuntimeError(f"Benchmark source ingest failed for {row['source_image_id']}: {row['error']}")
                sid = row["source_image_id"]
                t_dec0 = time.perf_counter()
                rgb = decode((a / row["image"]).read_bytes())[0]
                timings["source_decode_s"] += time.perf_counter() - t_dec0

                timed_models.encode(rgb)
                for box in row["boxes"]:
                    n_boxes += 1
                    t_ex0 = time.perf_counter()
                    rec, mask_packed = extract(
                        timed_models,
                        b,
                        rgb,
                        row,
                        box,
                        classes,
                        run_id="bench_v13",
                        schema_version=schema_version,
                        preprocessing_version=preprocessing_version,
                        filtering_strategy=filtering_strategy,
                    )
                    timings["extract_total_s"] += time.perf_counter() - t_ex0
                    if int(rec["meta"]["expanded_mask_area_px"]) > 0:
                        n_nonempty += 1
                    blob_val = sqlite3.Binary(mask_packed) if mask_packed is not None else None
                    db.execute(
                        "INSERT INTO instances(id, sid, data, mask_packed) VALUES(?,?,?,?)",
                        (box["instance_id"], sid, json.dumps(rec, allow_nan=False), blob_val),
                    )
                db.commit()
            timings["extract_loop_s"] = time.perf_counter() - t_extract_loop0
            if n_boxes <= 0:
                raise RuntimeError("Benchmark produced 0 boxes")

            sqlite_pre_compact_bytes = (root / "state.sqlite").stat().st_size

            # Review + Audit (Parquet emission & SQLite compaction)
            provenance = {
                "smoke": False,
                "schema_version": schema_version,
                "preprocessing_version": preprocessing_version,
                "component_filtering_strategy": filtering_strategy,
                "boundary_expansion_strategy": expansion_strategy,
                "feature_extractor_architecture": methodology["feature_extractor_architecture"],
                "feature_extractor_checkpoint": methodology["feature_extractor_checkpoint"],
                "similarity_threshold": methodology["similarity_threshold"],
                "methodology": methodology,
                "methodology_sha256": methodology_sha,
                "weights": active_weights,
                "parquet_compression": "zstd",
                "run_id": "bench_v13",
                "git": git(REPO_ROOT, "rev-parse", "HEAD"),
                "root": str(root),
            }
            t_aud0 = time.perf_counter()
            near, quarantine = set(), set()
            for x, y, _d, _exact, cross in db.execute("SELECT a,b,d,exact,crossing FROM pairs"):
                near.update((x, y))
                if cross:
                    quarantine.update((x, y))
            for sid, blob in db.execute("SELECT id,data FROM sources ORDER BY id"):
                s_row = json.loads(blob)
                if s_row["error"]:
                    continue
                source_rows = []
                for box in s_row["boxes"]:
                    iid = box["instance_id"]
                    res = db.execute("SELECT data, mask_packed FROM instances WHERE id=?", (iid,)).fetchone()
                    if res is None:
                        continue
                    rec = json.loads(res[0])
                    mp = bytes(res[1]) if res[1] is not None else None
                    source_rows.append((rec, mp))
                if source_rows:
                    review(source_rows, sid in near, sid in quarantine)
                    for rec, _ in source_rows:
                        db.execute(
                            "UPDATE instances SET data=? WHERE id=?",
                            (json.dumps(rec, allow_nan=False), rec["meta"]["instance_id"]),
                        )
            db.commit()
            audit(a, b, db, classes, provenance, time.monotonic(), n_sources, cfg=cfg)
            timings["audit_and_compact_s"] = time.perf_counter() - t_aud0
        finally:
            instance_mod.filter_mask = orig_filter_mask
            instance_mod.pack_mask = orig_pack_mask
            instance_mod.unpack_mask = orig_unpack_mask
            instance_mod.reconstruct_native_mask = orig_reconstruct
            instance_mod.png = orig_png
            stop_evt.set()
            watcher.join()
            db.close()

        peak_vram_alloc = int(torch.cuda.max_memory_allocated())
        peak_vram_reserved = int(torch.cuda.max_memory_reserved())
        sqlite_post_compact_bytes = (root / "state.sqlite").stat().st_size

        # Time full-pixel verification on this subset
        t_ver0 = time.perf_counter()
        ver_report = verify_constructed_datasets(
            config_path=config_path,
            dataset_root=root,
            smoke=True,
            sample_check_limit=None,
            full_pixel_check=True,
        )
        timings["verify_full_pixel_s"] = time.perf_counter() - t_ver0
        if not ver_report["passed"]:
            raise RuntimeError(f"Benchmark subset failed verification: {ver_report['errors']}")

        # Measure exact storage rates on the subset
        parquet_path = b / "annotations" / "metadata.parquet"
        with pq.ParquetFile(parquet_path) as pf:
            col = pf.schema.names.index("mask_packed")
            compressed_mask_bytes = sum(pf.metadata.row_group(i).column(col).total_compressed_size for i in range(pf.num_row_groups))
            pq_rows = pf.read(columns=["mask_packed", "final_image_path", "crop_h", "crop_w", "foreground_pixel_count"]).to_pylist()
        uncompressed_mask_bytes = sum(len(r["mask_packed"]) for r in pq_rows if r["mask_packed"] is not None)

        jpeg_bytes = _dir_sizes(a / "images")[0]
        xml_bytes = _dir_sizes(a / "annotations")[0]
        png_bytes = _dir_sizes(b / "images")[0]
        final_logical, final_alloc = _dir_sizes(root)
        other_bytes = max(0, final_logical - sqlite_post_compact_bytes - jpeg_bytes - xml_bytes - png_bytes - compressed_mask_bytes)

        denom_m = max(1, n_nonempty)
        sample_rates = {
            "bytes_per_jpeg": jpeg_bytes / n_sources,
            "bytes_per_xml": xml_bytes / n_sources,
            "bytes_per_final_rgb_png": png_bytes / denom_m,
            "bytes_per_final_mask_row": compressed_mask_bytes / denom_m,
            "bytes_per_mask_blob": uncompressed_mask_bytes / denom_m,
            "linear_qc_per_source": other_bytes / n_sources,
            "linear_qc_per_instance": 0,
        }

        verified_counts = None
        if cfg.get("verified_inventory") and Path(cfg["verified_inventory"]).is_file():
            verified_counts = json.loads(Path(cfg["verified_inventory"]).read_text(encoding="utf-8"))
        storage_est = estimate_storage(
            cfg,
            smoke=False,
            destination=Path(cfg["destination"]),
            sample_rates=sample_rates,
            annotation_counts=verified_counts,
        )

    # Full production projections (573,036 sources / 672,578 boxes)
    # Note: source-bound work scales with sources; box-bound work scales with boxes
    source_bound_s = (
        timings["archive_seek_read_s"]
        + timings["bbox_ingest_copy_s"]
        + timings["source_decode_s"]
        + timings["hq_sam2_encode_s"]
    )
    box_bound_s = timings["extract_total_s"] + timings["audit_and_compact_s"]
    per_source_s = source_bound_s / max(1, n_sources)
    per_box_s = box_bound_s / max(1, n_boxes)

    projected_total_s = (
        cold_model_load_s
        + tar_index_s
        + EXPECTED_TOTAL_SOURCES * per_source_s
        + EXPECTED_TOTAL_BOXES * per_box_s
    )
    projected_gpu_hours = projected_total_s / 3600.0
    projected_verify_hours = (timings["verify_full_pixel_s"] / max(1, n_boxes)) * EXPECTED_TOTAL_BOXES / 3600.0

    available_disk_bytes = int(storage_est["available_disk_bytes"])
    peak_simultaneous_disk_bytes = int(storage_est["peak_simultaneous_disk_bytes"])
    remaining_free_after_peak_bytes = available_disk_bytes - peak_simultaneous_disk_bytes
    free_reserve_ok = remaining_free_after_peak_bytes >= MIN_REQUIRED_FREE_RESERVE_BYTES

    gpu_hours_ok = projected_gpu_hours <= MAX_GPU_HOURS
    disk_fits_ok = bool(storage_est["fits_on_destination"])
    gate_passed = gpu_hours_ok and disk_fits_ok and free_reserve_ok

    if filtering_strategy == "C0":
        assert timings["dinov2_features_s"] == 0.0, "DINOv2 features timer must be 0 under C0"

    report = {
        "schema_version": schema_version,
        "preprocessing_version": preprocessing_version,
        "component_filtering_strategy": filtering_strategy,
        "boundary_expansion_strategy": expansion_strategy,
        "zero_dinov2": filtering_strategy == "C0",
        "storage_layout": "native_tight_rect_v1",
        "subset": {
            "total_sources": n_sources,
            "train_sources": len(train_stems),
            "validation_sources": len(val_stems),
            "total_boxes": n_boxes,
            "nonempty_instances": n_nonempty,
            "empty_instances": n_boxes - n_nonempty,
        },
        "timings_seconds": {
            "tar_index_train_s": round(train_idx_s, 4),
            "tar_index_val_s": round(val_idx_s, 4),
            "tar_index_total_s": round(tar_index_s, 4),
            "cold_model_load_s": round(cold_model_load_s, 4),
            "archive_seek_read_s": round(timings["archive_seek_read_s"], 4),
            "bbox_ingest_copy_s": round(timings["bbox_ingest_copy_s"], 4),
            "source_decode_s": round(timings["source_decode_s"], 4),
            "hq_sam2_encode_s": round(timings["hq_sam2_encode_s"], 4),
            "hq_sam2_predict_s": round(timings["hq_sam2_predict_s"], 4),
            "dinov2_features_s": round(timings["dinov2_features_s"], 4),
            "filter_mask_total_s": round(timings["filter_mask_total_s"], 4),
            "pack_mask_s": round(timings["pack_mask_s"], 4),
            "pack_mask_roundtrip_s": round(timings["pack_mask_roundtrip_s"], 4),
            "png_write_verify_s": round(timings["png_write_verify_s"], 4),
            "extract_total_s": round(timings["extract_total_s"], 4),
            "audit_and_compact_s": round(timings["audit_and_compact_s"], 4),
            "verify_full_pixel_s": round(timings["verify_full_pixel_s"], 4),
        },
        "per_unit_rates_seconds": {
            "source_bound_per_source_s": round(per_source_s, 6),
            "box_bound_per_box_s": round(per_box_s, 6),
            "archive_seek_read_per_source_s": round(timings["archive_seek_read_s"] / n_sources, 6),
            "bbox_copy_per_source_s": round(timings["bbox_ingest_copy_s"] / n_sources, 6),
            "encode_per_source_s": round(timings["hq_sam2_encode_s"] / n_sources, 6),
            "predict_per_box_s": round(timings["hq_sam2_predict_s"] / max(1, n_boxes), 6),
            "filter_mask_per_box_s": round(timings["filter_mask_total_s"] / max(1, n_boxes), 6),
            "pack_mask_per_box_s": round(timings["pack_mask_s"] / max(1, n_boxes), 6),
            "png_write_verify_per_box_s": round(timings["png_write_verify_s"] / max(1, n_boxes), 6),
            "verify_per_box_s": round(timings["verify_full_pixel_s"] / max(1, n_boxes), 6),
        },
        "gpu_vram": {
            "device": torch.cuda.get_device_name(),
            "peak_allocated_bytes": peak_vram_alloc,
            "peak_reserved_bytes": peak_vram_reserved,
            "peak_allocated_mb": round(peak_vram_alloc / (1024 ** 2), 2),
            "peak_reserved_mb": round(peak_vram_reserved / (1024 ** 2), 2),
        },
        "subset_disk_and_sqlite_bytes": {
            "imagenet_bbox_jpeg_bytes": jpeg_bytes,
            "imagenet_bbox_xml_bytes": xml_bytes,
            "tight_rect_png_bytes": png_bytes,
            "compressed_mask_column_bytes": compressed_mask_bytes,
            "uncompressed_mask_blobs_bytes": uncompressed_mask_bytes,
            "sqlite_pre_compact_bytes": sqlite_pre_compact_bytes,
            "sqlite_peak_observed_bytes": peak_sqlite_bytes,
            "sqlite_post_compact_vacuumed_bytes": sqlite_post_compact_bytes,
            "sqlite_reclaimed_bytes": sqlite_pre_compact_bytes - sqlite_post_compact_bytes,
            "final_logical_bytes": final_logical,
            "peak_disk_logical_bytes": peak_disk_logical,
            "peak_disk_cluster_allocated_bytes": peak_disk_alloc,
        },
        "measured_rates": sample_rates,
        "projected_full_production": {
            "expected_sources": EXPECTED_TOTAL_SOURCES,
            "expected_boxes": EXPECTED_TOTAL_BOXES,
            "projected_construction_seconds": round(projected_total_s, 1),
            "projected_construction_gpu_hours": round(projected_gpu_hours, 2),
            "max_allowed_gpu_hours": MAX_GPU_HOURS,
            "gpu_hours_within_budget": gpu_hours_ok,
            "projected_full_verification_hours": round(projected_verify_hours, 2),
            "available_disk_bytes": available_disk_bytes,
            "steady_state_permanent_bytes": storage_est["steady_state_permanent_bytes"],
            "peak_simultaneous_disk_bytes": peak_simultaneous_disk_bytes,
            "remaining_free_after_peak_bytes": remaining_free_after_peak_bytes,
            "min_required_free_reserve_bytes": MIN_REQUIRED_FREE_RESERVE_BYTES,
            "fits_on_destination": disk_fits_ok,
            "free_reserve_ok": free_reserve_ok,
            "storage_estimate": storage_est,
        },
        "gate_passed": gate_passed,
    }

    payload = json.dumps(report, indent=2) + "\n"
    print(payload)
    if output_path is not None:
        write(output_path, payload.encode("utf-8"))
    if not gate_passed:
        raise SystemExit(1)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/production.yaml"))
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--train-count", type=int, default=116)
    parser.add_argument("--val-count", type=int, default=12)
    args = parser.parse_args(argv)
    for value in vars(args).values():
        if isinstance(value, Path):
            live_path(value)
    out_path = args.output
    if out_path is None:
        cfg_preview = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        _, _, strat, _ = resolve_methodology(cfg_preview)
        out_path = DEFAULT_C0_OUTPUT_PATH if strat == "C0" else DEFAULT_C2_OUTPUT_PATH
    run_benchmark(
        config_path=args.config,
        analysis_dir=args.analysis_dir,
        output_path=out_path,
        train_count=args.train_count,
        val_count=args.val_count,
    )


if __name__ == "__main__":
    main()
