"""Ten-category minimal-storage capacity estimation for Dataset A and Dataset B."""
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any


V1_1_NAIVE_PROJECTION_BYTES = 1_675_587_159_328
V1_1_SMOKE_REMOVED_INTERMEDIATES_BYTES = 2_489_439
V1_1_SMOKE_INSTANCES = 7


def _dir_size_and_count(path: Path | None) -> tuple[int, int]:
    if path is None or not path.is_dir():
        return 0, 0
    total_bytes = 0
    total_files = 0
    for p in path.rglob("*"):
        if p.is_file():
            total_bytes += p.stat().st_size
            total_files += 1
    return total_bytes, total_files


def _find_existing_file(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def _same_volume(path_a: Path, path_b: Path) -> bool:
    try:
        if path_a.drive and path_b.drive:
            return path_a.drive.upper() == path_b.drive.upper()
        return os.stat(path_a).st_dev == os.stat(path_b).st_dev
    except OSError:
        return False


def _measure_smoke(smoke_root: Path) -> dict[str, Any] | None:
    bbox_dir = smoke_root / "ImageNet-BBox"
    fg_dir = smoke_root / "ImageNet-Instance-Foreground"
    meta_pq = fg_dir / "annotations" / "metadata.parquet"
    final_pq = meta_pq
    if not (bbox_dir.is_dir() and fg_dir.is_dir() and meta_pq.is_file() and final_pq.is_file()):
        return None
    try:
        import pyarrow.parquet as pq

        with pq.ParquetFile(meta_pq) as pf:
            meta_table = pf.read(columns=["source_image_id", "expanded_mask_area_px"])
        with pq.ParquetFile(final_pq) as pf:
            final_table = pf.read(columns=["mask_packed"])
    except Exception:
        return None

    n_sources = len({x for x in meta_table.column("source_image_id").to_pylist() if x is not None})
    n_instances = sum(1 for x in meta_table.column("expanded_mask_area_px").to_pylist() if (x or 0) > 0)
    if n_sources <= 0 or n_instances <= 0:
        return None

    packed_blobs = [b for b in final_table.column("mask_packed").to_pylist() if b is not None]
    avg_mask_blob = (sum(len(b) for b in packed_blobs) / len(packed_blobs)) if packed_blobs else 900.0

    jpeg_bytes = sum(p.stat().st_size for p in (bbox_dir / "images").rglob("*") if p.is_file())
    xml_bytes = sum(p.stat().st_size for p in (bbox_dir / "annotations").rglob("*.xml") if p.is_file())
    png_bytes = sum(p.stat().st_size for p in (fg_dir / "images").rglob("*.png") if p.is_file())
    with pq.ParquetFile(meta_pq) as pf:
        i = pf.schema.names.index("mask_packed")
        final_pq_bytes = sum(pf.metadata.row_group(j).column(i).total_compressed_size for j in range(pf.num_row_groups))
    meta_pq_bytes = meta_pq.stat().st_size

    fixed_paths = [
        fg_dir / "reports" / "contact.png",
        fg_dir / "reports" / "CLASS_DISTRIBUTION.csv",
        fg_dir / "reports" / "REPRODUCIBILITY_MANIFEST.json",
        fg_dir / "annotations" / "class_mapping.json",
        fg_dir / "annotations" / "metadata_schema.json",
        fg_dir / "METADATA_SCHEMA.json",
        bbox_dir / "metadata" / "class_mapping.json",
    ]
    fixed_bytes = sum(p.stat().st_size for p in fixed_paths if p.is_file())
    total_a, _ = _dir_size_and_count(bbox_dir)
    total_b, _ = _dir_size_and_count(fg_dir)
    sqlite_bytes = (smoke_root / "state.sqlite").stat().st_size if (smoke_root / "state.sqlite").is_file() else 0
    total_smoke_bytes = total_a + total_b + sqlite_bytes

    other_var_bytes = max(0, (total_a + total_b) - jpeg_bytes - xml_bytes - png_bytes - final_pq_bytes - fixed_bytes)
    return {
        "n_sources": n_sources,
        "n_instances": n_instances,
        "bytes_per_jpeg": jpeg_bytes / n_sources,
        "bytes_per_xml": xml_bytes / n_sources,
        "bytes_per_final_rgb_png": png_bytes / n_instances,
        "bytes_per_final_mask_row": final_pq_bytes / n_instances,
        "bytes_per_metadata_row": meta_pq_bytes / n_instances,
        "bytes_per_mask_blob": avg_mask_blob,
        "fixed_per_run_bytes": fixed_bytes,
        "linear_qc_per_source": (other_var_bytes * 0.45) / n_sources,
        "linear_qc_per_instance": (other_var_bytes * 0.55) / n_instances,
        "smoke_total_bytes": total_smoke_bytes,
    }


_measure_smoke_v13 = _measure_smoke
_measure_smoke_v12 = _measure_smoke


def _measure_smoke_v11(smoke_root: Path) -> dict[str, Any] | None:
    bbox_dir = smoke_root / "ImageNet-BBox"
    fg_dir = smoke_root / "ImageNet-Instance-Foreground"
    if not (bbox_dir.is_dir() and fg_dir.is_dir()):
        return None
    jpegs = [p for p in (bbox_dir / "images").rglob("*") if p.is_file()]
    xmls = [p for p in (bbox_dir / "annotations").rglob("*.xml") if p.is_file()]
    pngs = [p for p in (fg_dir / "images").rglob("*.png") if p.is_file()]
    if not (jpegs and xmls and pngs):
        return None
    n_sources = len(jpegs)
    n_instances = len(pngs)
    total_a, _ = _dir_size_and_count(bbox_dir)
    total_b, _ = _dir_size_and_count(fg_dir)
    sqlite_bytes = (smoke_root / "state.sqlite").stat().st_size if (smoke_root / "state.sqlite").is_file() else 0
    fixed_candidates = [
        fg_dir / "reports" / "contact.png",
        fg_dir / "reports" / "CLASS_DISTRIBUTION.csv",
        bbox_dir / "metadata" / "class_mapping.json",
        fg_dir / "annotations" / "class_mapping.json",
    ]
    fixed_bytes = sum(p.stat().st_size for p in fixed_candidates if p.is_file()) + 30_000
    return {
        "n_sources": n_sources,
        "n_instances": n_instances,
        "bytes_per_jpeg": sum(p.stat().st_size for p in jpegs) / n_sources,
        "bytes_per_xml": sum(p.stat().st_size for p in xmls) / n_sources,
        "bytes_per_final_rgb_png": sum(p.stat().st_size for p in pngs) / n_instances,
        "fixed_per_run_bytes": fixed_bytes,
        "smoke_total_bytes": total_a + total_b + sqlite_bytes,
    }


def estimate_storage(
    cfg: Mapping[str, Any],
    smoke: bool = False,
    destination: Path | str | None = None,
    sample_rates: Mapping[str, Any] | None = None,
    annotation_counts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute itemized 10-category storage capacity estimate, runtime projection, and disk-fit report."""
    from vision import expected_hashes

    schema_version = str(cfg.get("schema_version", "1.3.0"))
    preprocessing_version = str(
        cfg.get("preprocessing_version", "1.3" if schema_version == "1.3.0" else "1.2")
    )
    raw_strategy = cfg.get("component_filtering_strategy")
    if raw_strategy is None:
        filtering_strategy = "C0" if preprocessing_version == "1.3" else "C2"
    else:
        filtering_strategy = str(raw_strategy)
    if filtering_strategy not in ("C0", "C2"):
        raise ValueError(f"Unsupported component_filtering_strategy: {filtering_strategy!r}")
    expansion_strategy = str(cfg.get("boundary_expansion_strategy", "D_adapt"))

    dest_raw = destination if destination is not None else cfg.get("destination", cfg.get("root", "."))
    dest_root = Path(dest_raw).resolve()
    probe = dest_root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    available_disk_bytes = int(shutil.disk_usage(probe).free)

    candidate_data_dirs: list[Path] = []
    if cfg.get("download_root"):
        completed_dir = (Path(cfg["download_root"]) / "completed").resolve()
        if completed_dir not in candidate_data_dirs:
            candidate_data_dirs.append(completed_dir)
    for key in (
        "validation_xml",
        "smoke_images",
        "smoke_labels",
        "validation_archive",
        "validation_xml_archive",
        "devkit_archive",
        "train_archive",
        "train_xml",
    ):
        if cfg.get(key):
            p = Path(cfg[key]).resolve()
            parent = p.parent
            if parent not in candidate_data_dirs:
                candidate_data_dirs.append(parent)
    default_data_dir = (Path(__file__).resolve().parents[2] / "test research" / "data").resolve()
    if default_data_dir not in candidate_data_dirs:
        candidate_data_dirs.append(default_data_dir)

    val_tar_path = _find_existing_file([d / "ILSVRC2012_img_val.tar" for d in candidate_data_dirs])
    val_tgz_path = _find_existing_file([d / "ILSVRC2012_bbox_val_v3.tgz" for d in candidate_data_dirs])
    train_tar_path = _find_existing_file([d / "ILSVRC2012_img_train.tar" for d in candidate_data_dirs])
    train_bbox_path = _find_existing_file(
        [d / name for d in candidate_data_dirs for name in ("ILSVRC2012_bbox_train_v2.tar.gz", "ILSVRC2012_bbox_train_v2.tgz")]
    )
    devkit_path = _find_existing_file([d / "ILSVRC2012_devkit_t12.tar.gz" for d in candidate_data_dirs])

    if cfg.get("train_archive") and Path(cfg["train_archive"]).is_file():
        train_tar_path = Path(cfg["train_archive"]).resolve()
    if cfg.get("train_xml") and Path(cfg["train_xml"]).is_file():
        train_bbox_path = Path(cfg["train_xml"]).resolve()
    if cfg.get("devkit_archive") and Path(cfg["devkit_archive"]).is_file():
        devkit_path = Path(cfg["devkit_archive"]).resolve()
    if cfg.get("validation_xml_archive") and Path(cfg["validation_xml_archive"]).is_file():
        val_tgz_path = Path(cfg["validation_xml_archive"]).resolve()
    if cfg.get("validation_xml") and Path(cfg["validation_xml"]).is_file():
        val_tgz_path = Path(cfg["validation_xml"]).resolve()
    if cfg.get("validation_archive") and Path(cfg["validation_archive"]).is_file():
        val_tar_path = Path(cfg["validation_archive"]).resolve()
    val_xml_dir = Path(cfg["validation_xml"]).resolve() if cfg.get("validation_xml") else (default_data_dir / "val")
    val_img_dir = Path(cfg["smoke_images"]).resolve() if cfg.get("smoke_images") else (default_data_dir / "imagenet_val_imgs")
    val_xml_bytes, val_xml_count = _dir_size_and_count(val_xml_dir)
    val_img_bytes, val_img_count = _dir_size_and_count(val_img_dir)

    train_images_dir = Path(cfg["train_images"]).resolve() if cfg.get("train_images") else None
    train_xml_dir = Path(cfg["train_xml"]).resolve() if cfg.get("train_xml") else None
    val_images_dir = Path(cfg["validation_images"]).resolve() if cfg.get("validation_images") else None
    devkit_dir = Path(cfg["devkit"]).resolve() if cfg.get("devkit") else None

    train_img_bytes, train_img_count = _dir_size_and_count(train_images_dir)
    train_xml_bytes, train_xml_count = _dir_size_and_count(train_xml_dir)
    extracted_val_bytes, extracted_val_count = _dir_size_and_count(val_images_dir)

    weights_dir = Path(cfg["weights"]).resolve() if cfg.get("weights") else None
    checkpoint_sizes: dict[str, int] = {}
    if weights_dir and weights_dir.is_dir():
        for ckpt_name in expected_hashes(filtering_strategy):
            cp = weights_dir / ckpt_name
            if cp.is_file():
                checkpoint_sizes[ckpt_name] = cp.stat().st_size

    existing_source_items: list[tuple[Path | None, int]] = [
        (val_tar_path, val_tar_path.stat().st_size if val_tar_path and val_tar_path.is_file() else 0),
        (val_tgz_path, val_tgz_path.stat().st_size if val_tgz_path and val_tgz_path.is_file() else 0),
        (train_tar_path, train_tar_path.stat().st_size if train_tar_path and train_tar_path.is_file() else 0),
        (train_bbox_path, train_bbox_path.stat().st_size if train_bbox_path and train_bbox_path.is_file() else 0),
        (devkit_path, devkit_path.stat().st_size if devkit_path and devkit_path.is_file() else 0),
        (val_xml_dir if val_xml_bytes else None, val_xml_bytes),
        (val_img_dir if val_img_bytes else None, val_img_bytes),
        (train_images_dir if train_img_bytes else None, train_img_bytes),
        (train_xml_dir if train_xml_bytes else None, train_xml_bytes),
        (val_images_dir if extracted_val_bytes else None, extracted_val_bytes),
    ]
    existing_source_data_bytes = sum(sz for _, sz in existing_source_items)
    existing_source_data_on_dest_bytes = sum(
        sz for p, sz in existing_source_items if p is not None and sz > 0 and _same_volume(p, probe)
    )

    missing_downloads: dict[str, int] = {}
    if not (train_tar_path and train_tar_path.is_file()) and train_img_count < 1_281_167:
        missing_downloads["ILSVRC2012_img_train.tar"] = 147_897_477_120
    if not (train_bbox_path and train_bbox_path.is_file()) and train_xml_count < 544_546:
        missing_downloads["ILSVRC2012_bbox_train_v2.tar.gz"] = 21_000_000
    if not (devkit_path and devkit_path.is_file()) and not (devkit_dir and (devkit_dir / "meta.mat").is_file()):
        missing_downloads["ILSVRC2012_devkit_t12.tar.gz"] = 2_568_145
    if bool(cfg.get("validation_archive_requires_replacement")) or (
        not (val_tar_path and val_tar_path.is_file()) and extracted_val_count < 50_000
    ):
        missing_downloads["ILSVRC2012_img_val.tar"] = 6_744_924_160
    if not (val_tgz_path and val_tgz_path.is_file()) and val_xml_count < 50_000:
        missing_downloads["ILSVRC2012_bbox_val_v3.tgz"] = 2_221_290
    required_downloads_prod_bytes = 0 if smoke else sum(missing_downloads.values())

    default_smoke_dir = (
        "smoke-v1.3-c0"
        if (schema_version == "1.3.0" and filtering_strategy == "C0")
        else ("smoke-v1.3" if schema_version == "1.3.0" else "smoke-v1.2")
    )
    smoke_dir_name = str(cfg.get("smoke_dir", default_smoke_dir))
    smoke_active_dir = dest_root if dest_root.name == smoke_dir_name else (dest_root / smoke_dir_name)
    known_smoke_names = (smoke_dir_name, "smoke-v1.3-c0", "smoke-v1.3", "smoke-v1.2", "smoke-v1.1")
    smoke_v13_c0_dir = (
        smoke_active_dir
        if smoke_dir_name == "smoke-v1.3-c0"
        else ((dest_root.parent / "smoke-v1.3-c0") if dest_root.name in known_smoke_names else (dest_root / "smoke-v1.3-c0"))
    )
    smoke_v13_dir = (
        smoke_active_dir
        if smoke_dir_name == "smoke-v1.3"
        else ((dest_root.parent / "smoke-v1.3") if dest_root.name in known_smoke_names else (dest_root / "smoke-v1.3"))
    )
    smoke_v12_dir = (
        smoke_active_dir
        if smoke_dir_name == "smoke-v1.2"
        else ((dest_root.parent / "smoke-v1.2") if dest_root.name in known_smoke_names else (dest_root / "smoke-v1.2"))
    )
    smoke_v11_dir = (
        (dest_root.parent / "smoke-v1.1")
        if dest_root.name in known_smoke_names
        else (dest_root / "smoke-v1.1")
    )

    measured_active = _measure_smoke(smoke_active_dir)
    measured_v13_c0 = measured_active if smoke_dir_name == "smoke-v1.3-c0" else _measure_smoke(smoke_v13_c0_dir)
    measured_v13 = measured_active if smoke_dir_name == "smoke-v1.3" else _measure_smoke(smoke_v13_dir)
    measured_v12 = measured_active if smoke_dir_name == "smoke-v1.2" else _measure_smoke(smoke_v12_dir)
    measured_v11 = _measure_smoke_v11(smoke_v11_dir)

    profile = Path(cfg.get("capacity_profile", "docs/storage/sample.json"))
    if not profile.is_file() and not profile.is_absolute():
        repo_profile = Path(__file__).resolve().parents[1] / profile
        if repo_profile.is_file():
            profile = repo_profile
    if not smoke and sample_rates is None and profile.is_file():
        profile_data = __import__("json").loads(profile.read_text(encoding="utf8"))
        sample_rates = profile_data["rates"]
        if annotation_counts is None:
            annotation_counts = profile_data["annotation_proxy"]
    if sample_rates is not None:
        measurement_source = "stratified_validation_sample"
        bytes_per_jpeg = float(sample_rates["bytes_per_jpeg"])
        bytes_per_xml = float(sample_rates["bytes_per_xml"])
        bytes_per_final_rgb_png = float(sample_rates["bytes_per_final_rgb_png"])
        bytes_per_final_mask_row = float(
            sample_rates.get("bytes_per_final_mask_row", sample_rates.get("bytes_per_parquet_row_with_packbits", 1_650.0))
        )
        bytes_per_mask_blob = float(sample_rates.get("bytes_per_mask_blob", 900.0))
        fixed_per_run_bytes = int(sample_rates.get("fixed_per_run_bytes", measured_active["fixed_per_run_bytes"] if measured_active else 880_000))
        linear_qc_per_source = float(sample_rates.get("linear_qc_per_source", 650.0))
        linear_qc_per_instance = float(sample_rates.get("linear_qc_per_instance", 1_200.0))
    elif measured_active is not None and smoke:
        measurement_source = f"measured_{smoke_dir_name.replace('-', '_')}"
        bytes_per_jpeg = measured_active["bytes_per_jpeg"]
        bytes_per_xml = measured_active["bytes_per_xml"]
        bytes_per_final_rgb_png = measured_active["bytes_per_final_rgb_png"]
        bytes_per_final_mask_row = measured_active["bytes_per_final_mask_row"]
        bytes_per_mask_blob = measured_active["bytes_per_mask_blob"]
        fixed_per_run_bytes = int(measured_active["fixed_per_run_bytes"])
        linear_qc_per_source = measured_active["linear_qc_per_source"]
        linear_qc_per_instance = measured_active["linear_qc_per_instance"]
    elif measured_v11 is not None and smoke:
        measurement_source = "measured_smoke_v1.1_plus_baseline"
        bytes_per_jpeg = measured_v11["bytes_per_jpeg"]
        bytes_per_xml = measured_v11["bytes_per_xml"]
        bytes_per_final_rgb_png = measured_v11["bytes_per_final_rgb_png"]
        bytes_per_final_mask_row = 1_650.0
        bytes_per_mask_blob = 900.0
        fixed_per_run_bytes = int(measured_v11["fixed_per_run_bytes"])
        linear_qc_per_source = 650.0
        linear_qc_per_instance = 1_200.0
    else:
        measurement_source = "baseline_fallback"
        bytes_per_jpeg = 786_656 / 5
        bytes_per_xml = 2_883 / 5
        bytes_per_final_rgb_png = 745_864 / 7
        bytes_per_final_mask_row = 1_650.0
        bytes_per_mask_blob = 900.0
        fixed_per_run_bytes = 880_000
        linear_qc_per_source = 650.0
        linear_qc_per_instance = 1_200.0

    def _build_scenario(
        eligible_sources: int,
        extracted_instances: int,
        temp_extraction_bytes: int,
        downloads_bytes: int,
    ) -> dict[str, Any]:
        eligible_source_images_bytes = round(eligible_sources * bytes_per_jpeg)
        xml_annotations_bytes = round(eligible_sources * bytes_per_xml)
        final_rgb_pngs_bytes = round(extracted_instances * bytes_per_final_rgb_png)
        compressed_final_mask_metadata_bytes = round(extracted_instances * bytes_per_final_mask_row)
        other_metadata_qc_records_bytes = round(
            fixed_per_run_bytes
            + eligible_sources * linear_qc_per_source
            + extracted_instances * linear_qc_per_instance
        )

        steady_state_sqlite_bytes = round((eligible_sources * 700 + extracted_instances * 2_000) * 1.2)
        transient_mask_blob_delta_bytes = round(extracted_instances * bytes_per_mask_blob * 1.25)
        sqlite_vacuum_transient_extra_bytes = steady_state_sqlite_bytes
        total_perm_files = 2 * eligible_sources + extracted_instances + 35
        ntfs_mft_bytes = 1024 * total_perm_files
        ntfs_cluster_slack_bytes = 2048 * total_perm_files

        resume_db_and_filesystem_overhead_bytes = (
            steady_state_sqlite_bytes
            + transient_mask_blob_delta_bytes
            + sqlite_vacuum_transient_extra_bytes
            + ntfs_mft_bytes
            + ntfs_cluster_slack_bytes
        )
        steady_state_permanent_bytes = (
            eligible_source_images_bytes
            + xml_annotations_bytes
            + final_rgb_pngs_bytes
            + compressed_final_mask_metadata_bytes
            + other_metadata_qc_records_bytes
            + steady_state_sqlite_bytes
            + ntfs_mft_bytes
            + ntfs_cluster_slack_bytes
        )
        safety_allowance_bytes = round(0.15 * steady_state_permanent_bytes)
        sqlite_transient_peak_bytes = transient_mask_blob_delta_bytes + sqlite_vacuum_transient_extra_bytes
        peak_destination_disk_bytes = (
            downloads_bytes
            + temp_extraction_bytes
            + steady_state_permanent_bytes
            + sqlite_transient_peak_bytes
            + safety_allowance_bytes
        )
        peak_total_across_volumes_bytes = (
            existing_source_data_bytes
            + downloads_bytes
            + temp_extraction_bytes
            + steady_state_permanent_bytes
            + sqlite_transient_peak_bytes
            + safety_allowance_bytes
        )

        components = {
            "existing_source_data_bytes": existing_source_data_bytes,
            "required_downloads_bytes": downloads_bytes,
            "eligible_source_images_bytes": eligible_source_images_bytes,
            "xml_annotations_bytes": xml_annotations_bytes,
            "final_rgb_pngs_bytes": final_rgb_pngs_bytes,
            "compressed_final_mask_metadata_bytes": compressed_final_mask_metadata_bytes,
            "other_metadata_qc_records_bytes": other_metadata_qc_records_bytes,
            "temporary_processing_extraction_bytes": temp_extraction_bytes,
            "resume_db_and_filesystem_overhead_bytes": resume_db_and_filesystem_overhead_bytes,
            "safety_allowance_bytes": safety_allowance_bytes,
        }
        return {
            "eligible_sources": eligible_sources,
            "extracted_instances": extracted_instances,
            "components": components,
            "steady_state_permanent_bytes": steady_state_permanent_bytes,
            "peak_simultaneous_disk_bytes": peak_destination_disk_bytes,
            "peak_total_across_volumes_bytes": peak_total_across_volumes_bytes,
            "fits_on_destination": peak_destination_disk_bytes <= available_disk_bytes,
            "detail": {
                "steady_state_sqlite_bytes": steady_state_sqlite_bytes,
                "transient_mask_blob_delta_bytes": transient_mask_blob_delta_bytes,
                "sqlite_vacuum_transient_extra_bytes": sqlite_vacuum_transient_extra_bytes,
                "ntfs_mft_bytes": ntfs_mft_bytes,
                "ntfs_cluster_slack_bytes": ntfs_cluster_slack_bytes,
                "estimated_permanent_file_count": total_perm_files,
                "existing_source_data_on_destination_bytes": existing_source_data_on_dest_bytes,
            },
        }

    streaming_temp_bytes = 2_100_000_000
    full_extraction_temp_bytes = 155_100_000_000

    val_eligible = int((annotation_counts or {}).get("val_candidate_eligible_images", 50_000))
    val_boxes = int((annotation_counts or {}).get("val_candidate_valid_boxes", 80_477))
    val_boxes_per_source = val_boxes / max(1, val_eligible)
    train_annotated = int((annotation_counts or {}).get("train_candidate_eligible_images", 544_546))

    low_sources = train_annotated + val_eligible
    has_train_boxes = bool(annotation_counts and "train_candidate_valid_boxes" in annotation_counts)
    train_boxes = int(annotation_counts["train_candidate_valid_boxes"]) if has_train_boxes else None
    if has_train_boxes and train_boxes is not None:
        low_instances = train_boxes + val_boxes
        train_boxes_per_source = train_boxes / max(1, train_annotated)
        combined_boxes_per_source = low_instances / max(1, low_sources)
        low_description = (
            f"{train_annotated:,} annotated train ({train_boxes:,} boxes, {train_boxes_per_source:.5f}/image) + "
            f"{val_eligible:,} val sources ({val_boxes:,} boxes, {val_boxes_per_source:.5f}/image) = "
            f"{low_sources:,} sources, {low_instances:,} boxes ({combined_boxes_per_source:.5f}/image) "
            f"from measured train + validation XML inventory"
        )
    else:
        low_instances = val_boxes + round(train_annotated * val_boxes_per_source)
        low_description = (
            f"{train_annotated:,} annotated train + {val_eligible:,} val sources ({low_sources:,} total); "
            f"{val_boxes_per_source:.5f} boxes/image from validation XML inventory"
        )
    low_instances_smoke_density = round(low_sources * 1.40)

    high_sources = 1_281_167 + 50_000  # sensitivity case only
    high_instances = round(high_sources * max(val_boxes_per_source, 1.40))
    high_instances_smoke_density = round(high_sources * 1.40)

    low_streaming = _build_scenario(low_sources, low_instances, streaming_temp_bytes, required_downloads_prod_bytes)
    low_full = _build_scenario(low_sources, low_instances, full_extraction_temp_bytes, required_downloads_prod_bytes)
    high_streaming = _build_scenario(high_sources, high_instances, streaming_temp_bytes, required_downloads_prod_bytes)
    high_full = _build_scenario(high_sources, high_instances, full_extraction_temp_bytes, required_downloads_prod_bytes)

    scenarios: dict[str, Any] = {
        "low_localized": {
            "description": low_description,
            "smoke_density_instances": low_instances_smoke_density,
            "streaming_classwise": low_streaming,
            "full_extraction": low_full,
        },
        "high_upper_bound": {
            "description": (
                f"1,281,167 train + 50,000 val sources ({high_sources:,} total); "
                f"stress case only ({max(val_boxes_per_source, 1.40):.5f} boxes/source)"
            ),
            "smoke_density_instances": high_instances_smoke_density,
            "streaming_classwise": high_streaming,
            "full_extraction": high_full,
        },
    }
    if smoke:
        smoke_n_src = measured_active["n_sources"] if measured_active else 5
        smoke_n_inst = measured_active["n_instances"] if measured_active else 7
        scenarios["smoke"] = _build_scenario(smoke_n_src, smoke_n_inst, 100_000_000, 0)

    primary = scenarios["smoke"] if smoke else low_streaming

    v1_1_removed_per_instance = (sample_rates or {}).get("legacy_extra", V1_1_SMOKE_REMOVED_INTERMEDIATES_BYTES / V1_1_SMOKE_INSTANCES)
    v1_1_projected_low_bytes = round(
        low_streaming["steady_state_permanent_bytes"] + low_instances * v1_1_removed_per_instance
    )
    v1_1_projected_high_bytes = round(
        high_streaming["steady_state_permanent_bytes"] + high_instances * v1_1_removed_per_instance
    )
    low_steady = low_streaming["steady_state_permanent_bytes"]
    high_steady = high_streaming["steady_state_permanent_bytes"]

    smoke_cmp = None
    if measured_active is not None and measured_v11 is not None:
        v11_b = measured_v11["smoke_total_bytes"]
        act_b = measured_active["smoke_total_bytes"]
        smoke_cmp = {
            "smoke_v1_1_bytes": v11_b,
            "smoke_v1_2_bytes": measured_v12["smoke_total_bytes"] if measured_v12 is not None else act_b,
            "smoke_active_bytes": act_b,
            "bytes_saved": v11_b - act_b,
            "reduction_pct": round((v11_b - act_b) / v11_b * 100.0, 2) if v11_b else 0.0,
        }
        if measured_v13 is not None:
            smoke_cmp["smoke_v1_3_bytes"] = measured_v13["smoke_total_bytes"]

    baseline_boxes = 672_578
    base_hours = 64.40 if filtering_strategy == "C0" else 316.78
    projected_hours = round(base_hours * (low_instances / baseline_boxes), 2)
    runtime_projection = {
        "component_filtering_strategy": filtering_strategy,
        "boundary_expansion_strategy": expansion_strategy,
        "preprocessing_version": preprocessing_version,
        "zero_dinov2": filtering_strategy == "C0",
        "baseline_reference_boxes": baseline_boxes,
        "baseline_reference_hours": base_hours,
        "projected_low_localized_hours": projected_hours,
        "budget_hours": 125.0,
        "within_budget": projected_hours <= 125.0,
        "speedup_vs_c2_dinov2": round(316.78 / base_hours, 2),
    }

    return {
        "schema_version": schema_version,
        "preprocessing_version": preprocessing_version,
        "component_filtering_strategy": filtering_strategy,
        "boundary_expansion_strategy": expansion_strategy,
        "measurement_source": measurement_source,
        "runtime_projection": runtime_projection,
        "smoke": bool(smoke),
        "primary_scenario": "smoke" if smoke else "low_localized.streaming_classwise",
        "destination": str(dest_root),
        "disk_probe_path": str(probe),
        "available_disk_bytes": available_disk_bytes,
        "fits_on_destination": primary["fits_on_destination"],
        "components": primary["components"],
        "steady_state_permanent_bytes": primary["steady_state_permanent_bytes"],
        "peak_simultaneous_disk_bytes": primary["peak_simultaneous_disk_bytes"],
        "peak_total_across_volumes_bytes": primary["peak_total_across_volumes_bytes"],
        "streaming_vs_full_extraction": {
            "streaming_classwise_temp_bytes": streaming_temp_bytes,
            "full_extraction_temp_bytes": full_extraction_temp_bytes,
            "low_localized_peak_streaming_bytes": low_streaming["peak_simultaneous_disk_bytes"],
            "low_localized_peak_full_bytes": low_full["peak_simultaneous_disk_bytes"],
            "high_upper_bound_peak_streaming_bytes": high_streaming["peak_simultaneous_disk_bytes"],
            "high_upper_bound_peak_full_bytes": high_full["peak_simultaneous_disk_bytes"],
            "low_localized_fits_streaming": low_streaming["fits_on_destination"],
            "low_localized_fits_full": low_full["fits_on_destination"],
            "high_upper_bound_fits_streaming": high_streaming["fits_on_destination"],
            "high_upper_bound_fits_full": high_full["fits_on_destination"],
        },
        "uncertainty_bounds": {
            "validation_annotations_measured": annotation_counts is not None,
            "validation_candidate_eligible_images": val_eligible,
            "validation_candidate_valid_boxes": val_boxes,
            "train_annotations_measured": has_train_boxes,
            "train_candidate_valid_boxes": train_boxes,
            "train_annotations_present_locally": train_xml_count >= 544_546 or bool(train_bbox_path),
            "low_localized_sources": low_sources,
            "low_localized_instances": low_instances,
            "high_upper_bound_sources": high_sources,
            "high_upper_bound_instances": high_instances,
            "sample_confidence_intervals": (sample_rates or {}).get("confidence_intervals"),
            "notes": (
                (
                    f"Candidate counts measured from complete train ({train_annotated:,} sources, {train_boxes:,} valid boxes) "
                    f"and validation ({val_eligible:,} sources, {val_boxes:,} valid boxes) XML inventories; "
                    f"final eligibility still requires JPEG decode and EXIF/coordinate verification, "
                    f"while stress case uses full 1,331,167 ILSVRC2012 images."
                )
                if has_train_boxes and train_boxes is not None
                else (
                    "Planning proxy only, pending verified inventory. Reference scenario uses 544,546 train "
                    "images + measured validation box density, while stress case uses full 1,331,167 ILSVRC2012 images."
                )
            ),
        },
        "scenarios": scenarios,
        "existing_local_inventory": {
            "val_tar": str(val_tar_path) if val_tar_path else None,
            "val_tar_bytes": val_tar_path.stat().st_size if val_tar_path and val_tar_path.is_file() else 0,
            "val_tgz": str(val_tgz_path) if val_tgz_path else None,
            "val_tgz_bytes": val_tgz_path.stat().st_size if val_tgz_path and val_tgz_path.is_file() else 0,
            "train_bbox": str(train_bbox_path) if train_bbox_path else None,
            "train_bbox_bytes": train_bbox_path.stat().st_size if train_bbox_path and train_bbox_path.is_file() else 0,
            "devkit_archive": str(devkit_path) if devkit_path else None,
            "devkit_archive_bytes": devkit_path.stat().st_size if devkit_path and devkit_path.is_file() else 0,
            "extracted_val_xml_dir": str(val_xml_dir) if val_xml_count else None,
            "extracted_val_xml_count": val_xml_count,
            "extracted_val_xml_bytes": val_xml_bytes,
            "extracted_val_img_dir": str(val_img_dir) if val_img_count else None,
            "extracted_val_img_count": val_img_count,
            "extracted_val_img_bytes": val_img_bytes,
            "shared_checkpoints_bytes": checkpoint_sizes,
            "shared_checkpoints_total_bytes": sum(checkpoint_sizes.values()),
            "missing_selective_downloads": missing_downloads,
            "smoke_v1_1_detected": measured_v11 is not None,
            "smoke_v1_2_detected": measured_v12 is not None,
            "smoke_v1_3_detected": measured_v13 is not None,
            "smoke_v1_3_c0_detected": measured_v13_c0 is not None,
        },
        "rates": {
            "bytes_per_jpeg": bytes_per_jpeg,
            "bytes_per_xml": bytes_per_xml,
            "bytes_per_final_rgb_png": bytes_per_final_rgb_png,
            "bytes_per_final_mask_row": bytes_per_final_mask_row,
            "bytes_per_mask_blob": bytes_per_mask_blob,
            "fixed_per_run_bytes": fixed_per_run_bytes,
            "linear_qc_per_source": linear_qc_per_source,
            "linear_qc_per_instance": linear_qc_per_instance,
        },
        "reduction_vs_v1_1": {
            "v1_1_naive_projection_bytes": V1_1_NAIVE_PROJECTION_BYTES,
            "v1_1_projected_low_bytes": v1_1_projected_low_bytes,
            "v1_1_projected_high_bytes": v1_1_projected_high_bytes,
            "v1_2_low_localized_steady_state_bytes": low_steady,
            "v1_2_high_upper_bound_steady_state_bytes": high_steady,
            "savings_low_vs_v1_1_naive_bytes": V1_1_NAIVE_PROJECTION_BYTES - low_steady,
            "savings_low_vs_v1_1_naive_pct": round((V1_1_NAIVE_PROJECTION_BYTES - low_steady) / V1_1_NAIVE_PROJECTION_BYTES * 100.0, 2),
            "savings_high_vs_v1_1_naive_bytes": V1_1_NAIVE_PROJECTION_BYTES - high_steady,
            "savings_high_vs_v1_1_naive_pct": round((V1_1_NAIVE_PROJECTION_BYTES - high_steady) / V1_1_NAIVE_PROJECTION_BYTES * 100.0, 2),
            "savings_low_vs_v1_1_projected_bytes": v1_1_projected_low_bytes - low_steady,
            "savings_low_vs_v1_1_projected_pct": round((v1_1_projected_low_bytes - low_steady) / v1_1_projected_low_bytes * 100.0, 2),
            "savings_high_vs_v1_1_projected_bytes": v1_1_projected_high_bytes - high_steady,
            "savings_high_vs_v1_1_projected_pct": round((v1_1_projected_high_bytes - high_steady) / v1_1_projected_high_bytes * 100.0, 2),
            "smoke_measured_comparison": smoke_cmp,
        },
    }
