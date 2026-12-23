"""Dataset-independent matched cohort construction, leakage checks, and reporting.

Consumes completed ``ImageNet-Instance-Foreground`` and ``ImageNet-BBox``
manifests plus a versioned ``ClassSplit`` partition manifest to emit:
- ``cohort.csv`` (``instance_id,partition``), compatible with ``standard_vit.data.cohort_assignments``.
- ``cohort_report.json`` with unique source counts, extracted instances, exposures,
  per-class distribution, conflicting source labels, duplicate/quarantine dispositions,
  known/unknown coverage, and eligibility rules.

Never treats historical raw bounding-box counts as accepted cohort size.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import re
from typing import Any, Mapping
import xml.etree.ElementTree as ET

from pyarrow.parquet import ParquetFile

from experiments.exposure import DISALLOWED_DISPOSITIONS
from experiments.partition import validate_partition_manifest
from standard_vit.data import (
    ELIGIBLE,
    PARTITIONS,
    ClassSplit,
    active_membership,
    rooted,
)
from standard_vit.repro import MASTER_SEED, SEED_DERIVATION_VERSION, atomic_write, json_digest, seed, write_json

DEFAULT_EXPOSURE_POLICY = "repeat_per_instance"
KNOWN_VAL_POLICIES = ("split_official_val", "split_official_train_sources")
METADATA_COLUMNS = (
    "instance_id",
    "source_image_id",
    "source_split",
    "box_idx",
    "wnid",
    "disposition",
    "active_membership",
    "bbox_image_path",
    "final_image_path",
    "source_image_sha256",
    "final_image_sha256",
    "bbox_annotation_path",
    "source_xml_sha256",
)


def _quantile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _class_dist_summary(counts: Counter) -> dict[str, Any]:
    if not counts:
        return {"class_count": 0, "total": 0, "min": 0, "median": 0.0, "max": 0, "imbalance_ratio_max_min": None}
    vals = sorted(counts.values())
    return {
        "class_count": len(vals),
        "total": int(sum(vals)),
        "min": int(vals[0]),
        "p10": round(_quantile(vals, 0.10), 2),
        "median": round(_quantile(vals, 0.50), 2),
        "p90": round(_quantile(vals, 0.90), 2),
        "max": int(vals[-1]),
        "imbalance_ratio_max_min": round(vals[-1] / vals[0], 3) if vals[0] > 0 else None,
        "per_wnid": dict(sorted(counts.items())),
    }


def _read_metadata_rows(manifest_path: Path) -> list[dict[str, Any]]:
    suffix = manifest_path.suffix.lower()
    if suffix == ".parquet":
        rows: list[dict[str, Any]] = []
        with ParquetFile(manifest_path) as parquet:
            missing = set(METADATA_COLUMNS) - set(parquet.schema_arrow.names)
            if missing:
                raise ValueError(f"Metadata Parquet missing required columns: {sorted(missing)}")
            for batch in parquet.iter_batches(batch_size=8192, columns=list(METADATA_COLUMNS)):
                rows.extend(batch.to_pylist())
        return rows
    if suffix == ".csv":
        with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = set(METADATA_COLUMNS) - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"Metadata CSV missing required columns: {sorted(missing)}")
            return list(reader)
    raise ValueError(f"Unsupported metadata manifest format: {manifest_path}")


def _xml_object_wnids(xml_path: Path) -> set[str]:
    root = ET.parse(xml_path).getroot()
    tags: set[str] = set()
    for obj in root.findall("object"):
        text = obj.findtext("name", default="").strip()
        if text:
            tags.add(text)
    return tags


def _assign_source_groups(
    sources_by_wnid: Mapping[str, list[str]],
    *,
    fractions: Mapping[str, float],
    cohort_version: str,
    stream: str,
) -> dict[str, str]:
    """Deterministically partition source IDs per WNID while preserving exact class coverage."""
    assignments: dict[str, str] = {}
    ordered_parts = sorted(fractions.items(), key=lambda item: item[0])
    for wnid, sids in sorted(sources_by_wnid.items()):
        ordered = sorted(sids)
        if len(ordered) < len(ordered_parts):
            raise ValueError(
                f"Class {wnid} has only {len(ordered)} eligible source(s), fewer than "
                f"required split count {len(ordered_parts)} for {sorted(fractions)}"
            )
        rng = random.Random(seed("cohort_partition", source=wnid, run=cohort_version, stream=stream))
        rng.shuffle(ordered)
        # Allocate at least 1 source to every requested partition, remainder by cumulative fraction.
        counts = {name: 1 for name, _ in ordered_parts}
        remaining = len(ordered) - len(ordered_parts)
        if remaining > 0:
            total_frac = sum(frac for _, frac in ordered_parts)
            raw_extra = [(name, remaining * (frac / total_frac)) for name, frac in ordered_parts]
            for name, val in raw_extra:
                counts[name] += int(val)
            leftover = len(ordered) - sum(counts.values())
            for name, _ in sorted(raw_extra, key=lambda item: (-(item[1] - int(item[1])), item[0]))[:leftover]:
                counts[name] += 1
        offset = 0
        for name, _ in ordered_parts:
            take = counts[name]
            for sid in ordered[offset:offset + take]:
                assignments[sid] = name
            offset += take
    return assignments


def build_matched_cohort(
    *,
    bbox_root: Path | str,
    foreground_root: Path | str,
    class_split_path: Path | str,
    cohort_version: str = "cohort_v1",
    exposure_policy: str = DEFAULT_EXPOSURE_POLICY,
    known_eval_source_policy: str = "split_official_val",
    known_val_fraction: float = 0.5,
    known_train_val_fraction: float = 0.05,
    known_train_test_fraction: float = 0.05,
    require_approved_split: bool = True,
    check_xml_unknown_exposure: bool = True,
    allow_conflicting_source_labels: bool = False,
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Construct a source-disjoint, duplicate-safe matched cohort and detailed audit report."""
    if exposure_policy != DEFAULT_EXPOSURE_POLICY:
        raise ValueError(
            f"Unsupported exposure_policy {exposure_policy!r}; approved ResNet-50 policy is {DEFAULT_EXPOSURE_POLICY!r}"
        )
    if known_eval_source_policy not in KNOWN_VAL_POLICIES:
        raise ValueError(f"Unsupported known_eval_source_policy: {known_eval_source_policy!r}")
    if not (0.0 < known_val_fraction < 1.0):
        raise ValueError("known_val_fraction must lie strictly in (0, 1)")
    if not (0.0 < known_train_val_fraction < 0.5 and 0.0 < known_train_test_fraction < 0.5):
        raise ValueError("known_train_val_fraction and known_train_test_fraction must lie in (0, 0.5)")

    bbox_root = Path(bbox_root).resolve()
    foreground_root = Path(foreground_root).resolve()
    class_split_path = Path(class_split_path).resolve()
    split_validation = validate_partition_manifest(class_split_path, require_approved=require_approved_split)
    if json.loads(class_split_path.read_text(encoding="utf-8-sig")).get("partition_name") == "cand_700k_100uv_200u":
        if known_eval_source_policy != "split_official_val" or known_val_fraction != 0.5:
            raise ValueError("Final study requires a 50/50 official-validation source split")
        canonical = json.loads((bbox_root / "metadata/class_mapping.json").read_text(encoding="utf-8-sig"))
        validate_partition_manifest(class_split_path, canonical_wnids=list(canonical), require_approved=require_approved_split)
    classes = ClassSplit.from_json(class_split_path)
    manifest_path = foreground_root / "annotations" / "metadata.parquet"
    if not manifest_path.is_file():
        csv_fallback = foreground_root / "annotations" / "metadata.csv"
        if csv_fallback.is_file():
            manifest_path = csv_fallback
        else:
            raise FileNotFoundError(f"Missing foreground metadata manifest under {foreground_root / 'annotations'}")

    active = active_membership(foreground_root)
    rows = _read_metadata_rows(manifest_path)

    disposition_counts: Counter = Counter()
    seen_instances: set[str] = set()
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_meta: dict[str, tuple[str, str, str, str]] = {}
    excluded_reasons: Counter = Counter()
    conflicting_source_labels: dict[str, list[str]] = {}
    unknown_exposure_sources: dict[str, list[str]] = {}
    sha_to_sources: dict[str, set[str]] = defaultdict(set)

    known_set = classes.partitions["known_train"]
    unknown_val_set = classes.partitions["unknown_validation"]
    unknown_test_set = classes.partitions["unknown_test"]

    for row in rows:
        iid = str(row["instance_id"])
        if iid in seen_instances:
            raise ValueError(f"Duplicate instance_id in metadata manifest: {iid}")
        seen_instances.add(iid)

        disp = str(row["disposition"])
        disposition_counts[disp] += 1
        is_active = str(row["active_membership"]).lower() == "true"

        if disp in DISALLOWED_DISPOSITIONS or disp not in ELIGIBLE or not is_active:
            excluded_reasons[f"disposition:{disp}" if disp not in ELIGIBLE else "inactive_membership"] += 1
            continue

        sid = str(row["source_image_id"])
        split = str(row["source_split"])
        wnid = str(row["wnid"])
        src_sha = str(row["source_image_sha256"])
        xml_sha = str(row["source_xml_sha256"])
        rel_img = str(row["final_image_path"])
        rel_xml = str(row["bbox_annotation_path"])

        if split not in ("train", "validation"):
            raise ValueError(f"Invalid source_split {split!r} for {iid}")
        if not re.fullmatch(r"[0-9a-f]{64}", src_sha) or not re.fullmatch(r"[0-9a-f]{64}", xml_sha):
            raise ValueError(f"Invalid SHA-256 metadata for {iid}")
        if active.get(iid) != (split, wnid, rel_img):
            raise ValueError(f"Metadata disagrees with active split membership CSV for {iid}")

        meta_key = (split, src_sha, xml_sha, rel_xml)
        if source_meta.setdefault(sid, meta_key) != meta_key:
            raise ValueError(f"Source {sid} has conflicting split, SHA-256, or XML provenance")
        sha_to_sources[src_sha].add(sid)
        by_source[sid].append(row)

    # Detect multi-label conflicts across repeated exposures of the same source image.
    for sid, srows in sorted(by_source.items()):
        wnids = sorted({str(r["wnid"]) for r in srows})
        if len(wnids) > 1:
            conflicting_source_labels[sid] = wnids
    if conflicting_source_labels and not allow_conflicting_source_labels:
        raise ValueError(
            f"Detected {len(conflicting_source_labels)} source image(s) with conflicting labels "
            f"across repeated exposures: {sorted(conflicting_source_labels)[:5]}"
        )

    # Group eligible sources linked by identical source_image_sha256 so exact duplicates never leak.
    # Conflicting split/partition across shared SHA-256 fails closed.
    sha_conflicts = {sha: sorted(sids) for sha, sids in sha_to_sources.items() if len(sids) > 1}
    if sha_conflicts:
        raise ValueError(
            f"Found {len(sha_conflicts)} exact-duplicate source SHA-256 digest(s) spanning multiple active "
            f"source IDs; quarantine duplicates before cohort construction"
        )

    # Separate eligible candidate sources while scanning XMLs for annotated unknown-class exposure.
    known_train_candidates: dict[str, list[str]] = defaultdict(list)
    known_val_candidates: dict[str, list[str]] = defaultdict(list)
    unknown_val_sources: list[str] = []
    unknown_test_sources: list[str] = []
    excluded_conflicting_sids = set(conflicting_source_labels)

    for sid, srows in sorted(by_source.items()):
        if sid in excluded_conflicting_sids:
            excluded_reasons["conflicting_source_labels"] += len(srows)
            continue
        split, _src_sha, _xml_sha, rel_xml = source_meta[sid]
        wnid = str(srows[0]["wnid"])
        if wnid in known_set:
            if split == "train":
                if check_xml_unknown_exposure:
                    xml_path = rooted(bbox_root, rel_xml)
                    tags = _xml_object_wnids(xml_path)
                    non_known = sorted(t for t in tags if t not in known_set)
                    if non_known:
                        unknown_exposure_sources[sid] = non_known
                        excluded_reasons["annotated_non_known_in_train_xml"] += len(srows)
                        continue
                known_train_candidates[wnid].append(sid)
            else:
                known_val_candidates[wnid].append(sid)
        elif wnid in unknown_val_set:
            if split == "validation":
                unknown_val_sources.append(sid)
            else:
                excluded_reasons["unknown_val_official_train_unused"] += len(srows)
        elif wnid in unknown_test_set:
            if split == "validation":
                unknown_test_sources.append(sid)
            else:
                excluded_reasons["unknown_test_official_train_unused"] += len(srows)
        else:
            excluded_reasons["wnid_outside_class_split"] += len(srows)

    source_to_partition: dict[str, str] = {}
    if known_eval_source_policy == "split_official_val":
        for sids in known_train_candidates.values():
            for sid in sids:
                source_to_partition[sid] = "known_train"
        val_assign = _assign_source_groups(
            known_val_candidates,
            fractions={"known_validation": known_val_fraction, "known_test": 1.0 - known_val_fraction},
            cohort_version=cohort_version,
            stream="known_official_val",
        )
        source_to_partition.update(val_assign)
    else:
        train_frac = 1.0 - known_train_val_fraction - known_train_test_fraction
        train_assign = _assign_source_groups(
            known_train_candidates,
            fractions={
                "known_train": train_frac,
                "known_validation": known_train_val_fraction,
                "known_test": known_train_test_fraction,
            },
            cohort_version=cohort_version,
            stream="known_official_train",
        )
        source_to_partition.update(train_assign)
        for sids in known_val_candidates.values():
            excluded_reasons["known_official_val_unused_under_train_split_policy"] += len(sids)

    for sid in unknown_val_sources:
        source_to_partition[sid] = "unknown_validation"
    for sid in unknown_test_sources:
        source_to_partition[sid] = "unknown_test"

    # Build final instance-level matched exposure list (repeat_per_instance).
    assignments: list[tuple[str, str]] = []
    partition_sources: dict[str, set[str]] = {p: set() for p in PARTITIONS}
    partition_class_counts: dict[str, Counter] = {p: Counter() for p in PARTITIONS}
    partition_source_exposures: dict[str, Counter] = {p: Counter() for p in PARTITIONS}
    for sid, part in sorted(source_to_partition.items()):
        for row in sorted(by_source[sid], key=lambda r: int(r["box_idx"])):
            iid = str(row["instance_id"])
            wnid = str(row["wnid"])
            assignments.append((iid, part))
            partition_sources[part].add(sid)
            partition_class_counts[part][wnid] += 1
            partition_source_exposures[part][sid] += 1
    assignments.sort(key=lambda item: item[0])

    # Final safety verification: zero source overlap across partitions and complete class coverage.
    seen_sids: dict[str, str] = {}
    for part, sids in partition_sources.items():
        for sid in sids:
            if sid in seen_sids and seen_sids[sid] != part:
                raise RuntimeError(f"Internal source leakage detected for {sid}")
            seen_sids[sid] = part
    coverage_gaps = {}
    for part in PARTITIONS:
        expected = classes.partitions[part]
        actual = set(partition_class_counts[part])
        if actual != expected:
            coverage_gaps[part] = sorted(expected - actual)
    if coverage_gaps:
        raise ValueError(f"Matched cohort lacks class coverage for: {coverage_gaps}")

    report = {
        "schema": 1,
        "cohort_version": cohort_version,
        "exposure_policy": exposure_policy,
        "known_eval_source_policy": known_eval_source_policy,
        "master_seed": MASTER_SEED,
        "seed_derivation_version": SEED_DERIVATION_VERSION,
        "class_split_validation": split_validation,
        "eligibility_rules": {
            "allowed_dispositions": sorted(ELIGIBLE),
            "disallowed_dispositions": sorted(DISALLOWED_DISPOSITIONS),
            "require_active_membership": True,
            "known_train_official_split_only": "train",
            "unknown_eval_official_split_only": "validation",
            "check_xml_unknown_exposure": check_xml_unknown_exposure,
            "allow_conflicting_source_labels": allow_conflicting_source_labels,
            "source_image_grouping": "strict_disjoint_across_partitions",
            "exact_sha256_duplicate_policy": "fail_closed_if_spanning_active_sources",
        },
        "totals": {
            "metadata_rows_scanned": len(rows),
            "unique_source_images": len(seen_sids),
            "extracted_object_instances": len(assignments),
            "sample_exposures_per_epoch": len(assignments),
            "known_train_exposures": len(partition_class_counts["known_train"])
            and sum(partition_class_counts["known_train"].values()),
            "multi_instance_sources": sum(
                1 for part_cnt in partition_source_exposures.values() for c in part_cnt.values() if c > 1
            ),
            "max_instances_per_source": max(
                (c for part_cnt in partition_source_exposures.values() for c in part_cnt.values()), default=0
            ),
        },
        "disposition_counts": dict(sorted(disposition_counts.items())),
        "duplicate_and_quarantine_dispositions": {
            "duplicate": int(disposition_counts.get("duplicate", 0)),
            "quarantine": int(disposition_counts.get("quarantine", 0)),
            "rejected": int(disposition_counts.get("REJECTED", 0)),
        },
        "excluded_instance_counts_by_reason": dict(sorted(excluded_reasons.items())),
        "conflicting_source_labels": {
            "count": len(conflicting_source_labels),
            "examples": dict(list(sorted(conflicting_source_labels.items()))[:10]),
        },
        "annotated_unknown_training_exposure": {
            "count": len(unknown_exposure_sources),
            "examples": dict(list(sorted(unknown_exposure_sources.items()))[:10]),
        },
        "class_coverage": {
            part: {
                "expected": len(classes.partitions[part]),
                "actual": len(partition_class_counts[part]),
                "unique_source_images": len(partition_sources[part]),
                "instance_exposures": int(sum(partition_class_counts[part].values())),
            }
            for part in PARTITIONS
        },
        "per_class_sample_distribution": {
            part: _class_dist_summary(partition_class_counts[part]) for part in PARTITIONS
        },
        "cohort_assignments_sha256": json_digest(assignments),
    }
    return assignments, report


def write_cohort_outputs(
    assignments: list[tuple[str, str]],
    report: Mapping[str, Any],
    *,
    cohort_csv_path: Path | str,
    report_json_path: Path | str,
) -> None:
    cohort_csv_path = Path(cohort_csv_path)
    report_json_path = Path(report_json_path)
    if cohort_csv_path.exists() or report_json_path.exists():
        raise FileExistsError("Use new output paths for cohort CSV and report JSON")

    def _write_csv(stream) -> None:
        stream.write(b"instance_id,partition\n")
        for iid, part in assignments:
            stream.write(f"{iid},{part}\n".encode("utf-8"))

    atomic_write(cohort_csv_path, _write_csv)
    write_json(report_json_path, dict(report))
