"""Durable completion evidence shared by the builder, verifier and lightweight supervisor."""

import hashlib
import json
import os
from pathlib import Path
import sqlite3
from contextlib import closing


CONSTRUCTION_RECEIPT = "construction_complete.json"
SIGNATURE_KEYS = (
    "smoke", "schema_version", "preprocessing_version", "component_filtering_strategy",
    "boundary_expansion_strategy", "feature_extractor_architecture",
    "feature_extractor_checkpoint", "similarity_threshold", "methodology",
    "methodology_sha256", "parquet_compression", "inventory_sha256", "schema_sha256",
    "config_sha256", "source", "hq_revision", "weights", "python", "gpu", "cuda",
    "packages", "master_seed", "rng", "derived_seeds", "seed_v1", "determinism",
    "decoder", "peer_gt", "root",
)
BBOX = "ImageNet-BBox"
FG = "ImageNet-Instance-Foreground"
REPRO = f"{FG}/reports/REPRODUCIBILITY_MANIFEST.json"
REQUIRED_FILES = (
    "state.sqlite", f"{BBOX}/metadata/source_manifest.parquet",
    f"{BBOX}/metadata/bounding_box_manifest.parquet", f"{BBOX}/metadata/class_mapping.json",
    f"{FG}/config.yaml", f"{FG}/annotations/metadata.parquet",
    f"{FG}/annotations/metadata_schema.json", f"{FG}/annotations/class_mapping.json",
    f"{FG}/components/metadata/components.csv", f"{FG}/splits/train.csv",
    f"{FG}/splits/validation.csv", f"{FG}/reports/FAILED_INSTANCES.csv",
    f"{FG}/reports/EXCLUDED_IMAGES.csv", f"{FG}/reports/SOURCE_DATASET_STATISTICS.csv",
    f"{FG}/reports/CENTRING_VERIFICATION.csv", f"{FG}/reports/RECTANGULAR_CROP_VERIFICATION.csv",
    f"{FG}/reports/DATASET_INTEGRITY_REPORT.md", REPRO,
)


def digest_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance_signature(provenance):
    payload = {key: provenance[key] for key in SIGNATURE_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf8")).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    try:
        with part.open("w", encoding="utf8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def artifact_snapshot(root):
    """Bind every output filename and byte digest without storing a per-sample table."""
    root = Path(root)
    digest = hashlib.sha256()
    counts = {"original_images": 0, "original_xml": 0, "foreground_images": 0}
    for rel in REQUIRED_FILES:
        if not (root / rel).is_file():
            raise ValueError(f"Missing completion artifact: {rel}")
    for dataset in (BBOX, FG):
        for folder, dirs, files in os.walk(root / dataset):
            dirs.sort()
            for name in sorted(files):
                path = Path(folder) / name
                rel = path.relative_to(root).as_posix()
                if name.endswith(".part") or path.is_symlink():
                    raise ValueError(f"Uncommitted or linked completion artifact: {rel}")
                st = path.stat()
                payload_kind = None
                if rel.startswith(f"{BBOX}/images/"):
                    payload_kind = "original_images"
                elif rel.startswith(f"{BBOX}/annotations/"):
                    payload_kind = "original_xml"
                elif rel.startswith(f"{FG}/images/"):
                    payload_kind = "foreground_images"
                if payload_kind:
                    counts[payload_kind] += 1
                content = digest_file(path)
                digest.update(json.dumps([rel, st.st_size, st.st_mtime_ns, content]).encode("utf8"))
    digest.update(digest_file(root / "state.sqlite").encode("ascii"))
    return {"sha256": digest.hexdigest(), "counts": counts}


def publish_construction(root, signature, *, expected_counts=None):
    root = Path(root)
    repro = json.loads((root / REPRO).read_text(encoding="utf8"))
    counts = repro["counts"]
    if (
        repro.get("smoke") is not False or provenance_signature(repro) != signature
        or repro.get("run_id") != f"run_prod_{signature[:12]}"
        or counts.get("failed", 0) != 0
        or counts["valid_boxes"] != counts.get("extracted", 0) + counts.get("empty", 0)
    ):
        raise ValueError("Construction provenance or accounting mismatch")
    if expected_counts is not None and (counts["eligible"], counts["valid_boxes"]) != expected_counts:
        raise ValueError("Construction cohort differs from approved inventory")
    with closing(sqlite3.connect((root / "state.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if (db.execute("SELECT value FROM signature").fetchall() != [(signature,)]
                or db.execute("SELECT COUNT(*) FROM instances").fetchone()[0] != counts["valid_boxes"]
                or db.execute("SELECT COUNT(*) FROM instances WHERE mask_packed IS NOT NULL").fetchone()[0]):
            raise ValueError("Construction checkpoint is incomplete or uncompacted")
    # An interruption can leave a temporary replacement of an already audited
    # artifact. The writer owns its lock here; the final file is authoritative.
    for dataset in (root / BBOX, root / FG):
        for part in dataset.rglob("*.part"):
            if part.is_file() and part.resolve().is_relative_to(dataset.resolve()) and part.with_suffix("").is_file():
                part.unlink()
    snapshot = artifact_snapshot(root)
    if snapshot["counts"] != {
        "original_images": counts["eligible"], "original_xml": counts["eligible"],
        "foreground_images": counts.get("extracted", 0),
    }:
        raise ValueError("Construction artifact counts do not match metadata")
    receipt = {"version": 1, "signature": signature, "run_id": repro["run_id"],
               "snapshot": snapshot, "repro_sha256": digest_file(root / REPRO)}
    atomic_json(root / CONSTRUCTION_RECEIPT, receipt)
    return receipt


def read_construction(root, expected_signature, *, deep=True):
    root = Path(root)
    if not expected_signature:
        raise ValueError("Expected construction signature unavailable")
    receipt = json.loads((root / CONSTRUCTION_RECEIPT).read_text(encoding="utf8"))
    repro = json.loads((root / REPRO).read_text(encoding="utf8"))
    if (receipt.get("version") != 1 or receipt.get("signature") != expected_signature
            or provenance_signature(repro) != expected_signature or repro.get("smoke") is not False
            or receipt.get("run_id") != repro.get("run_id")
            or repro.get("run_id") != f"run_prod_{expected_signature[:12]}"
            or receipt.get("repro_sha256") != digest_file(root / REPRO)):
        raise ValueError("Construction receipt provenance mismatch")
    if any(not (root / rel).is_file() for rel in REQUIRED_FILES):
        raise ValueError("Missing construction artifact")
    if deep and receipt.get("snapshot") != artifact_snapshot(root):
        raise ValueError("Construction receipt artifact mismatch")
    return receipt, repro
