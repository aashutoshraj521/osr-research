"""Verified NVMe dataset relocation contract preserving immutable production provenance (BUG-018).

Allows downstream training and evaluation consumers to read verified copies of
``ImageNet-BBox`` and ``ImageNet-Instance-Foreground`` from an alternate root (such as
an NVMe SSD) ONLY when an explicit, checksummed relocation receipt binds the relocated
copy back to the original production configuration, run ID, signature, construction
receipt, reproducibility manifest, integrity report, and byte-identical artifact snapshot.

Never modifies original production provenance or makes relocated data appear to have
been constructed at the destination path.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import yaml

from workspace import live_path, provenance_path
from completion import (
    BBOX,
    CONSTRUCTION_RECEIPT,
    FG,
    REPRO,
    REQUIRED_FILES,
    artifact_snapshot,
    atomic_json,
    digest_file,
    provenance_signature,
    read_construction,
)

RELOCATION_SCHEMA = 1
RELOCATION_KIND = "osr_verified_dataset_relocation_v1"
RELOCATION_RECEIPT = "relocation_receipt.json"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"Invalid or missing SHA-256 for {label}: {value!r}")
    return value


def _reject_symlink_chain(path: Path, stop_at: Path | None = None) -> None:
    cur = path
    while True:
        if cur.is_symlink():
            raise ValueError(f"Refusing symlinked relocation path: {cur}")
        if stop_at is not None and cur == stop_at:
            break
        if cur.parent == cur:
            break
        cur = cur.parent


def _norm_root(path: Path | str) -> Path:
    return live_path(path)


def _check_snapshot_dict(value: Any, label: str) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or not _SHA256_RE.fullmatch(str(value.get("sha256", "")))
        or not isinstance(value.get("counts"), dict)
    ):
        raise ValueError(f"Malformed snapshot in relocation receipt ({label})")
    counts = value["counts"]
    for key in ("original_images", "original_xml", "foreground_images"):
        if type(counts.get(key)) is not int or counts[key] < 0:
            raise ValueError(f"Invalid snapshot count {key!r} in relocation receipt ({label})")
    return {"sha256": value["sha256"], "counts": dict(counts)}


def publish_relocation_receipt(
    *,
    original_root: Path | str,
    destination_root: Path | str,
    production_config_path: Path | str,
    output_path: Path | str,
    migration_log_path: Path | str | None = None,
    deep: bool = True,
) -> dict[str, Any]:
    """Verify a completed dataset copy and publish an immutable relocation receipt.

    Reads ``original_root`` and ``destination_root`` strictly read-only without modifying
    either dataset tree or rewriting any original production provenance.
    """
    orig = _norm_root(original_root)
    dest = _norm_root(destination_root)
    cfg_path = _norm_root(production_config_path)
    out = live_path(output_path)
    if orig == dest:
        raise ValueError("Relocation destination_root must differ from original_root")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing relocation receipt: {out}")
    for root in (orig, dest):
        _reject_symlink_chain(root)
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset root does not exist: {root}")
    production = yaml.safe_load(cfg_path.read_text(encoding="utf-8-sig"))
    if not isinstance(production, dict):
        raise ValueError("Effective production config must be a YAML mapping")
    if provenance_path(production["destination"]) != orig:
        raise ValueError("original_root disagrees with effective production config destination")

    cfg_sha = digest_file(cfg_path)
    orig_repro_path = orig / REPRO
    orig_report_path = orig / FG / "reports" / "DATASET_INTEGRITY_REPORT.md"
    orig_receipt_path = orig / CONSTRUCTION_RECEIPT
    dest_receipt_path = dest / CONSTRUCTION_RECEIPT
    for req in (orig_repro_path, orig_report_path, orig_receipt_path, dest_receipt_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required relocation input: {req}")

    orig_repro = json.loads(orig_repro_path.read_text(encoding="utf-8"))
    signature = provenance_signature(orig_repro)
    if orig_repro.get("config_sha256") != cfg_sha or provenance_path(orig_repro["root"]) != orig:
        raise ValueError("Original reproducibility manifest disagrees with production config or root")

    orig_receipt, _ = read_construction(orig, signature, deep=deep)
    dest_receipt, dest_repro = read_construction(dest, signature, deep=deep)
    orig_receipt_sha = digest_file(orig_receipt_path)
    dest_receipt_sha = digest_file(dest_receipt_path)
    if orig_receipt_sha != dest_receipt_sha:
        raise ValueError("Destination construction_complete.json bytes differ from original")
    if dest_repro != orig_repro:
        raise ValueError("Destination REPRODUCIBILITY_MANIFEST.json differs from original")

    orig_snap = orig_receipt["snapshot"] if not deep else artifact_snapshot(orig)
    dest_snap = dest_receipt["snapshot"] if not deep else artifact_snapshot(dest)
    if orig_snap != dest_snap:
        raise ValueError("Relocated dataset artifact snapshot differs from original")

    orig_report_sha = digest_file(orig_report_path)
    if digest_file(dest / FG / "reports" / "DATASET_INTEGRITY_REPORT.md") != orig_report_sha:
        raise ValueError("Destination DATASET_INTEGRITY_REPORT.md differs from original")

    payload: dict[str, Any] = {
        "schema": RELOCATION_SCHEMA,
        "kind": RELOCATION_KIND,
        "original_run_id": orig_repro["run_id"],
        "original_signature": signature,
        "original_production_config_path": str(cfg_path),
        "original_production_config_sha256": cfg_sha,
        "original_root": str(orig),
        "destination_root": str(dest),
        "destination_bbox_root": str(dest / BBOX),
        "destination_foreground_root": str(dest / FG),
        "original_construction_receipt_path": str(orig_receipt_path),
        "original_construction_receipt_sha256": orig_receipt_sha,
        "destination_construction_receipt_sha256": dest_receipt_sha,
        "original_repro_manifest_sha256": digest_file(orig_repro_path),
        "original_integrity_report_sha256": orig_report_sha,
        "original_snapshot": orig_snap,
        "destination_snapshot": dest_snap,
        "deep_verified": bool(deep),
        "migration_log_path": str(live_path(migration_log_path)) if migration_log_path else None,
        "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    atomic_json(out, payload)
    return payload


def validate_relocation_evidence(
    relocation_path: Path | str,
    *,
    trusted_sha256: str | None,
    production_config_path: Path | str,
    production: dict[str, Any],
    bbox_root: Path | str,
    foreground_root: Path | str,
    repro_manifest: dict[str, Any],
    integrity_report_path: Path | str,
    deep: bool = False,
) -> dict[str, Any]:
    """Fail-closed validation of relocation evidence binding alternate roots to original provenance."""
    rel_path = live_path(relocation_path)
    production_config_path = live_path(production_config_path)
    integrity_report_path = live_path(integrity_report_path)
    if not rel_path.is_file():
        raise FileNotFoundError(f"Relocation evidence file missing: {rel_path}")
    expected_sha = _require_sha256(trusted_sha256, "relocation_evidence_sha256")
    actual_sha = digest_file(rel_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"Relocation evidence SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )

    rec = json.loads(rel_path.read_text(encoding="utf-8-sig"))
    if not isinstance(rec, dict):
        raise ValueError("Relocation evidence must be a JSON object")
    required_fields = {
        "schema",
        "kind",
        "original_run_id",
        "original_signature",
        "original_production_config_sha256",
        "original_root",
        "destination_root",
        "destination_bbox_root",
        "destination_foreground_root",
        "original_construction_receipt_sha256",
        "destination_construction_receipt_sha256",
        "original_repro_manifest_sha256",
        "original_integrity_report_sha256",
        "original_snapshot",
        "destination_snapshot",
    }
    missing = sorted(required_fields - set(rec))
    if missing:
        raise ValueError(f"Relocation evidence missing required fields: {missing}")
    if rec["schema"] != RELOCATION_SCHEMA or rec["kind"] != RELOCATION_KIND:
        raise ValueError(f"Unsupported relocation evidence schema/kind: {rec['schema']!r} / {rec['kind']!r}")

    orig_root = provenance_path(production["destination"])
    dest_root = _norm_root(rec["destination_root"])
    bbox = _norm_root(bbox_root)
    fg = _norm_root(foreground_root)
    cfg_sha = digest_file(production_config_path)
    signature = provenance_signature(repro_manifest)

    if provenance_path(rec["original_root"]) != orig_root:
        raise ValueError("Relocation evidence original_root disagrees with production config destination")
    if rec.get("original_construction_receipt_path") and (
        provenance_path(rec["original_construction_receipt_path"]) != orig_root / CONSTRUCTION_RECEIPT
    ):
        raise ValueError("Original receipt provenance path disagrees with original root")
    if orig_root == dest_root:
        raise ValueError("Relocation evidence destination_root must differ from original_root")
    _reject_symlink_chain(dest_root)
    _reject_symlink_chain(bbox, stop_at=dest_root)
    _reject_symlink_chain(fg, stop_at=dest_root)

    if _norm_root(rec["destination_bbox_root"]) != bbox or bbox != dest_root / BBOX:
        raise ValueError("Relocated bbox_root does not match verified relocation destination_bbox_root")
    if _norm_root(rec["destination_foreground_root"]) != fg or fg != dest_root / FG:
        raise ValueError("Relocated foreground_root does not match verified relocation destination_foreground_root")

    if rec["original_production_config_sha256"] != cfg_sha:
        raise ValueError("Relocation evidence production config SHA-256 mismatch")
    if repro_manifest.get("config_sha256") != cfg_sha:
        raise ValueError("Reproducibility manifest config SHA-256 disagrees with production config")
    if provenance_path(repro_manifest["root"]) != orig_root:
        raise ValueError(
            "Reproducibility manifest root was altered; relocated data must retain original production root"
        )
    if rec["original_signature"] != signature:
        raise ValueError("Relocation evidence provenance signature mismatch")
    if rec["original_run_id"] != repro_manifest.get("run_id") or not str(rec["original_run_id"]).startswith("run_prod_"):
        raise ValueError("Relocation evidence original_run_id mismatch")

    repro_path = fg / "reports" / "REPRODUCIBILITY_MANIFEST.json"
    if digest_file(repro_path) != _require_sha256(
        rec["original_repro_manifest_sha256"], "original_repro_manifest_sha256"
    ):
        raise ValueError("Relocated REPRODUCIBILITY_MANIFEST.json digest disagrees with relocation evidence")
    if digest_file(integrity_report_path) != _require_sha256(
        rec["original_integrity_report_sha256"], "original_integrity_report_sha256"
    ):
        raise ValueError("Relocated DATASET_INTEGRITY_REPORT.md digest disagrees with relocation evidence")

    orig_rcpt_sha = _require_sha256(
        rec["original_construction_receipt_sha256"], "original_construction_receipt_sha256"
    )
    dest_rcpt_sha = _require_sha256(
        rec["destination_construction_receipt_sha256"], "destination_construction_receipt_sha256"
    )
    if orig_rcpt_sha != dest_rcpt_sha:
        raise ValueError("Original and destination construction receipt digests disagree")
    dest_rcpt_path = dest_root / CONSTRUCTION_RECEIPT
    if not dest_rcpt_path.is_file() or digest_file(dest_rcpt_path) != dest_rcpt_sha:
        raise ValueError("Destination construction_complete.json missing or tampered")

    orig_snap = _check_snapshot_dict(rec["original_snapshot"], "original_snapshot")
    dest_snap = _check_snapshot_dict(rec["destination_snapshot"], "destination_snapshot")
    if orig_snap != dest_snap:
        raise ValueError("Original and destination artifact snapshots disagree in relocation evidence")

    dest_receipt, _ = read_construction(dest_root, signature, deep=deep)
    if dest_receipt.get("snapshot") != dest_snap:
        raise ValueError("Destination construction receipt snapshot disagrees with relocation evidence")

    if any(not (dest_root / rel).is_file() for rel in REQUIRED_FILES):
        raise ValueError("Relocated dataset root is missing required completion artifacts")

    return {
        "verified": True,
        "relocation_evidence_sha256": actual_sha,
        "original_run_id": rec["original_run_id"],
        "original_signature": signature,
        "original_root": str(orig_root),
        "destination_root": str(dest_root),
        "snapshot_sha256": dest_snap["sha256"],
        "snapshot_counts": dest_snap["counts"],
        "deep_verified": bool(deep),
    }
