"""Bind independently approved production inputs to verified local artifacts."""

import hashlib
import json
from pathlib import Path
import re
import subprocess

from workspace import live_path, provenance_path
from .config import read_json
from .repro import digest, json_digest


REPO = Path(__file__).resolve().parents[2]
ACQUISITION = {
    "train_archive": ("ILSVRC2012_img_train.tar", 147897477120, "1d675b47d978889d74fa0da5fadfb00e"),
    "validation_archive": ("ILSVRC2012_img_val.tar", 6744924160, "29b22e2961454d5413ddabcf34fc5622"),
    "train_xml": ("ILSVRC2012_bbox_train_v2.tar.gz", 20861852, "9271167e2176350e65cfe4e546f14b17"),
    "validation_xml": ("ILSVRC2012_bbox_val_v3.tgz", 2221290, "f4cd18b5ea29fe6bbea62ec9c20d80f0"),
    "devkit_archive": ("ILSVRC2012_devkit_t12.tar.gz", 2568145, "fa75699e90414af021442c21a62c3abf"),
}


def git_commit(*, require_clean=False):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()

    if require_clean and git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Production verification requires a clean repository checkout")
    return git("rev-parse", "HEAD")


def acquisition_evidence(config, inventory, *, original_config=None):
    """Check recorded completion and resolve the canonical inputs without scanning archive bytes."""
    original_config = original_config or config
    manifest_path = live_path(Path(config["download_root"]) / "download_manifest.json")
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or not isinstance(inventory.get("sha256"), dict):
        raise ValueError("Malformed acquisition manifest or finalized inventory digests")
    paths = {}
    for key, (name, size, md5) in ACQUISITION.items():
        path = live_path(config[key])
        if path.name != name:
            raise ValueError(f"Unexpected acquisition filename: {key}")
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incomplete acquisition artifact: {key}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(inventory["sha256"].get(key))):
            raise ValueError(f"Final inventory lacks a SHA-256 for {key}")
        # Validation XML is the separately acquired, offline-verified local reference.
        if key != "validation_xml":
            item = manifest.get(name, {})
            if (not isinstance(item, dict) or item.get("status") != "complete" or item.get("expected_bytes") != size
                    or item.get("current_bytes") != size or item.get("md5") != md5
                    or provenance_path(item.get("final_path") or ".") != provenance_path(original_config[key])):
                raise ValueError(f"Acquisition manifest does not verify {name}")
        paths[key] = path
    return manifest_path, paths


def verify_archives(paths, identity):
    if not paths or paths.keys() != ACQUISITION.keys():
        raise ValueError("Verified archive paths are required for production")
    for key, path in paths.items():
        _name, size, expected_md5 = ACQUISITION[key]
        sums = hashlib.md5(), hashlib.sha256()
        with path.open("rb") as stream:
            if Path(path).stat().st_size != size:
                raise ValueError(f"Acquisition size changed for {key}")
            while block := stream.read(8 * 1024 * 1024):
                for checksum in sums:
                    checksum.update(block)
        if (sums[0].hexdigest(), sums[1].hexdigest()) != (expected_md5, identity[key]):
            raise ValueError(f"Acquisition or inventory digest mismatch for {key}")


def check_approval(path, trusted_sha256, *, dataset, receipt, settings, strategy, evidence, policy, commit,
                   model_id=None):
    """Verify the approval whose digest the researcher provides through a trusted channel."""
    expected = {
        "schema": 1, "dataset": dataset, "dataset_receipt_sha256": digest(receipt),
        "recipe_sha256": json_digest(settings), "initialization": strategy, "repository_commit": commit,
        "resource_evidence_sha256": digest(evidence), "annotation_policy_sha256": digest(policy),
        "sampling": "matched_instance_exposures",
        "input_policy": {"layout": "letterbox", "size": 224, "resampling": settings["resampling"],
                         "mean": settings["mean"], "std": settings["std"]},
        "calibration_policy": {"cohort": "known_validation", "transfer": "training_matched",
                               "known_acceptance": settings["known_acceptance"]},
    }
    if model_id is not None:
        expected["model"] = model_id
    validate_approval(path, trusted_sha256, expected)
    if not Path(policy).read_text(encoding="utf-8-sig").strip():
        raise ValueError("Document the approved resolution of annotation exposure and source-label conflicts")
    return trusted_sha256


def validate_approval(path, trusted_sha256, expected):
    payload = Path(path).read_bytes()
    if not re.fullmatch(r"[a-f0-9]{64}", trusted_sha256 or "") or hashlib.sha256(payload).hexdigest() != trusted_sha256:
        raise ValueError("Researcher approval SHA-256 is missing or differs")
    approval = json.loads(payload)
    if not isinstance(approval, dict):
        raise ValueError("Researcher approval must be a JSON object")
    mismatches = sorted(key for key, value in expected.items() if approval.get(key) != value)
    if mismatches:
        raise ValueError(f"Researcher approval is missing or stale for: {', '.join(mismatches)}")
