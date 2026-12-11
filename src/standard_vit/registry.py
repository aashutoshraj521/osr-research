"""Persistent, per-condition experiment lifecycle and checkpoint records."""

from pathlib import Path

from .config import read_json
from .engine import epoch_path
from .repro import digest, write_json


STATUSES = {
    "implementation_pending", "implementation_verified", "waiting_for_datasets",
    "ready_for_authorized_training", "running", "interrupted", "failed", "completed",
    "experimentally_verified",
}


def register_run(directory, run, status, *, error=None, evaluations=None):
    if status not in STATUSES:
        raise ValueError(f"Unknown experiment status: {status}")
    progress_path = directory / "progress.json"
    progress = read_json(progress_path) if progress_path.is_file() else None
    checkpoints = {}
    if progress:
        for kind, key in (("latest", "epoch"), ("best", "best_epoch")):
            checkpoints[kind] = {"path": str(epoch_path(directory, progress[key]).resolve()),
                                 "sha256": progress[f"{kind}_sha256"], "epoch": progress[key]}
    record = {"schema": 1, "status": status, "run": run, "checkpoints": checkpoints,
              "progress_sha256": digest(progress_path) if progress else None,
              "training_progress": progress["history"] if progress else [],
              "evaluations": evaluations or {}, "error": error}
    write_json(directory / "registry.json", record)
    return record


def check_run(directory, run, *, resume):
    path = directory / "registry.json"
    if not path.exists():
        if resume:
            raise FileNotFoundError("Resume requires an existing experiment registry")
        return
    existing = read_json(path)
    if existing.get("schema") != 1 or existing.get("run") != run:
        raise ValueError("Registered experiment provenance differs")
    if not resume and existing["status"] != "ready_for_authorized_training":
        raise FileExistsError("Existing attempt requires explicit resume")
    if resume and existing["status"] in {"completed", "experimentally_verified"}:
        raise ValueError("The experiment has already completed")


def verified_progress(directory, run, *, require_complete=False):
    """Check the best checkpoint selection and immutable identities before downstream use."""
    progress_file = directory / "progress.json"
    progress = read_json(progress_file)
    history = progress["history"]
    if (not history or [row["epoch"] for row in history] != list(range(1, progress["epoch"] + 1))
            or progress["best_epoch"] != max(history, key=lambda row: row["known_validation_top1"])["epoch"]
            or require_complete and progress["epoch"] != run["recipe"]["epochs"]
            or any(digest(epoch_path(directory, progress[field])) != progress[f"{kind}_sha256"]
                   for field, kind in (("epoch", "latest"), ("best_epoch", "best")))):
        raise ValueError("Registered checkpoint provenance or progress differs")
    return progress
