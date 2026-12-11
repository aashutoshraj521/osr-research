"""Common production approval for the architecture-specific paired runners."""

from pathlib import Path

from .config import read_json
from .evidence import git_commit, validate_approval, verify_archives
from .repro import digest, json_digest, write_json
from .study import check_receipt, load_cohort, validate_dataset


def add_training_evidence(parser):
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--approval-sha256", required=True)


def validate_inputs(data, receipt):
    """Emit a canonical data-validation receipt without granting permission to train."""
    return validate_dataset(load_cohort(data, paired_options=True), receipt)


def authorize_training(args, recipe, model, stage, initialization):
    """Verify researcher-supplied evidence before touching a run or initializing a model."""
    if not args.authorize_training:
        raise PermissionError("Production training requires explicit launch authorization")
    revision = git_commit(require_clean=True)
    cohort = load_cohort(args.data, paired_options=True)
    expected = {
        "schema": 1, "model": model, "stage": stage, "initialization": initialization,
        "repository_commit": revision, "recipe_sha256": json_digest(recipe),
        "dataset": cohort.identity, "dataset_receipt_sha256": digest(args.receipt),
        "sampling": cohort.identity["sampling"],
    }
    validate_approval(args.approval, args.approval_sha256, expected)
    report = check_receipt(cohort, args.receipt)
    verify_archives(cohort.archives, cohort.identity)
    return cohort, report, {**expected, "approval_sha256": args.approval_sha256}


def bind_training_approval(directory, approval, *, resume):
    """Pin approval beside the stage checkpoint under the caller's writer lock."""
    path = directory / "training-approval.json"
    if path.exists():
        if read_json(path) != approval:
            raise ValueError("The stage is already bound to different production approval evidence")
    elif resume or any((directory / name).exists() for name in ("latest.json", "latest.pt")):
        raise ValueError("Existing checkpoints require the production approval recorded when the stage started")
    else:
        write_json(path, approval)
