"""Reuse canonical data and approval checks at the OSR command boundary."""

from dataclasses import dataclass
from pathlib import Path

from standard_vit.config import read_json
from standard_vit.evidence import git_commit, validate_approval, verify_archives
from standard_vit.repro import digest, json_digest
from standard_vit.study import check_receipt, load_cohort
from .artifacts import Features, is_sha
from .detector import load_detector


@dataclass
class AuthorizedInputs:
    cohort: object
    features: Features
    detector: object | None
    detector_sha256: str | None
    approval_sha256: str
    dataset_sha256: str


def authorize(args, config, partitions):
    if not config["production_enabled"]:
        raise PermissionError("OSR production is disabled. Obtain an approved enabled scoring configuration.")
    if not is_sha(args.approval_sha256) or digest(args.approval) != args.approval_sha256:
        raise PermissionError("Provide the exact OSR approval SHA-256 from the researcher")
    approval = read_json(args.approval)
    if not isinstance(approval, dict) or not isinstance(approval.get("inputs"), dict):
        raise ValueError("Malformed OSR production approval or missing input evidence")
    checkpoint_sha = digest(args.checkpoint)
    spec = read_json(args.data)
    paired = "selection_condition" in spec or "sampling" in spec
    cohort = load_cohort(args.data, paired_options=paired)
    receipt_sha = digest(args.receipt)
    paths = [Path(path).resolve() for path in args.features]
    hashes = approval["inputs"].get("features_sha256", [])
    if not isinstance(hashes, list) or len(paths) != len(hashes) or not all(map(is_sha, hashes)):
        raise ValueError("Approval must list one trusted SHA-256 per feature shard in argument order")
    detector_sha = digest(args.detector) if getattr(args, "detector", None) else None
    calibration_sha = digest(args.calibration) if getattr(args, "calibration", None) else None
    parameters_sha = digest(args.classifier_parameters) if getattr(args, "classifier_parameters", None) else None
    verification_sha = digest(args.verification) if getattr(args, "verification", None) else None
    training_sha = digest(args.recognition_approval) if args.recognition_approval else None
    expected = {
        "schema": 1, "operation": args.command, "method": getattr(args, "method", None),
        "repository_commit": git_commit(require_clean=True), "scoring_config_sha256": json_digest(config),
        "dataset": cohort.identity, "dataset_receipt_sha256": receipt_sha,
        "partitions": sorted(partitions), "view": args.view,
        "refit": getattr(args, "refit", False),
        "inputs": {"checkpoint_sha256": checkpoint_sha, "features_sha256": hashes,
                   "detector_sha256": detector_sha, "calibration_sha256": calibration_sha,
                   "classifier_parameters_sha256": parameters_sha, "verification_sha256": verification_sha,
                   "recognition_approval_sha256": training_sha},
    }
    validate_approval(args.approval, args.approval_sha256, expected)
    check_receipt(cohort, args.receipt)
    verify_archives(cohort.archives, cohort.identity)
    artifact = Features(paths, dict(zip(map(str, paths), hashes, strict=True)), cohort, partitions, args.view,
                        config["resources"]["batch_rows"])
    contract = artifact.identity
    if contract["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError("Feature checkpoint digest disagrees with the approved checkpoint bytes")
    recognition = {
        "model": contract["model_id"], "recipe_sha256": contract["recipe_sha256"],
        "source": "pretrained_reference" if contract["training_condition"] is None else "trained",
        "run": contract["seed_identity"], "profile": contract["experiment"],
        "training_condition": contract["training_condition"],
    }
    validate_approval(args.approval, args.approval_sha256, {"recognition": recognition})
    if recognition["source"] == "pretrained_reference":
        from siglip2.pretrained import WEIGHTS_SHA256

        if recognition["model"] != "siglip2_base_patch16_224" or checkpoint_sha != WEIGHTS_SHA256 or training_sha:
            raise ValueError("The pretrained route requires the exact official SigLIP 2 checkpoint and no training receipt")
    else:
        if not training_sha:
            raise PermissionError("A researcher-approved recognition training or classifier-stage receipt is required")
        evidence = read_json(args.recognition_approval)
        if (not isinstance(evidence, dict) or evidence.get("schema") != 1
                or evidence.get("model") != recognition["model"]
                or evidence.get("recipe_sha256") != recognition["recipe_sha256"]
                or evidence.get("dataset") != cohort.identity
                or evidence.get("dataset_receipt_sha256") != receipt_sha):
            raise ValueError("Recognition approval does not match the approved classifier recipe and canonical dataset")
        stages = {"dinov3_vitb16": contract["stage"], "convnextv2_base": contract["stage"],
                  "resnet50": "train", "siglip2_base_patch16_224": "train"}
        if recognition["model"] == "resnet50" and recognition["training_condition"] not in {"original", "foreground"}:
            stages["resnet50"] = f"train:{recognition['profile']}"
        if recognition["model"] in stages and evidence.get("stage") != stages[recognition["model"]]:
            raise ValueError("Recognition approval does not match the completed classifier stage")
    max_pkg_bytes = max(512 * 1024**2, config["resources"]["memory_mib"] * 1024**2) if getattr(args, "method", None) == "knn" else None
    detector = load_detector(args.detector, max_bytes=max_pkg_bytes) if detector_sha else None
    if detector:
        detector.check_compatibility(artifact)
        if detector.config != config or detector.method != args.method:
            raise ValueError("Approved method or configuration differs from the fitted detector")
    return AuthorizedInputs(cohort, artifact, detector, detector_sha, args.approval_sha256,
                            json_digest(cohort.identity))
