"""Consolidated ResNet-50 training-readiness gate separating software vs production readiness."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) in sys.path:
    sys.path.remove(str(SRC))
sys.path.insert(0, str(SRC))

from experiments.atlas import Atlas
from experiments.noise import load_canonical_wnids
from experiments.partition import validate_partition_manifest
from resnet50.buckets import load_bank, validate_bank_training_budget
from resnet50.config import ADAPTIVE_DEFAULT, DYNAMIC_PROFILES, load_config
from resnet50.trainer import checkpoint_format_for
from standard_vit.config import read_json
from standard_vit.evidence import git_commit, validate_approval
from standard_vit.repro import MASTER_SEED, digest, json_digest, repeat_policy, write_json
from standard_vit.study import check_receipt, load_cohort


def _row(requirement: str, status: str, category: str, detail: str, evidence: Any = None) -> dict[str, Any]:
    return {
        "requirement": requirement,
        "category": category,
        "status": status,  # PASS | BLOCKED | PENDING | WARNING
        "detail": detail,
        "evidence": evidence,
    }


def _check_hardware_budget(path: Path | None, config: dict[str, Any], *, require_adaptive_transitions: bool) -> dict[str, Any]:
    if path is None or not path.is_file():
        return _row(
            "Hardware",
            "BLOCKED",
            "production_data",
            "Missing measured ResNet-50 resource-validation JSON covering GPU/host memory and throughput",
            {"path": str(path) if path else None},
        )
    data = read_json(path)
    if not isinstance(data, dict) or data.get("approved") is not True:
        return _row(
            "Hardware",
            "BLOCKED",
            "production_data",
            "Hardware resource report exists but lacks researcher approval (approved != true)",
            {"path": str(path)},
        )
    if data.get("recipe_sha256") != json_digest(config):
        return _row(
            "Hardware",
            "BLOCKED",
            "production_data",
            "Hardware resource report recipe_sha256 does not match the resolved ResNet-50 config",
            {"expected": json_digest(config), "actual": data.get("recipe_sha256")},
        )
    required_fields = (
        "gpu_peak_allocated_bytes",
        "host_peak_rss_bytes",
        "images_per_second",
        "physical_micro_batch_size",
        "max_effective_batch_size_tested",
    )
    missing = [k for k in required_fields if data.get(k) is None]
    if missing:
        return _row(
            "Hardware",
            "BLOCKED",
            "production_data",
            f"Hardware resource report missing measured fields: {missing}",
            {"path": str(path)},
        )
    if require_adaptive_transitions:
        max_b = config["batch_schedule"]["max_effective_batch_size"]
        if int(data["max_effective_batch_size_tested"]) < int(max_b) or data.get("covers_accumulation_transitions") is not True:
            return _row(
                "Hardware",
                "BLOCKED",
                "production_data",
                f"Adaptive resource validation must cover accumulation transitions and effective batch size {max_b}",
                {"max_effective_batch_size_tested": data.get("max_effective_batch_size_tested"),
                 "covers_accumulation_transitions": data.get("covers_accumulation_transitions")},
            )
    return _row(
        "Hardware",
        "PASS",
        "production_data",
        "Approved measured resource budget matches resolved ResNet-50 recipe",
        {"path": str(path), "sha256": digest(path), "max_effective_batch_size_tested": data["max_effective_batch_size_tested"]},
    )


def _check_approvals(
    approval_map_path: Path | None,
    *,
    config: dict[str, Any],
    commit: str | None,
    cohort_identity: dict[str, Any] | None,
    receipt_path: Path | None,
    profiles: tuple[str, ...],
) -> dict[str, Any]:
    if approval_map_path is None or not approval_map_path.is_file():
        return _row(
            "Training authorization",
            "BLOCKED",
            "launch_authorization",
            "Missing stage-specific approval map for all five RESNET-E1..RESNET-E5 profiles",
            {"required_stages": [f"train:{p}" for p in profiles]},
        )
    if commit is None or cohort_identity is None or receipt_path is None or not receipt_path.is_file():
        return _row(
            "Training authorization",
            "BLOCKED",
            "launch_authorization",
            "Cannot validate stage approvals without a clean repository commit and verified cohort receipt",
            {"approval_map": str(approval_map_path)},
        )
    mapping = read_json(approval_map_path)
    if not isinstance(mapping, dict):
        return _row(
            "Training authorization",
            "BLOCKED",
            "launch_authorization",
            "Approval map must be a JSON object keyed by profile ID",
            {"approval_map": str(approval_map_path)},
        )
    receipt_sha = digest(receipt_path)
    recipe_sha = json_digest(config)
    validated: dict[str, str] = {}
    errors: dict[str, str] = {}
    for profile in profiles:
        entry = mapping.get(profile)
        if not isinstance(entry, dict) or "path" not in entry or "sha256" not in entry:
            errors[profile] = "Missing {path, sha256} entry"
            continue
        appr_path = Path(entry["path"])
        if not appr_path.is_absolute():
            appr_path = (approval_map_path.parent / appr_path).resolve()
        expected = {
            "schema": 1,
            "model": config["model"],
            "stage": f"train:{profile}",
            "initialization": "scratch",
            "repository_commit": commit,
            "recipe_sha256": recipe_sha,
            "dataset": cohort_identity,
            "dataset_receipt_sha256": receipt_sha,
            "sampling": cohort_identity.get("sampling"),
        }
        try:
            validate_approval(appr_path, str(entry["sha256"]), expected)
            validated[profile] = str(entry["sha256"])
        except Exception as exc:
            errors[profile] = str(exc)
    if errors:
        return _row(
            "Training authorization",
            "BLOCKED",
            "launch_authorization",
            f"Stage-specific approvals incomplete or stale for {sorted(errors)}",
            {"errors": errors, "validated": sorted(validated)},
        )
    return _row(
        "Training authorization",
        "PASS",
        "launch_authorization",
        "All five stage-specific researcher approvals validated",
        {"validated_stages": [f"train:{p}" for p in profiles], "sha256_by_profile": validated},
    )


def evaluate_readiness(
    *,
    config_path: Path,
    data_path: Path | None = None,
    receipt_path: Path | None = None,
    bucket_bank_path: Path | None = None,
    noise_atlas_path: Path | None = None,
    resource_report_path: Path | None = None,
    approval_map_path: Path | None = None,
    repeat: int = 1,
    allow_dirty_repo: bool = False,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    profiles = tuple(DYNAMIC_PROFILES.keys())

    # 1. Repository
    clean_commit: str | None = None
    try:
        clean_commit = git_commit(require_clean=True)
        rows.append(_row("Repository", "PASS", "software", "Clean repository checkout", {"commit": clean_commit}))
    except Exception as exc:
        try:
            head_sha = git_commit(require_clean=False)
        except Exception:
            head_sha = None
        rows.append(_row(
            "Repository",
            "WARNING" if allow_dirty_repo else "BLOCKED",
            "software",
            f"Repository is not clean: {exc}",
            {"commit": head_sha},
        ))

    # 2. Architecture + 8. Optimization + 9. Randomness
    config: dict[str, Any] | None = None
    try:
        config = load_config(config_path)
        recipe_sha = json_digest(config)
        ckpt_fmt = checkpoint_format_for(config)
        rows.append(_row(
            "Architecture",
            "PASS",
            "software",
            "Verified ResNet-50 V1.5 scratch implementation loaded",
            {"model": config["model"], "variant": config["variant"], "profiles": list(profiles)},
        ))
        opt_kind = "adaptive" if "batch_schedule" in config else "fixed"
        rows.append(_row(
            "Optimization",
            "PASS",
            "software",
            f"Valid {opt_kind} ResNet-50 recipe ({ckpt_fmt})",
            {
                "recipe_kind": opt_kind,
                "checkpoint_format": ckpt_fmt,
                "config_path": str(config_path),
                "config_sha256": recipe_sha,
                "scale_lr": config["training"]["scale_lr"],
                "epochs": config["training"].get("epochs"),
                "schedule_epochs": config["training"].get("schedule_epochs"),
            },
        ))
        initial_repeats = config["repeats"]
        max_repeats = config.get("max_supported_repeats", initial_repeats)
        if config["seed"] == MASTER_SEED and initial_repeats == 1 and 1 <= repeat <= max_repeats:
            rows.append(_row(
                "Randomness",
                "PASS",
                "software",
                f"Master seed {MASTER_SEED}, initial repeats=1 (requested repeat={repeat})",
                repeat_policy(repeat, run_prefix="resnet50-dynamic-v2"),
            ))
        else:
            rows.append(_row(
                "Randomness",
                "BLOCKED",
                "software",
                f"Expected master seed {MASTER_SEED} and active initial repeats=1 (got seed={config['seed']}, repeats={initial_repeats}, requested={repeat})",
                {"seed": config["seed"], "repeats": initial_repeats, "max_supported_repeats": max_repeats},
            ))
    except Exception as exc:
        rows.append(_row("Architecture", "BLOCKED", "software", f"Failed to load ResNet-50 config: {exc}"))
        rows.append(_row("Optimization", "BLOCKED", "software", f"Invalid optimization config: {exc}"))
        rows.append(_row("Randomness", "BLOCKED", "software", f"Cannot verify seed policy: {exc}"))

    # 3. Dataset, 4. Class split, 5. Cohort
    cohort = None
    if data_path is None or not data_path.is_file():
        rows.append(_row("Dataset", "BLOCKED", "production_data", "Missing study dataset.json pointing to verified production artifacts"))
        rows.append(_row("Class split", "BLOCKED", "production_data", "Missing study dataset.json referencing approved class partition manifest"))
        rows.append(_row("Cohort", "BLOCKED", "production_data", "Missing study dataset.json and matched cohort receipt"))
    else:
        spec = read_json(data_path)
        split_path = (data_path.parent / spec["class_split"]).resolve() if isinstance(spec, dict) and isinstance(spec.get("class_split"), str) else None
        if split_path is not None and split_path.is_file():
            try:
                sv = validate_partition_manifest(split_path, require_approved=True)
                rows.append(_row("Class split", "PASS", "production_data", "Approved class partition manifest verified", sv))
            except Exception as exc:
                rows.append(_row("Class split", "BLOCKED", "production_data", f"Class split not approved or invalid: {exc}", {"path": str(split_path)}))
        else:
            rows.append(_row("Class split", "BLOCKED", "production_data", "Class split manifest file missing"))

        try:
            cohort = load_cohort(data_path, paired_options=True)
            rows.append(_row(
                "Dataset",
                "PASS",
                "production_data",
                "Completed and verified production dataset manifests matched",
                {"foreground_root": str(cohort.foreground_root), "manifest": str(cohort.manifest)},
            ))
        except Exception as exc:
            rows.append(_row("Dataset", "BLOCKED", "production_data", f"Production dataset gate failed: {exc}", {"data": str(data_path)}))

        if cohort is not None and receipt_path is not None and receipt_path.is_file():
            try:
                check_receipt(cohort, receipt_path)
                rows.append(_row("Cohort", "PASS", "production_data", "Matched cohort receipt matches current verified data",
                                 {"receipt": str(receipt_path), "receipt_sha256": digest(receipt_path)}))
            except Exception as exc:
                rows.append(_row("Cohort", "BLOCKED", "production_data", f"Cohort receipt invalid or stale: {exc}", {"receipt": str(receipt_path)}))
        else:
            rows.append(_row("Cohort", "BLOCKED", "production_data", "Missing verified dataset cohort receipt",
                             {"receipt": str(receipt_path) if receipt_path else None}))

    # 6. Bucket geometry
    bank = None
    if config is None or "dynamic" not in config:
        rows.append(_row("Bucket geometry", "BLOCKED", "production_data",
                         "Config lacks dynamic v2 section binding frozen bucket_bank_sha256 and noise_atlas_sha256"))
    elif bucket_bank_path is None or not bucket_bank_path.is_file() or cohort is None:
        rows.append(_row("Bucket geometry", "BLOCKED", "production_data",
                         "Missing frozen bucket bank or verified cohort identity",
                         {"bucket_bank": str(bucket_bank_path) if bucket_bank_path else None}))
    else:
        try:
            bank = load_bank(bucket_bank_path, config["dynamic"]["bucket_bank_sha256"], cohort.identity)
            validate_bank_training_budget(bank, config)
            rows.append(_row("Bucket geometry", "PASS", "production_data",
                             "Frozen approved bucket bank matches recipe digest and training budget",
                             {"bucket_bank": str(bucket_bank_path), "sha256": digest(bucket_bank_path),
                              "num_buckets": len(bank["buckets"]),
                              "batch_schedule_sha256": bank.get("batch_schedule_sha256")}))
        except Exception as exc:
            rows.append(_row("Bucket geometry", "BLOCKED", "production_data", f"Bucket bank validation failed: {exc}"))

    # 7. Noise
    if config is None or "dynamic" not in config or bank is None or cohort is None:
        rows.append(_row("Noise", "BLOCKED", "production_data",
                         "Cannot verify production noise atlas without dynamic v2 config, cohort, and frozen bucket bank"))
    elif noise_atlas_path is None or not noise_atlas_path.is_file():
        rows.append(_row("Noise", "BLOCKED", "production_data",
                         "Missing verified production noise atlas manifest",
                         {"noise_atlas": str(noise_atlas_path) if noise_atlas_path else None}))
    else:
        try:
            if digest(noise_atlas_path) != config["dynamic"]["noise_atlas_sha256"]:
                raise ValueError("Noise atlas manifest SHA-256 differs from recipe dynamic.noise_atlas_sha256")
            wnids = load_canonical_wnids(cohort.foreground_root / "annotations/class_mapping.json")
            atlas = Atlas(noise_atlas_path, bucket_bank_path, bank, cohort.classes.classes, wnids)
            atlas.verify_all()
            rows.append(_row("Noise", "PASS", "production_data",
                             "Production noise atlas verified against frozen bank, master seed 42, and known WNIDs",
                             {"noise_atlas": str(noise_atlas_path), "sha256": digest(noise_atlas_path),
                              "shape": list(atlas.shape)}))
        except Exception as exc:
            rows.append(_row("Noise", "BLOCKED", "production_data", f"Noise atlas verification failed: {exc}"))

    # 10. Hardware
    rows.append(_check_hardware_budget(
        resource_report_path,
        config if config is not None else {"batch_schedule": {"max_effective_batch_size": 1024}},
        require_adaptive_transitions=(config is not None and "batch_schedule" in config),
    ))

    # 11. Training authorization
    rows.append(_check_approvals(
        approval_map_path,
        config=config,
        commit=clean_commit,
        cohort_identity=(cohort.identity if cohort is not None else None),
        receipt_path=receipt_path,
        profiles=profiles,
    ) if config is not None else _row("Training authorization", "BLOCKED", "launch_authorization", "Config unavailable"))

    software_ready = all(r["status"] == "PASS" for r in rows if r["category"] == "software")
    production_data_ready = all(r["status"] == "PASS" for r in rows if r["category"] == "production_data")
    launch_authorized = all(r["status"] == "PASS" for r in rows if r["category"] == "launch_authorization")
    all_ready = software_ready and production_data_ready and launch_authorized
    blockers = [f"{r['requirement']}: {r['detail']}" for r in rows if r["status"] != "PASS"]

    return {
        "schema": 1,
        "model": "resnet50",
        "profiles": list(profiles),
        "repeat": repeat,
        "software_ready": software_ready,
        "production_data_ready": production_data_ready,
        "launch_authorized": launch_authorized,
        "ready_to_train": all_ready,
        "checks": rows,
        "blockers": blockers,
        "deferred_dependencies": [
            {
                "id": "NVME_MIGRATION",
                "bug_id": "BUG-018",
                "status": "deferred_not_performed",
                "note": "Dataset relocation to NVMe SSD (docs/storage/SSD_MIGRATION_AUDIT.md) is a separate post-extraction dependency and was not modified or executed in this revision.",
            }
        ],
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ADAPTIVE_DEFAULT)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--bucket-bank", type=Path)
    parser.add_argument("--noise-atlas", type=Path)
    parser.add_argument("--resource-report", type=Path)
    parser.add_argument("--approval-map", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    result = evaluate_readiness(
        config_path=args.config,
        data_path=args.data,
        receipt_path=args.receipt,
        bucket_bank_path=args.bucket_bank,
        noise_atlas_path=args.noise_atlas,
        resource_report_path=args.resource_report,
        approval_map_path=args.approval_map,
        repeat=args.repeat,
    )
    if args.output is not None:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["ready_to_train"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
