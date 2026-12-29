"""Restartable sequential 30-run single-GPU production training queue (launch-gated).

The Q8 draft orders architecture groups by estimated training time across E1-E5.
Preflight, launch and restart use the recorded order and verify its digest.

Strictly single-GPU, one pipeline at a time, seed 42, initial_repeats=1,
selection_condition='foreground' (Option B). Automatically skips verified completed runs
using durable ``queue_state.json`` + on-disk ``final-model-registry.json`` checks and
resumes interrupted runs cleanly via ``scripts/run_study.py --execute``.

Launch remains strictly BLOCKED until ``--budget-approval`` (``approved: true``,
``q8_production_budget_finalized: true``, ``launch_authorized: true``), ``--approval-map``, and all required dataset
and calibration artifacts are provided and validated.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
ROOT = _SCRIPT_ROOT if (_SCRIPT_ROOT / "configs" / "experiment_registry.json").is_file() else Path.cwd()
SRC = ROOT / "src"
# Always prioritize src/ ahead of scripts/ so scripts/osr.py cannot shadow the osr package.
if str(SRC) in sys.path:
    sys.path.remove(str(SRC))
sys.path.insert(0, str(SRC))

from workspace import live_path
from experiments.study_registry import CONDITIONS, load_registry
from standard_vit.repro import atomic_write, exclusive_writer, json_digest
from experiments.q8 import EARLY_ONLY, STAGES, early_only, stage_options, stage_policy
from experiments.checkpointing import planning_monitor

APPROVED_QUEUE_ORDER: tuple[str, ...] = (
    "siglip2",
    "resnet50",
    "vit",
    "hiera",
    "convnextv2",
    "dinov3",
)

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    text = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(text))


def _write_preflight(path: Path, report: dict[str, Any]) -> None:
    """A diagnostic may replace an earlier diagnostic, never a bound queue or approval."""
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("mode") != "no_training_preflight" or existing.get("schema") != 2:
            raise ValueError(f"Refusing to overwrite a non-preflight artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(path, report)


def order_by_duration(hours):
    if set(hours) != set(APPROVED_QUEUE_ORDER):
        raise ValueError("Expected estimates for six architectures")
    if any(not math.isfinite(value) or value <= 0 for value in hours.values()):
        raise ValueError("Invalid architecture estimate")
    return sorted(hours, key=lambda arch: (hours[arch], arch))


def build_queue(*, repeat: int = 1, budget_finalized: bool = False, launch_authorized: bool = False,
                architecture_order=APPROVED_QUEUE_ORDER) -> dict[str, Any]:
    if repeat != 1 or sorted(architecture_order) != sorted(APPROVED_QUEUE_ORDER):
        raise ValueError("Expected one initial run for all six architectures")
    reg = load_registry()
    exps = reg["experiments"]
    queue: list[dict[str, Any]] = []
    pos = 1
    for arch in architecture_order:
        arch_meta = reg["architectures"][arch]
        for cond in CONDITIONS:
            matches = [e for e in exps.values() if e["architecture"] == arch and e["condition"] == cond]
            if len(matches) != 1:
                raise ValueError(f"Expected 1 experiment for {(arch, cond)}, found {len(matches)}")
            entry = matches[0]
            queue.append({
                "queue_position": pos,
                "experiment_id": entry["experiment_id"],
                "architecture": arch,
                "condition": cond,
                "initialization": arch_meta["initialization"],
                "training_pipeline": arch_meta["training_pipeline"],
                "stages": [s["stage_id"] for s in entry["stages"]],
                "selection_condition": "foreground",
                "master_seed": 42,
                "repeat": repeat,
                "production_budget_status": "APPROVED" if budget_finalized else "PENDING_MEASURED_NVME_PILOT_APPROVAL",
                "run_status": "QUEUED_NOT_STARTED",
                "command_template": (
                    f"scripts/run_study.py --experiment {entry['experiment_id']} --repeat {repeat} "
                    f"--config <RESOLVED_RECIPE_{arch.upper()}_JSON> "
                    "--data C:/OSR-Training/study/dataset.json "
                    "--receipt C:/OSR-Training/v1.3-c0/dataset-receipt.json "
                    "--bucket-bank C:/OSR-Training/study/bucket_bank.json "
                    "--noise-atlas C:/OSR-Training/study/noise_atlas/manifest.json "
                    f"--resource-report <APPROVED_RESOURCE_REPORT_{arch.upper()}_JSON> "
                    "--approval-map <PRODUCTION_APPROVAL_MAP_JSON> "
                    + ("--annotation-policy <ANNOTATION_POLICY_MD> " if arch in {"vit", "hiera"} else "")
                    + ("--cache-dir <SIGLIP2_TEXT_CACHE_DIR> --class-split C:/OSR-Training/study/class_split.json --class-mapping C:/OSR-Training/v1.3-c0/ImageNet-BBox/metadata/class_mapping.json " if arch == "siglip2" else "")
                    + "--run-dir C:/OSR-Training/runs --device cuda:0 --execute"
                ),
            })
            pos += 1
    if len(queue) != 30:
        raise ValueError(f"Expected 30 primary runs, got {len(queue)}")
    return {
        "schema": 3,
        "approved": bool(budget_finalized),
        "pilot_authorized": False,
        "ordered_experiment_ids": [row["experiment_id"] for row in queue],
        "order_sha256": json_digest([row["experiment_id"] for row in queue]),
        "queue_policy": "sequential_single_gpu_one_pipeline_at_a_time_restartable",
        "approved_architecture_order": list(architecture_order),
        "total_primary_runs": len(queue),
        "master_seed": 42,
        "initial_repeats": 1,
        "selection_condition": "foreground",
        "osr_evaluation_detectors": reg["osr_methods"],
        "q8_production_budget_finalized": bool(budget_finalized),
        "launch_authorized": bool(launch_authorized),
        "runs": queue,
    }


def _check_order(spec):
    order = spec["approved_architecture_order"]
    expected = build_queue(architecture_order=order)
    ids = [row["experiment_id"] for row in spec["runs"]]
    if (ids != expected["ordered_experiment_ids"] or spec["ordered_experiment_ids"] != ids
            or spec["order_sha256"] != json_digest(ids)
            or spec["osr_evaluation_detectors"] != expected["osr_evaluation_detectors"]):
        raise ValueError("Queue order or digest mismatch")
    for actual, canonical in zip(spec["runs"], expected["runs"], strict=True):
        for k in ("queue_position", "architecture", "condition", "repeat", "master_seed", "stages"):
            if actual[k] != canonical[k]:
                raise ValueError(f"Queue {k} mismatch")
    return ids


def _verify_stage_bindings(budget, approvals):
    from run_study import _approval_lookup_keys

    binding = budget["bindings"]
    seen = set()
    for entry in load_registry()["experiments"].values():
        arch = entry["architecture"]
        for stage in entry["stages"]:
            sid = stage["stage_id"]
            if sid == "cache_text":
                continue
            key = _approval_lookup_keys(entry, sid)[0]
            row = budget["stages"][f"{arch}:{sid}"]
            expected = {
                "configuration_status": row["configuration_status"],
                "recipe_sha256": binding["resolved_recipes"][arch],
                "recipe_file_sha256": binding["recipe_files"][arch],
                "resource_report_sha256": binding["resource_reports"][arch],
                "stage_options_sha256": row["stage_options_sha256"],
                "runtime_selection_sha256": json_digest(row["runtime_selection"]),
                "checkpoint_policy_sha256": binding["checkpoint_policy_sha256"],
            }
            if key not in approvals or any(approvals[key].get(k) != v for k, v in expected.items()):
                raise ValueError(f"Q8 stage binding mismatch for {key}")
            seen.add(key)
    if len(seen) != 55 or seen != approvals.keys():
        raise ValueError("Expected exactly 55 stage bindings")
    return len(seen)


def _stage_settings(key, recipe):
    options = stage_options(recipe, key)
    if key == "vit:supcon_stage1":
        sampler = recipe["sampler"]
        batch = sampler["classes_per_batch"] * sampler["samples_per_class"]
        return batch, options["accumulation"], options["lr"]
    if key == "dinov3:linear_probe":
        return options["batch_size"], 1, options["lr"]
    runtime = recipe.get("runtime", options)
    if key.startswith("dinov3:"):
        rate = recipe["optimizer"]["lr"] * math.sqrt(32 / 1024)
    elif key == "resnet50:train":
        rate = options["reference_lr"]
    else:
        rate = options["lr"]
    return runtime["micro_batch_size"], runtime["accumulation"], rate


def _verify_q8(budget, verified, data_path, recipes_map_path, approval_map_path):
    """Bind the approved queue and all eleven effective policies to live recipe content."""
    bindings = budget["bindings"]
    if budget.get("stopping_mode") != EARLY_ONLY or budget.get("selection_condition") != "foreground":
        raise ValueError("Q8 requires foreground early stopping only")
    if set(budget["stages"]) != set(STAGES):
        raise ValueError("Incomplete Q8 stage table")
    if bindings["checkpoint_policy_sha256"] != _sha256(ROOT / "configs/checkpoint_policy.json"):
        raise ValueError("Checkpoint policy file changed")
    package = recipes_map_path.parent
    for field, file in (("queue_sha256", "sequential_30run_queue.json"),
                        ("comparison_report_sha256", "dinov3_comparison_report.json"),
                        ("comparison_plan_sha256", "dinov3_comparison_plan.json")):
        if bindings[field] != _sha256(package / file):
            raise ValueError(f"Q8 {field} changed")
    if bindings["calibration_report_sha256"] != _sha256(data_path.parent / "final_nvme_batch_calibration_report.json"):
        raise ValueError("Calibration report changed")
    if bindings["class_split_sha256"] != verified.get("class_split_sha256"):
        raise ValueError("Class split changed")
    comparison = json.loads((package / "dinov3_comparison_report.json").read_text(encoding="utf-8"))
    if (comparison.get("kind") != "osr_corrected_dinov3_comparison_report" or comparison.get("dry_run") is not False
            or comparison["dataset_identity_sha256"] != verified.get("dataset_identity_sha256")
            or comparison["receipt_sha256"] != bindings["dataset_receipt_sha256"]
            or comparison["shared_recommendation"] != budget["dinov3_recommendation"]
            or comparison["plan"] != json.loads((package / "dinov3_comparison_plan.json").read_text(encoding="utf-8"))
            or comparison["cumulative_gpu_seconds"] > 86400
            or round(comparison["cumulative_gpu_seconds"] / 3600, 4) != budget["pilot_compute_consumed_gpu_hours"]):
        raise ValueError("Corrected comparison differs from the Q8 evidence")
    mapping = json.loads(recipes_map_path.read_text(encoding="utf-8"))
    recipes = {arch: json.loads(live_path(recipes_map_path.parent / path).read_text(encoding="utf-8"))
               for arch, path in mapping.items()}
    if set(recipes) != set(APPROVED_QUEUE_ORDER):
        raise ValueError("Q8 needs six production recipes")
    for arch, recipe in recipes.items():
        if (json_digest(recipe) != bindings["resolved_recipes"][arch]
                or bindings["recipe_files"][arch] != verified["resolved_recipes"][arch]["file_sha256"]):
            raise ValueError(f"Recipe hash changed for {arch}")
        report = json.loads(live_path(verified["resource_reports"][arch]["path"]).read_text(encoding="utf-8"))
        stage_keys = {k for k in STAGES if k.startswith(arch + ":")}
        if (report["architecture"] != arch or report["recipe_sha256"] != bindings["resolved_recipes"][arch]
                or report["recipe_file_sha256"] != bindings["recipe_files"][arch]
                or report["checkpoint_policy_sha256"] != bindings["checkpoint_policy_sha256"]
                or report["calibration_report_sha256"] != bindings["calibration_report_sha256"]
                or report["stopping_mode"] != EARLY_ONLY or set(report["verified_measurements"]) != stage_keys
                or set(report["pilot_evidence"]) != stage_keys
                or not all(math.isfinite(report[k]) and report[k] > 0 for k in
                           ("gpu_peak_allocated_bytes", "host_peak_rss_bytes", "images_per_second", "peak_reserved_bytes_nvme"))
                or (arch == "resnet50" and (report["max_effective_batch_size_tested"] < 1024
                                            or report["covers_accumulation_transitions"] is not True))):
            raise ValueError(f"Resource report binding mismatch for {arch}")
        for k in stage_keys:
            row = budget["stages"][k]
            if (report["verified_measurements"][k]["avg5c_ips"] != row["bucket_weighted_5c_ips"]
                    or report["pilot_evidence"][k] != row["pilot_evidence"]):
                raise ValueError(f"Resource evidence differs for {k}")
    accepted = budget["researcher_accepted_configurations"]
    if set(accepted) != set(STAGES):
        raise ValueError("Incorrect researcher configuration approvals")
    for key in STAGES:
        arch = key.split(":")[0]
        options = stage_options(recipes[arch], key)
        row = budget["stages"][key]
        batch, accum, rate = _stage_settings(key, recipes[arch])
        if (row["physical_batch_size"] != batch or row["accumulation"] != accum
                or row["effective_batch_size"] != batch * accum or rate != row["proposed_lr"]):
            raise ValueError(f"Resolved batch or LR mismatch for {key}")
        if (row["configuration_status"] != "researcher_accepted" or accepted[key] != {
                "physical_batch_size": batch, "accumulation_schedule": row["accumulation_schedule"], "lr": rate}):
            raise ValueError(f"Configuration approval mismatch for {key}")
        if key in {"dinov3:ssl", "dinov3:gram"}:
            if (row["pilot_evidence"]["stage_report_json_sha256"] != json_digest(comparison["stages"][key])
                    or row["pilot_evidence"]["findings"] != comparison["findings"][key]):
                raise ValueError(f"Corrected evidence mismatch for {key}")
            if budget["dinov3_draft_settings"] != {
                    "physical_batch_size": batch, "accumulation": accum, "effective_peak_lr": rate,
                    "base_lr": recipes[arch]["optimizer"]["lr"], "status": row["configuration_status"]}:
                raise ValueError(f"DINOv3 recipe differs from the recorded settings for {key}")
        policy = stage_policy(key)
        updates = budget["known_train_count"] // row["effective_batch_size"]
        runtime = planning_monitor(key, recipes[arch], updates)
        if (row["assumed_updates_per_epoch"] != updates or row["runtime_selection"] != runtime.state["policy"]
                or row["stopping_mode"] != EARLY_ONLY or not early_only(options) or options["checkpoint_policy"] != policy
                or row["policy"] != policy or row["stage_options_sha256"] != json_digest(options)
                or any(row[field] != policy[field] for field in ("min_delta", "patience", "primary_metric"))):
            raise ValueError(f"Resolved stage policy mismatch for {key}")
    if budget["ordering_scenario"] != "horizon_plus_patience":
        raise ValueError("Unexpected Q8 ordering scenario")
    saved = json.loads((package / "sequential_30run_queue.json").read_text(encoding="utf-8"))
    _check_order(saved)
    order = order_by_duration(budget["architecture_hours"]["horizon_plus_patience"])
    queue = build_queue(architecture_order=order)
    if (saved["approved_architecture_order"] != order or saved["architecture_hours"] != budget["architecture_hours"]
            or budget["approved_architecture_order"] != order
            or budget["ordered_experiment_ids"] != queue["ordered_experiment_ids"]
            or bindings["queue_order_sha256"] != queue["order_sha256"]):
        raise ValueError("Q8 order does not match the recorded estimates")
    verified["stage_bindings_checked"] = _verify_stage_bindings(
        budget, json.loads(approval_map_path.read_text(encoding="utf-8")))
    verified["resource_reports_checked"] = len(recipes)
    verified["comparison_report_sha256"] = bindings["comparison_report_sha256"]


def _verify_budget_bindings(
    budget: dict[str, Any],
    *,
    data_path: Path,
    receipt_path: Path,
    bucket_bank_path: Path,
    noise_atlas_path: Path,
    approval_map_path: Path,
    annotation_policy_path: Path,
    recipes_map_path: Path,
    resource_reports_map_path: Path,
    verified_preflight: dict[str, Any],
) -> list[str]:
    """Verify Q8 budget approval binds every immutable artifact, recipe, and resource report digest."""
    errors: list[str] = []
    if budget.get("approved") is not True:
        errors.append("budget_approval.approved != true")
    if budget.get("q8_production_budget_finalized") is not True:
        errors.append("budget_approval.q8_production_budget_finalized != true")
    if budget.get("launch_authorized") is not True:
        errors.append("budget_approval.launch_authorized != true")
    bindings = budget.get("bindings") or {}
    if not isinstance(bindings, dict):
        return [*errors, "budget_approval.bindings must be a JSON object"]

    data_spec = json.loads(data_path.read_text(encoding="utf-8"))
    cohort_path = live_path(data_path.parent / data_spec["cohort"])
    checks = {
        "dataset_sha256": _sha256(data_path),
        "dataset_receipt_sha256": _sha256(receipt_path),
        "cohort_sha256": _sha256(cohort_path) if cohort_path.is_file() else None,
        "bucket_bank_sha256": _sha256(bucket_bank_path),
        "noise_atlas_sha256": _sha256(noise_atlas_path),
        "approval_map_sha256": _sha256(approval_map_path),
        "annotation_policy_sha256": _sha256(annotation_policy_path),
    }
    for key, actual in checks.items():
        expected = bindings.get(key)
        if not expected or expected != actual:
            errors.append(f"budget_approval.bindings.{key} mismatch (expected={expected!r}, actual={actual!r})")

    pf_recipes = verified_preflight.get("resolved_recipes") or {}
    pf_reports = verified_preflight.get("resource_reports") or {}
    b_recipes = bindings.get("resolved_recipes") or {}
    b_reports = bindings.get("resource_reports") or {}
    for arch in APPROVED_QUEUE_ORDER:
        rec_sha = (pf_recipes.get(arch) or {}).get("recipe_sha256")
        rep_sha = (pf_reports.get(arch) or {}).get("sha256")
        if not rec_sha or b_recipes.get(arch) != rec_sha:
            errors.append(f"budget_approval.bindings.resolved_recipes.{arch} mismatch (expected={b_recipes.get(arch)!r}, actual={rec_sha!r})")
        if not rep_sha or b_reports.get(arch) != rep_sha:
            errors.append(f"budget_approval.bindings.resource_reports.{arch} mismatch (expected={b_reports.get(arch)!r}, actual={rep_sha!r})")
    if budget.get("schema") == 3:
        metadata = budget.get("approval_metadata")
        if metadata and metadata.get("repository_commit") != verified_preflight.get("repository_commit"):
            errors.append("Q8 approval commit differs from the verified checkout")
        try:
            proof = json.loads(receipt_path.read_text(encoding="utf-8"))
            if budget["known_train_count"] != proof["exposures"]["samples"]["known_train"]:
                raise ValueError("Q8 training count differs from receipt")
            _verify_q8(budget, verified_preflight, data_path, recipes_map_path, approval_map_path)
            calibration = json.loads((data_path.parent / "final_nvme_batch_calibration_report.json").read_text(encoding="utf-8"))
            if calibration.get("approved") is not True:
                errors.append("NVMe calibration report lacks researcher approved=true")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors.append(f"Q8 binding error: {exc}")
        if (budget.get("koleo_batch_choice") in (None, "pending_researcher_review")
                or budget.get("dinov3_lr_choice") in (None, "pending_researcher_review")):
            errors.append("DINOv3 LR and KoLeo batch review pending")
    sig_assets = verified_preflight.get("siglip2_assets") or {}
    if "text_cache_fingerprint" in sig_assets:
        if bindings.get("siglip2_text_cache_fingerprint") != sig_assets["text_cache_fingerprint"]:
            errors.append("budget_approval.bindings.siglip2_text_cache_fingerprint mismatch")
        if bindings.get("siglip2_weights_sha256") != sig_assets["weights_sha256"]:
            errors.append("budget_approval.bindings.siglip2_weights_sha256 mismatch")
    return errors


def run_preflight(args, *, allow_dirty_repo: bool = False, reuse_verified_receipt: bool = False) -> dict[str, Any]:
    """Execute a genuine no-training preflight across ALL 30 runs (never prints fake pass)."""
    import argparse as _ap

    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_study as _rs

    reg = load_registry()
    entries = []
    order = list(APPROVED_QUEUE_ORDER)
    if args.budget_approval and Path(args.budget_approval).is_file():
        budget = json.loads(Path(args.budget_approval).read_text(encoding="utf-8"))
        order = budget.get("approved_architecture_order", order)
    for arch in order:
        for cond in CONDITIONS:
            matches = [e for e in reg["experiments"].values() if e["architecture"] == arch and e["condition"] == cond]
            entries.extend(matches)
    if len(entries) != 30:
        raise ValueError(f"Expected 30 canonical experiments, found {len(entries)}")

    ns = _ap.Namespace(
        run_dir=Path(args.run_dir) if args.run_dir else None,
        data=Path(args.data) if args.data else None,
        receipt=Path(args.receipt) if args.receipt else None,
        bucket_bank=Path(args.bucket_bank) if args.bucket_bank else None,
        noise_atlas=Path(args.noise_atlas) if args.noise_atlas else None,
        resource_report=Path(args.resource_report) if args.resource_report else None,
        resource_reports_map=Path(args.resource_reports_map) if args.resource_reports_map else None,
        recipes_map=Path(args.recipes_map) if args.recipes_map else None,
        annotation_policy=Path(args.annotation_policy) if args.annotation_policy else None,
        approval_map=Path(args.approval_map) if args.approval_map else None,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        class_split=Path(args.class_split) if args.class_split else None,
        class_mapping=Path(args.class_mapping) if args.class_mapping else None,
        config=None,
    )
    pf = _rs.preflight_selection(ns, entries, allow_dirty_repo=allow_dirty_repo,
                                 reuse_verified_receipt=reuse_verified_receipt)
    blockers = list(pf["blockers"])

    budget_errors: list[str] = []
    if args.budget_approval is None or not Path(args.budget_approval).is_file():
        budget_errors.append("Missing --budget-approval JSON")
    elif all(
        getattr(args, k) is not None and Path(getattr(args, k)).exists()
        for k in (
            "data", "receipt", "bucket_bank", "noise_atlas", "approval_map",
            "annotation_policy", "recipes_map", "resource_reports_map",
        )
    ):
        budget = json.loads(Path(args.budget_approval).read_text(encoding="utf-8"))
        budget_errors.extend(
            _verify_budget_bindings(
                budget,
                data_path=Path(args.data),
                receipt_path=Path(args.receipt),
                bucket_bank_path=Path(args.bucket_bank),
                noise_atlas_path=Path(args.noise_atlas),
                approval_map_path=Path(args.approval_map),
                annotation_policy_path=Path(args.annotation_policy),
                recipes_map_path=Path(args.recipes_map),
                resource_reports_map_path=Path(args.resource_reports_map),
                verified_preflight=pf["verified"],
            )
        )
    blockers.extend(budget_errors)
    return {
        "schema": 2,
        "mode": "no_training_preflight",
        "receipt_reused": reuse_verified_receipt,
        "approved_architecture_order": list(order),
        "checked_run_count": len(entries),
        "checked_experiments": [e["experiment_id"] for e in entries],
        "passed": not blockers,
        "blocker_count": len(blockers),
        "blockers": blockers,
        "budget_binding_errors": budget_errors,
        "verified": pf["verified"],
    }


def validate_launch_gate(args) -> dict[str, Any]:
    """Fail-closed validation requiring explicit researcher budget, recipes, reports & stage approvals."""
    if not args.budget_approval or not Path(args.budget_approval).is_file():
        raise PermissionError(
            "Production queue launch is BLOCKED: missing --budget-approval JSON proving measured NVMe pilot budgets are approved."
        )
    budget = json.loads(Path(args.budget_approval).read_text(encoding="utf-8"))
    if (budget.get("approved") is not True or budget.get("q8_production_budget_finalized") is not True
            or budget.get("launch_authorized") is not True):
        raise PermissionError(
            "Production queue launch is BLOCKED: budget approval lacks approved=true, q8_production_budget_finalized=true or launch_authorized=true."
        )
    required_files = (
        "data", "receipt", "bucket_bank", "noise_atlas", "approval_map",
        "recipes_map", "resource_reports_map", "annotation_policy",
        "class_split", "class_mapping",
    )
    missing = [
        name for name in required_files
        if getattr(args, name, None) is None or not Path(getattr(args, name)).is_file()
    ]
    if getattr(args, "cache_dir", None) is None or not Path(args.cache_dir).is_dir():
        missing.append("cache_dir")
    if getattr(args, "run_dir", None) is None:
        missing.append("run_dir")
    if missing:
        raise PermissionError(f"Production queue launch is BLOCKED: missing required artifact(s): {missing}")
    if budget.get("schema") != 3 or budget.get("stopping_mode") != EARLY_ONLY:
        raise PermissionError("Production queue launch is BLOCKED: revised Q8 approval required")
    from experiments.calibration import validate_for_production_approval

    calibration = Path(args.data).parent / "final_nvme_batch_calibration_report.json"
    validate_for_production_approval(json.loads(calibration.read_text(encoding="utf-8")))
    pf = run_preflight(args, allow_dirty_repo=False)
    if not pf["passed"]:
        raise PermissionError(
            f"Production queue launch is BLOCKED by 30-run preflight ({pf['blocker_count']} blocker(s)): "
            + "; ".join(pf["blockers"][:8])
        )
    return {"budget_approval_sha256": _sha256(Path(args.budget_approval)), "preflight": pf}


def _verify_registry_completed(state_entry: dict[str, Any]) -> bool:
    reg_path_str = state_entry.get("final_model_registry")
    if not reg_path_str:
        return False
    reg_path = Path(reg_path_str)
    if not reg_path.is_file():
        return False
    try:
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        if reg.get("completed_verified") is not True:
            return False
        if reg.get("experiment_id", state_entry["experiment_id"]) != state_entry["experiment_id"]:
            return False
        exp_sha = state_entry.get("final_checkpoint_sha256")
        if reg.get("final_checkpoint") and _sha256(Path(reg["final_checkpoint"])) != exp_sha:
            return False
        if exp_sha and reg.get("final_checkpoint_sha256") != exp_sha:
            return False
        return True
    except Exception:
        return False


def execute_queue(
    queue_spec: dict[str, Any],
    *,
    state_path: Path,
    run_dir: Path,
    command_builder,
    runner=None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run all 30 experiments sequentially with durable restartable state.

    Skips verified completed runs without re-executing them and stops cleanly on the
    first failure so operators can inspect and re-invoke with the same ``--state``.
    """
    ids = _check_order(queue_spec)
    runner = runner or (lambda cmd: subprocess.run(cmd, check=False).returncode)
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_writer(state_path.with_suffix(".lock")):
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if (state.get("approved_architecture_order") != queue_spec["approved_architecture_order"]
                    or state.get("ordered_experiment_ids") != ids
                    or state.get("order_sha256") != queue_spec["order_sha256"]
                    or state.get("budget_approval_sha256") != queue_spec.get("budget_approval_sha256")
                    or set(state["runs"]) != set(ids)
                    or any(state["runs"][eid]["queue_position"] != i for i, eid in enumerate(ids, 1))):
                raise ValueError("Existing queue_state.json order disagrees with approved queue order")
        else:
            state = {
                "schema": 3,
                "ordered_experiment_ids": ids,
                "order_sha256": queue_spec["order_sha256"],
                "budget_approval_sha256": queue_spec.get("budget_approval_sha256"),
                "approved_architecture_order": list(queue_spec["approved_architecture_order"]),
                "selection_condition": "foreground",
                "created_at": _now_iso(),
                "updated_at": _now_iso(),
                "runs": {
                    r["experiment_id"]: {
                        "queue_position": r["queue_position"],
                        "experiment_id": r["experiment_id"],
                        "status": "QUEUED",
                        "attempts": 0,
                        "final_model_registry": None,
                        "final_checkpoint_sha256": None,
                        "started_at": None,
                        "finished_at": None,
                        "last_error": None,
                    }
                    for r in queue_spec["runs"]
                },
            }
            if not dry_run:
                _write_json_atomic(state_path, state)

        executed: list[str] = []
        skipped: list[str] = []
        for item in queue_spec["runs"]:
            eid = item["experiment_id"]
            rec = state["runs"][eid]
            if rec["status"] == "COMPLETED_VERIFIED":
                if _verify_registry_completed(rec):
                    skipped.append(eid)
                    continue
                raise RuntimeError(f"Queue state marks {eid} COMPLETED_VERIFIED but registry verification failed: {rec}")
            cmd = command_builder(item)
            if dry_run:
                executed.append(eid)
                continue
            rec["status"] = "RUNNING"
            rec["attempts"] = int(rec["attempts"]) + 1
            rec["started_at"] = _now_iso()
            rec["last_error"] = None
            state["updated_at"] = _now_iso()
            _write_json_atomic(state_path, state)
            try:
                rc = int(runner(cmd))
            except (Exception, KeyboardInterrupt) as exc:
                rec.update(status="PAUSED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                           finished_at=_now_iso(), last_error=str(exc) or type(exc).__name__)
                state["updated_at"] = _now_iso()
                _write_json_atomic(state_path, state)
                raise
            if rc != 0:
                rec["status"] = "FAILED"
                rec["finished_at"] = _now_iso()
                rec["last_error"] = f"exit_code={rc}"
                state["updated_at"] = _now_iso()
                _write_json_atomic(state_path, state)
                return {"status": "failed", "failed_experiment": eid, "executed": executed, "skipped": skipped, "state": state}
            # Locate and bind verified final-model-registry.json if present.
            reg_candidates = list(run_dir.rglob(f"{eid}*/final-model-registry.json")) + [
                run_dir / item["architecture"] / eid / "final-model-registry.json",
                run_dir / eid / "final-model-registry.json",
            ]
            reg_path = next((p for p in reg_candidates if p.is_file()), None)
            if reg_path is None:
                rec["status"] = "FAILED"
                rec["finished_at"] = _now_iso()
                rec["last_error"] = "missing final-model-registry.json after zero exit"
                state["updated_at"] = _now_iso()
                _write_json_atomic(state_path, state)
                return {"status": "failed", "failed_experiment": eid, "executed": executed, "skipped": skipped, "state": state}
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            if reg.get("completed_verified") is not True:
                rec["status"] = "FAILED"
                rec["finished_at"] = _now_iso()
                rec["last_error"] = "final-model-registry.json lacks completed_verified=true"
                state["updated_at"] = _now_iso()
                _write_json_atomic(state_path, state)
                return {"status": "failed", "failed_experiment": eid, "executed": executed, "skipped": skipped, "state": state}
            rec["status"] = "COMPLETED_VERIFIED"
            rec["final_model_registry"] = str(reg_path)
            rec["final_checkpoint_sha256"] = reg.get("final_checkpoint_sha256")
            rec["finished_at"] = _now_iso()
            state["updated_at"] = _now_iso()
            _write_json_atomic(state_path, state)
            executed.append(eid)
        return {"status": "complete" if not dry_run else "dry_run", "executed": executed, "skipped": skipped, "state": state}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--state", type=Path, default=Path("C:/OSR-Training/runs/queue_state.json"))
    parser.add_argument("--launch", action="store_true", help="Execute sequentially (strictly gated on approvals).")
    parser.add_argument("--preflight", action="store_true", help="Run genuine no-training preflight across all 30 runs.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty-repo", action="store_true", help="Diagnostic preflight only (never allowed with --launch).")
    parser.add_argument("--reuse-verified-receipt", action="store_true",
                        help="Draft preflight only. Verify live metadata against the receipt without re-decoding images.")
    parser.add_argument("--budget-approval", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--bucket-bank", type=Path, default=None)
    parser.add_argument("--noise-atlas", type=Path, default=None)
    parser.add_argument("--resource-report", type=Path, default=None, help="Deprecated single-arch report; prefer --resource-reports-map.")
    parser.add_argument("--resource-reports-map", type=Path, default=None, help="JSON mapping {architecture: approved_resource_report_path}.")
    parser.add_argument("--recipes-map", type=Path, default=None, help="JSON mapping {architecture: resolved_production_recipe_path}.")
    parser.add_argument("--annotation-policy", type=Path, default=None, help="Approved annotation policy required for ViT and Hiera.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Verified SigLIP 2 text-cache directory.")
    parser.add_argument("--class-split", type=Path, default=None, help="Verified class_split.json required for SigLIP 2 text cache.")
    parser.add_argument("--class-mapping", type=Path, default=None, help="Verified class_mapping.json required for SigLIP 2 text cache.")
    parser.add_argument("--approval-map", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=Path("C:/OSR-Training/runs"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    for value in vars(args).values():
        if isinstance(value, Path):
            live_path(value)
    if args.reuse_verified_receipt and (not args.preflight or args.launch):
        parser.error("--reuse-verified-receipt requires --preflight without --launch")
    if args.preflight:
        res = run_preflight(args, allow_dirty_repo=bool(args.allow_dirty_repo),
                            reuse_verified_receipt=args.reuse_verified_receipt)
        text = json.dumps(res, indent=2) + "\n"
        if args.output is not None:
            _write_preflight(args.output, res)
        else:
            print(text, end="")
        return 0 if res["passed"] else 1

    if args.launch:
        gate = validate_launch_gate(args)
        queue_spec = build_queue(repeat=1, budget_finalized=True, launch_authorized=True,
                                 architecture_order=gate["preflight"]["approved_architecture_order"])
        queue_spec["budget_approval_sha256"] = gate["budget_approval_sha256"]
        recipes_map = json.loads(Path(args.recipes_map).read_text(encoding="utf-8"))
        res_map = json.loads(Path(args.resource_reports_map).read_text(encoding="utf-8"))

        def _resolve_from_map(mapping: dict[str, Any], map_path: Path, arch: str) -> str:
            p = Path(mapping[arch])
            if not p.is_absolute():
                p = map_path.parent / p
            return str(live_path(p))

        def _build_cmd(item: dict[str, Any]) -> list[str]:
            arch = item["architecture"]
            cmd = [
                sys.executable, "-B", str(ROOT / "scripts" / "run_study.py"),
                "--experiment", item["experiment_id"],
                "--repeat", str(item["repeat"]),
                "--config", _resolve_from_map(recipes_map, Path(args.recipes_map), arch),
                "--data", str(args.data),
                "--receipt", str(args.receipt),
                "--bucket-bank", str(args.bucket_bank),
                "--noise-atlas", str(args.noise_atlas),
                "--resource-report", _resolve_from_map(res_map, Path(args.resource_reports_map), arch),
                "--approval-map", str(args.approval_map),
                "--run-dir", str(args.run_dir),
                "--device", str(args.device),
                "--execute",
            ]
            if arch in {"vit", "hiera"} and args.annotation_policy is not None:
                cmd.extend(["--annotation-policy", str(args.annotation_policy)])
            if arch == "siglip2":
                cmd.extend([
                    "--cache-dir", str(args.cache_dir),
                    "--class-split", str(args.class_split),
                    "--class-mapping", str(args.class_mapping),
                ])
            return cmd

        result = execute_queue(queue_spec, state_path=args.state, run_dir=args.run_dir, command_builder=_build_cmd, dry_run=args.dry_run)
        print(json.dumps({"status": result["status"], "executed": len(result["executed"]), "skipped": len(result["skipped"])}, indent=2))
        return 0 if result["status"] in {"complete", "dry_run"} else 1

    order = APPROVED_QUEUE_ORDER
    if args.budget_approval:
        order = json.loads(args.budget_approval.read_text(encoding="utf-8"))["approved_architecture_order"]
    data = build_queue(repeat=1, architecture_order=order)
    text = json.dumps(data, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
