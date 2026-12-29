"""Build the compact Q8 production approval package (all researcher approvals remain false).

Reads:
- Verified C:/OSR-Training/v1.3-c0/dataset-receipt.json
- C:/OSR-Training/study/{dataset.json,cohort.csv,bucket_bank.json,noise_atlas/manifest.json,
  final_nvme_batch_calibration_report.json,class_split.json}
- Historical bounded pilots and the separate q8-dinov3-corrected-v1 comparison

Writes under C:/OSR-Training/study/approval_package/ (never sets approved=true):
- recipes/{resnet50,vit,hiera,convnextv2,siglip2,dinov3}.resolved.json
- recipes_map.json
- resource_reports/{resnet50,vit,hiera,convnextv2,siglip2,dinov3}.resource_report.json
- resource_reports_map.json
- annotation_policy.md (copied reference to docs/IMPLEMENTATION_RECORD.md)
- stage_approval_map_template.json (all approved=false / awaiting researcher sign-off)
- q8_production_budget_approval.json (approved=false, q8_production_budget_finalized=false)
- APPROVAL_PACKAGE.json (single compact index)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
ROOT = _SCRIPT_ROOT if (_SCRIPT_ROOT / "configs" / "experiment_registry.json").is_file() else Path.cwd()
SRC = ROOT / "src"
if str(SRC) in sys.path:
    sys.path.remove(str(SRC))
sys.path.insert(0, str(SRC))

from experiments.budgets import STAGE_PILOT_SPECS, calibrate_loss_min_delta
from experiments.q8 import EARLY_ONLY, STAGES, revised_recipe, stage_options, stage_policy
from experiments.checkpointing import planning_monitor
from train_queue import build_queue, order_by_duration
from experiments.study_registry import CONDITIONS, load_registry
from standard_vit.repro import digest, json_digest, write_json
from run_bounded_pilots import (
    CORRECTED_PILOTS, DEFAULT_PILOT_SPECS, DINO_STAGES, DINO_VIEWS, dino_comparison_plan,
    dino_pilot_config, dinov3_schedules, historical_usage, load_dinov3_config, reconcile_ledger,
)
from run_study import _approval_lookup_keys, _load_architecture_config, _verify_siglip2_assets

KNOWN_TRAIN_COUNT = 412_580
ARCHITECTURES = ("resnet50", "vit", "hiera", "convnextv2", "siglip2", "dinov3")
ACCEPTED_DINOV3_BASE_LR = 0.002
ACCEPTED_DINOV3_PHYSICAL_BATCH = 16
ACCEPTED_DINOV3_ACCUMULATION = 2
ACCEPTED_DINOV3_EFFECTIVE_BATCH = ACCEPTED_DINOV3_PHYSICAL_BATCH * ACCEPTED_DINOV3_ACCUMULATION
ACCEPTED_DINOV3_EFFECTIVE_PEAK_LR = ACCEPTED_DINOV3_BASE_LR * math.sqrt(ACCEPTED_DINOV3_EFFECTIVE_BATCH / 1024)
ACCEPTED_HISTORICAL_RATES = {
    "resnet50:train": 0.1,
    "vit:supcon_stage1": 0.000125, "vit:linear_probe": 0.002,
    "hiera:mae_pretrain": 0.00015, "hiera:finetune": 0.000125,
    "convnextv2:fcmae_pretrain": 0.00015, "convnextv2:finetune": 0.000125,
    "siglip2:finetune": 0.000005, "dinov3:linear_probe": 0.001,
}
ACCEPTED_RATES = {
    **ACCEPTED_HISTORICAL_RATES,
    "dinov3:ssl": ACCEPTED_DINOV3_EFFECTIVE_PEAK_LR,
    "dinov3:gram": ACCEPTED_DINOV3_EFFECTIVE_PEAK_LR,
}

# Recommended NVMe physical batch / accumulation pairs (Section 4).
RECOMMENDED_BATCH: dict[str, tuple[int, int]] = {
    "resnet50:train": (32, 8),            # progressive 8/16/32 -> B=256/512/1024
    "vit:supcon_stage1": (32, 4),         # B=128 (8x4 balanced sampler)
    "vit:linear_probe": (64, 2),          # B=128
    "hiera:mae_pretrain": (64, 2),        # B=128
    "hiera:finetune": (64, 2),            # B=128
    "convnextv2:fcmae_pretrain": (16, 8), # B=128 (shared runtime keys)
    "convnextv2:finetune": (16, 8),       # B=128 (shared runtime keys)
    "siglip2:finetune": (16, 2),          # B=32
    "dinov3:ssl": (ACCEPTED_DINOV3_PHYSICAL_BATCH, ACCEPTED_DINOV3_ACCUMULATION), # B=32 (researcher approved 16x2)
    "dinov3:gram": (ACCEPTED_DINOV3_PHYSICAL_BATCH, ACCEPTED_DINOV3_ACCUMULATION), # B=32 (researcher approved 16x2)
    "dinov3:linear_probe": (16, 1),       # B=16
}

# Scheduler lengths in validation intervals, independent of stopping.
# ResNet-50 preserves its already-approved 90-epoch adaptive progressive SGD schedule.
SCHEDULES: dict[str, dict[str, Any]] = {
    "resnet50:train": {"kind": "epochs", "horizon": 90, "warmup_frac": 5 / 90},
    "vit:supcon_stage1": {"kind": "epochs", "horizon": 40, "warmup_frac": 0.10},
    "vit:linear_probe": {"kind": "epochs", "horizon": 30, "warmup_frac": 0.05},
    "hiera:mae_pretrain": {"kind": "epochs", "horizon": 50, "warmup_frac": 0.05},
    "hiera:finetune": {"kind": "epochs", "horizon": 35, "warmup_frac": 0.05},
    "convnextv2:fcmae_pretrain": {"kind": "equivalent_epochs", "horizon": 25, "warmup_frac": 0.08},
    "convnextv2:finetune": {"kind": "equivalent_epochs", "horizon": 25, "warmup_frac": 0.08},
    "siglip2:finetune": {"kind": "epochs", "horizon": 20, "warmup_frac": 0.10},
    "dinov3:ssl": {"kind": "equivalent_epochs", "horizon": 12, "warmup_frac": 0.10},
    "dinov3:gram": {"kind": "equivalent_epochs", "horizon": 6, "warmup_frac": 0.10},
    "dinov3:linear_probe": {"kind": "epochs", "horizon": 30, "warmup_frac": 0.0},
}


def _closest_measured_bucket(bname: str) -> str:
    h, w = map(int, bname.split("x"))
    ar = max(h, w) / min(h, w)
    cands = (("224x224", 1.0), ("192x256", 256 / 192), ("160x320", 320 / 160), ("96x512", 512 / 96))
    return min(cands, key=lambda c: abs(math.log(ar / c[1])))[0]


def _weighted_throughputs(cal: dict[str, Any], bb: dict[str, Any]) -> dict[str, dict[str, float]]:
    e2_pb = bb["selection"]["views"]["E2"]["matched_exposure_batches"]["per_bucket"]
    e3_pb = bb["selection"]["views"]["E3-E5"]["batches"]["per_bucket"]
    e2_tot = sum(v["samples"] for v in e2_pb.values())
    e3_tot = sum(v["samples"] for v in e3_pb.values())
    if e2_tot != KNOWN_TRAIN_COUNT or e3_tot != KNOWN_TRAIN_COUNT:
        raise ValueError("Bucket counts disagree with the known training cohort")
    out: dict[str, dict[str, float]] = {}
    for sk, (b_rec, _) in RECOMMENDED_BATCH.items():
        st = cal["stages"][sk]
        tps_map: dict[str, float] = {}
        peak_res = 0
        for sname, sdata in st["shapes"].items():
            rows = sdata.get("measurements", []) if isinstance(sdata, dict) else sdata
            for r in rows:
                if (r.get("micro_batch_size") == b_rec and r.get("accumulation") == RECOMMENDED_BATCH[sk][1]):
                    if (r["status"] != "ok" or r["oom"] or r["amp_overflows"] or r["provisional"]
                            or not r["finite_loss"] or not r["finite_grads"] or r["effective_batch_size"] != b_rec * RECOMMENDED_BATCH[sk][1]
                            or r["headroom_fraction_total"] < 0.15 or not 0 < r["peak_allocated_bytes"] <= r["peak_reserved_bytes"]
                            or not math.isfinite(r["images_per_second"]) or r["images_per_second"] <= 0
                            or sname in tps_map):
                        raise ValueError(f"Invalid calibration for {sk} at {sname}")
                    tps_map[sname] = float(r["images_per_second"])
                    peak_res = max(peak_res, int(r.get("peak_reserved_bytes") or 0))
        if set(tps_map) != {"224x224", "192x256", "160x320", "96x512"}:
            raise ValueError(f"Missing calibrated shapes for {sk}")
        t_e1 = tps_map["224x224"]
        t_e2 = 1.0 / sum((v["samples"] / e2_tot) / tps_map[_closest_measured_bucket(bn)] for bn, v in e2_pb.items())
        t_e3 = 1.0 / sum((v["samples"] / e3_tot) / tps_map[_closest_measured_bucket(bn)] for bn, v in e3_pb.items())
        t_5c = 5.0 / (1.0 / t_e1 + 1.0 / t_e2 + 3.0 / t_e3)
        out[sk] = {"E1_ips": t_e1, "E2_ips": t_e2, "E3E5_ips": t_e3, "avg5c_ips": t_5c,
                   "peak_reserved_bytes": peak_res, "shape_ips": tps_map}
    return out


def _updates_for_stage(sk: str, intervals: int, eff_b: int, n_train: int = KNOWN_TRAIN_COUNT) -> int:
    if sk == "resnet50:train" and intervals == 90:
        return (
            48 * math.ceil(n_train / 256)
            + 14 * math.ceil(n_train / 512)
            + 28 * math.ceil(n_train / 1024)
        )
    return intervals * max(1, n_train // eff_b)


def _pilot_evidence(pilot_dir: Path, identity: dict, specs: dict):
    """Read a snapshot without touching live checkpoints or inferring completion from elapsed time."""
    summary_path = pilot_dir / "pilot_summary.json"
    ledger_path = pilot_dir / "budget_ledger.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else {}
    entries = ledger.get("entries", [])
    seconds = ledger.get("consumed_gpu_seconds")
    if seconds is not None and (
        not math.isfinite(seconds) or seconds < 0
        or any(not math.isfinite(e["seconds"]) or e["seconds"] < 0 for e in entries)
        or not math.isclose(seconds, sum(e["seconds"] for e in entries), abs_tol=0.001)
    ):
        raise ValueError("Pilot ledger total disagrees with recorded segments")
    matched = (summary.get("dataset_identity_sha256") == json_digest(identity)
               and summary.get("unknown_test_used") is False
               and summary.get("production_runs_modified") is False)
    evidence, measured = {}, {}
    for key, spec in specs.items():
        stage_dir = pilot_dir / key.replace(":", "_")
        path = stage_dir / "pilot_results.json"
        stage = summary.get("stages", {}).get(key)
        segments = [e for e in entries if e["label"].startswith(key + ":")]
        result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        status = "partial" if stage is not None or segments or stage_dir.is_dir() else "missing"
        reason = "Incomplete stage report or summary" if status == "partial" else "No pilot evidence"
        if any(e.get("diverged") for e in segments):
            reason = "Divergence recorded in the pilot ledger"
        elif stage and result:
            if not matched or result.get("stage_key") != key or result.get("spec") != spec:
                reason = "Cohort, scope or pilot settings mismatch"
            elif key in DINO_STAGES and result.get("lr_scaling") != "sqrt_wrt_1024_once":
                reason = "Historical double scaling (BUG-032). Excluded from LR and batch selection."
            elif result.get("summary") != stage:
                reason = "Stage report disagrees with summary"
            else:
                reason = _check_curves(result, spec)
                if not reason:
                    status = "complete"
                    measured[key] = stage
        evidence[key] = {
            "status": status, "gap": reason or None,
            "stage_report_json_sha256": json_digest(result) if result else None,
            "recorded_segments": len(segments),
            "pilot_settings": spec,
            "measured_selection": measured.get(key),
            "recorded_gpu_hours": round(sum(e["seconds"] for e in segments) / 3600, 4) if segments else None,
        }
    return measured, evidence, {
        "ledger_status": "measured" if seconds is not None else "missing",
        "recorded_gpu_hours": round(seconds / 3600, 4) if seconds is not None else None,
        "ledger_updated_at": ledger.get("updated_at"),
        "summary_updated_at": summary.get("updated_at"),
        "summary_identity_matches": matched,
        "summary_digest": json_digest(summary) if summary else None,
        "ledger_digest": json_digest(ledger) if ledger else None,
    }


def _paired_scores(result, spec, metric):
    return {m: sum(result["runs"][f"{condition}:lr_{m}x"]["history"][-1][metric]
                   for condition in DINO_VIEWS) / 2 for m in spec["lr_mults"]}


def _check_curves(result: dict, spec: dict) -> str:
    """Require the paired LR screen, its continuations and the selected foreground curve."""
    summary = result["summary"]
    runs = result.get("runs", {})
    selected = summary.get("selected_lr_multiplier")
    if selected not in spec["lr_mults"] or summary.get("selected_lr") != selected * spec["ref_lr"]:
        return "Missing or inconsistent selected LR"
    is_dino = spec.get("koleo_ab", False)
    loss = spec["kind"] in {"reconstruction", "contrastive"}
    metric = {"reconstruction": "val_loss", "contrastive": "val_loss",
              "classification": "val_balanced_acc"}.get(spec["kind"], "val_knn_bal_acc")
    for mult in spec["lr_mults"]:
        for condition in DINO_VIEWS:
            run = runs.get(f"{condition}:lr_{mult}x", {})
            history = run.get("history", [])
            if (run.get("condition") != condition or run.get("lr") != mult * spec["ref_lr"]
                    or run.get("diverged") is not False or len(history) not in (spec["screen_epoch"], spec["epochs"])
                    or any(not math.isfinite(row.get(metric, math.nan)) for row in history)):
                return "Incomplete, divergent or inconsistent paired LR screen"
            if any(row.get("eq_epoch" if is_dino else "epoch") != i for i, row in enumerate(history, 1)):
                return "Noncontiguous pilot history"
            if spec["kind"] == "classification":
                for i, row in enumerate(history):
                    expected = spec["B"] * (2 ** (i // 2) if spec.get("adaptive_check") else 1)
                    if row.get("effective_batch_size") != expected:
                        return "Pilot effective batch mismatch"
    for condition in DINO_VIEWS:
        lengths = [len(runs[f"{condition}:lr_{m}x"]["history"]) for m in spec["lr_mults"]]
        if lengths.count(spec["epochs"]) != (3 if is_dino else 2):
            return "Missing pilot continuation"
    scores = _paired_scores(result, spec, metric)
    if selected != (min if loss else max)(scores, key=scores.get):
        return "Selected LR disagrees with paired curves"
    if spec["kind"] == "classification":
        reported = summary.get("lr_selection_scores", {})
        if any(abs(reported.get(f"{m}x", math.inf) - score) > 1e-6 for m, score in scores.items()):
            return "Reported LR scores disagree with paired curves"
    if is_dino:
        for b in (4, 16):
            for condition in ("original", "foreground"):
                probe = result.get("koleo_ab", {}).get(f"b{b}_{condition}", {})
                if (probe.get("physical_batch_size") != b or probe.get("accumulation") != 32 // b
                        or probe.get("diverged") is not False or len(probe.get("history", [])) != 1):
                    return "Incomplete KoLeo comparison"
    if loss:
        curve = runs[f"foreground:lr_{selected}x"]["history"]
        if len(curve) < 3:
            return "Insufficient foreground loss observations"
        delta = calibrate_loss_min_delta([row[metric] for row in curve])["calibrated_min_delta"]
        if summary.get("min_delta_calibration", {}).get("calibrated_min_delta") != delta:
            return "Loss threshold disagrees with foreground curve"
    return ""


def _verify_dino_arm(run, config, key, view, batch, mult, epochs, plan, parent, initial_sha):
    """Recompute the schedule and each applied group rate from the unscaled reference."""
    cfg = dino_pilot_config(config, config["optimizer"]["lr"] * mult, batch, 32 // batch)
    opt = cfg["optimizer"]
    peak = opt["lr"] * math.sqrt(32 / 1024)
    updates = plan["train_samples"] // 32
    history = run["history"]
    groups = run["optimizer_groups"]
    if (run["condition"] != view or run["diverged"] is not False or len(history) != epochs
            or run["physical_batch_size"] != batch or run["accumulation"] != 32 // batch
            or run["initial_sha256"] != initial_sha or run["parent_sha256"] != parent
            or run["base_lr"] != opt["lr"] or run["lr"] != peak or run["effective_peak_lr"] != peak
            or not groups or not any(g["lr_multiplier"] == 1 and not g["last_layer"] for g in groups)):
        raise ValueError(f"Invalid corrected arm for {key} {view}")
    observed = []
    for epoch, row in enumerate(history, 1):
        if (row["eq_epoch"] != epoch or row["optimizer_updates"] != updates or row["samples"] != updates * 32
                or (row["physical_batch_size"], row["accumulation"]) != (batch, 32 // batch)
                or len(row["lr_history"]) != updates or len(row["grad_norms"]) != updates
                or not 0 <= row["val_knn_bal_acc"] <= 1 or row["images_per_second"] <= 0
                or not 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"]
                or not all(math.isfinite(v) and v >= 0 for v in row["grad_norms"])
                or not all(math.isfinite(row[k]) for k in ("total_loss", "koleo_loss", "dino_loss", "ibot_loss", "gram_loss"))):
            raise ValueError(f"Missing or invalid telemetry for {key} {view}")
        for diag, count in (("collapse_ref", plan["train_samples"]),
                            ("collapse_val", plan["validation_samples"])):
            d = row[diag]
            warning = d["mean_unit_feature_std"] < 1e-3 or d["effective_rank"] < 2 or d["near_zero_norm_fraction"] > 0.01
            if d["count"] != count or d["collapse_warning"] is not warning:
                raise ValueError(f"Inconsistent collapse diagnostics for {key} {view}")
        for record in row["lr_history"]:
            step = len(observed)
            scheduled = dinov3_schedules(cfg, step, updates * epochs)["lr"]
            expected = [0.0 if group["last_layer"] and step < opt["freeze_last_steps"]
                        else scheduled * group["lr_multiplier"] for group in groups]
            if (record["update"] != step or record["scheduled_lr"] != scheduled
                    or record["optimizer_group_lrs"] != expected):
                raise ValueError(f"Scheduled or applied LR mismatch for {key} {view} update {step}")
            observed.append(scheduled)
    if not math.isclose(max(observed), peak, rel_tol=1e-12):
        raise ValueError(f"Expected one LR scaling operation for {key} {view}")


def _corrected_comparison(path, historical, receipt_path, classes):
    """Validate a complete, isolated comparison before making any production draft changes."""
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    prior = historical_usage(historical, receipt["dataset"])
    summary = json.loads((path / "pilot_summary.json").read_text(encoding="utf-8"))
    ledger_path = path / "budget_ledger.json"
    ledger = reconcile_ledger(ledger_path)
    seconds = ledger["consumed_gpu_seconds"]
    cumulative = round(prior["seconds"] + seconds, 3)
    identity = json_digest(receipt["dataset"])
    plan = dino_comparison_plan({k: classes * DEFAULT_PILOT_SPECS[k]["train_per_class"] for k in DINO_STAGES},
                                validation_count=classes * DEFAULT_PILOT_SPECS[DINO_STAGES[0]]["val_per_class"])
    if (summary.get("kind") != "osr_corrected_dinov3_comparison" or summary.get("complete") is not True
            or summary["master_seed"] != 42 or summary["plan"] != plan or summary["receipt_sha256"] != digest(receipt_path)
            or summary["dataset_identity_sha256"] != identity or summary["historical"] != prior or ledger["historical"] != prior
            or summary["unknown_test_used"] is not False or summary["production_runs_modified"] is not False
            or summary["launch_authorized"] is not False or summary["approved"] is not False
            or summary["ledger_sha256"] != digest(ledger_path) or summary["consumed_gpu_seconds"] != seconds
            or summary["cumulative_gpu_seconds"] != cumulative or not 0 < cumulative <= ledger["cumulative_cap_hours"] * 3600 <= 86400
            or set(summary["stages"]) != set(DINO_STAGES)):
        raise ValueError("Inconsistent corrected comparison identity, authorization, or budget")
    config = load_dinov3_config(ROOT / "configs/dinov3.json")
    entries = {e["label"]: e for e in ledger["entries"]}
    if len(entries) != len(ledger["entries"]):
        raise ValueError("Duplicate corrected pilot ledger entries")
    reports = {}
    validation_sha = None
    for key in DINO_STAGES:
        stage_dir = path / key.replace(":", "_")
        report_path = stage_dir / "pilot_results.json"
        result = json.loads(report_path.read_text(encoding="utf-8"))
        spec = DEFAULT_PILOT_SPECS[key]
        evidence = summary["stages"][key]
        validation = result["validation"]
        stage_plan = plan["stages"][key]
        if (digest(report_path) != evidence["report_sha256"] or result["summary"] != evidence["summary"]
                or result["dataset_identity_sha256"] != identity or result["config_sha256"] != json_digest(config)
                or result["master_seed"] != 42 or result["stage_key"] != key or result["spec"] != spec
                or result["lr_scaling"] != "sqrt_wrt_1024_once" or digest(stage_dir / "initial.pt") != result["initial_sha256"]
                or validation["selection_condition"] != "foreground" or validation["validation_samples"] != stage_plan["validation_samples"]
                or validation["reference_samples"] != classes * stage_plan["reference_per_class"]
                or any(validation[k] != value for k, value in plan["validation"].items())
                or (validation_sha and validation_sha != validation["validation_instance_ids_sha256"])):
            raise ValueError(f"Invalid corrected evidence binding for {key}")
        validation_sha = validation["validation_instance_ids_sha256"]
        gap = _check_curves(result, spec)
        if gap or len(result["runs"]) != 6 or len(result["koleo_ab"]) != 4:
            raise ValueError(f"{key}: {gap}")
        orders = {}
        for view in DINO_VIEWS:
            parent = None if key == DINO_STAGES[0] else summary["ssl_parents"][view]["sha256"]
            arms = [(result["koleo_ab"][f"b{b}_{view}"], b, 1.0, 1) for b in (4, 16)]
            arms += [(result["runs"][f"{view}:lr_{m}x"], 16, m, spec["epochs"]) for m in spec["lr_mults"]]
            for run, batch, mult, epochs in arms:
                _verify_dino_arm(run, config, key, view, batch, mult, epochs, stage_plan, parent, result["initial_sha256"])
                entry = entries.pop(f"{key}:{run['label']}")
                if (entry["diverged"] is not False or entry["parent_sha256"] != parent
                        or entry["optimizer_updates"] != epochs * (stage_plan["train_samples"] // 32)
                        or entry["seconds"] < run["elapsed_seconds"]):
                    raise ValueError(f"Ledger disagrees with {key} {run['label']}")
                for row in run["history"]:
                    if orders.setdefault(row["eq_epoch"], row["order_sha256"]) != row["order_sha256"]:
                        raise ValueError(f"Unmatched order in {key}")
        scores = _paired_scores(result, spec, "val_knn_bal_acc")
        if result["summary"]["lr_selection_knn_scores"] != {f"{m}x": round(v, 6) for m, v in scores.items()}:
            raise ValueError(f"Inconsistent corrected LR rankings for {key}")
        if key == DINO_STAGES[0]:
            selected = result["summary"]["selected_lr_multiplier"]
            for view in DINO_VIEWS:
                parent = result["runs"][f"{view}:lr_{selected}x"]["checkpoint"]
                if (parent != summary["ssl_parents"][view] or parent != result["ssl_parents"][view]
                        or parent["file"] != f"{view}_{selected}x.pt" or digest(stage_dir / parent["file"]) != parent["sha256"]):
                    raise ValueError("Incorrect SSL parent lineage")
        reports[key] = result
    if entries:
        raise ValueError("Unregistered corrected pilot ledger entries")
    return {
        "schema": 1, "kind": "osr_corrected_dinov3_comparison_report", "dry_run": False,
        "launch_authorized": False, "approved": False, "plan": plan, "dataset_identity_sha256": identity,
        "receipt_sha256": digest(receipt_path), "pilot_summary_sha256": digest(path / "pilot_summary.json"),
        "ledger_sha256": digest(ledger_path), "historical": prior, "ssl_parents": summary["ssl_parents"],
        "gpu": summary["gpu"], "gpu_total_bytes": summary["gpu_total_bytes"],
        "corrected_gpu_seconds": seconds, "cumulative_gpu_seconds": cumulative, "remaining_gpu_seconds": round(86400 - cumulative, 3),
        "stages": reports, "ledger_entries": ledger["entries"],
    }


def _summarize_comparison(comparison, throughputs):
    """Keep measured screen rankings distinct from a recommendation and researcher approval."""
    recommendations = {}
    for key, stage in comparison["stages"].items():
        runs = list(stage["koleo_ab"].values()) + list(stage["runs"].values())
        rows = [row for run in runs for row in run["history"]]
        warnings = [run["label"] for run in runs if any(
            row["collapse_ref"]["collapse_warning"] or row["collapse_val"]["collapse_warning"]
            for row in run["history"])]
        selected = stage["summary"]["selected_lr_multiplier"]
        batch_scores = {view: {str(b): stage["koleo_ab"][f"b{b}_{view}"]["history"][-1]["val_knn_bal_acc"]
                               for b in (4, 16)} for view in DINO_VIEWS}
        scores = {view: {str(m): stage["runs"][f"{view}:lr_{m}x"]["history"][-1]["val_knn_bal_acc"]
                         for m in stage["spec"]["lr_mults"]} for view in DINO_VIEWS}
        reasons = []
        ranking = stage["summary"]["lr_selection_knn_scores"]
        tied = [m for m, score in ranking.items() if score == max(ranking.values())]
        if len(tied) > 1:
            reasons.append("Paired k-NN tie at " + ", ".join(tied) + ".")
        if warnings:
            reasons.append("Representation collapse warnings require researcher review.")
        if any(s["16"] < s["4"] for s in batch_scores.values()):
            reasons.append("Physical batch 16 trails batch 4 in at least one view.")
        if any(s[str(selected)] <= max(v for m, v in s.items() if m != str(selected)) for s in scores.values()):
            reasons.append("No unique LR winner shared by both views.")
        ips = {}
        for view in DINO_VIEWS:
            curves = [row for r in stage["runs"].values() if r["condition"] == view for row in r["history"]]
            ips[view] = sum(r["samples"] for r in curves) / sum(r["train_seconds"] for r in curves)
        wt = throughputs[key]
        wt["avg5c_ips"] = 5 / (1 / ips["original"] + 1 / ips["foreground"] + 1 / wt["E2_ips"] + 2 / wt["E3E5_ips"])
        recommendations[key] = {
            "batch_knn": batch_scores, "lr_knn": scores, "collapse_warnings": warnings,
            "paired_knn_leaders": tied,
            "validation_intervals": len(rows),
            "warning_intervals": sum(row["collapse_ref"]["collapse_warning"] or row["collapse_val"]["collapse_warning"]
                                     for row in rows),
            "optimizer_updates": sum(row["optimizer_updates"] for row in rows),
            "clipped_updates": sum(row["clipped_updates"] for row in rows),
            "max_gradient_norm": max(row["grad_norm_max"] for row in rows),
            "peak_reserved_fraction": max(row["peak_reserved_bytes"] for row in rows) / comparison["gpu_total_bytes"],
            "recommendation": None if reasons else {"physical_batch_size": 16, "accumulation": 2, "lr_multiplier": selected},
            "review_reasons": reasons, "square_screen_ips": ips,
            "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in rows),
            "peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in rows),
            "host_peak_rss_bytes": max(r["host_peak_rss_bytes"] for r in rows),
            "gpu_seconds": round(sum(e["seconds"] for e in comparison["ledger_entries"] if e["label"].startswith(key + ":")), 3),
        }
    choices = [r["recommendation"] for r in recommendations.values()]
    shared = choices[0] if choices[0] == choices[1] else None
    comparison.update(findings=recommendations, shared_recommendation=shared,
                      lr_choice="pending_researcher_review", koleo_batch_choice="pending_researcher_review")
    if len(recommendations["dinov3:ssl"]["paired_knn_leaders"]) > 1:
        comparison["gram_parent_selection"] = {
            "rule": "First maximum paired final SSL k-NN score in screen order",
            "multiplier": comparison["stages"]["dinov3:ssl"]["summary"]["selected_lr_multiplier"],
            "scope": "Gram pilot only",
        }
    return shared


def _approval_flags(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"approved", "pilot_authorized", "launch_authorized", "q8_production_budget_finalized"}:
                yield key, child
            yield from _approval_flags(child)
    elif isinstance(value, list):
        for child in value:
            yield from _approval_flags(child)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path("C:/OSR-Training/study"))
    parser.add_argument("--receipt", type=Path, default=Path("C:/OSR-Training/v1.3-c0/dataset-receipt.json"))
    parser.add_argument("--pilot-dir", type=Path, default=Path("C:/OSR-Training/pilots/q8-bounded-v1"))
    parser.add_argument("--corrected-dir", type=Path, default=CORRECTED_PILOTS)
    parser.add_argument("--output-dir", type=Path, default=Path("C:/OSR-Training/study/approval_package"))
    args = parser.parse_args(argv)

    out_dir = args.output_dir.resolve()
    for existing in out_dir.rglob("*.json"):
        content = json.loads(existing.read_text(encoding="utf-8"))
        # A preflight records the already approved class split as evidence.
        if (existing == out_dir / "preflight_diagnostic_unapproved.json"
                and content.get("mode") == "no_training_preflight" and content.get("passed") is False):
            content = {k: v for k, v in content.items() if k != "verified"}
        if any(value is True for _, value in _approval_flags(content)):
            raise ValueError(f"Refusing to overwrite approved artifact: {existing}")
    rec_dir = out_dir / "recipes"
    rep_dir = out_dir / "resource_reports"
    rec_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    study = args.study_dir.resolve()
    data_path = study / "dataset.json"
    cohort_path = study / "cohort.csv"
    bank_path = study / "bucket_bank.json"
    atlas_path = study / "noise_atlas" / "manifest.json"
    cal_path = study / "final_nvme_batch_calibration_report.json"
    split_path = study / "class_split.json"

    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    bb = json.loads(bank_path.read_text(encoding="utf-8"))
    pilot_summary_path = args.pilot_dir / "pilot_summary.json"
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    if (receipt["dataset"]["cohort"] != digest(cohort_path)
            or receipt["dataset"]["selection_condition"] != "foreground"
            or receipt["exposures"]["samples"]["known_train"] != KNOWN_TRAIN_COUNT):
        raise ValueError("Receipt does not bind the expected Q8 cohort")
    if receipt.get("verified") is not True:
        raise ValueError("A verified dataset receipt is required")
    if not cal.get("calibration_complete") or cal.get("provisional") or cal.get("mode") != "final":
        raise ValueError("Expected final NVMe calibration evidence")
    for name, path in {"dataset_json": data_path, "class_manifest": split_path,
                       "bucket_bank": bank_path, "noise_atlas": atlas_path}.items():
        if cal["gate_digests"][name] != digest(path):
            raise ValueError(f"Calibration binding mismatch: {name}")
    if receipt["dataset"]["class_split"] != cal["gate_digests"]["class_manifest"]:
        raise ValueError("Receipt class split differs from calibration")
    pstages, evidence, pilot = _pilot_evidence(args.pilot_dir, receipt["dataset"], DEFAULT_PILOT_SPECS)
    if set(ACCEPTED_HISTORICAL_RATES) - pstages.keys():
        raise ValueError("Incomplete historical pilot evidence for accepted configurations")
    classes = len(json.loads(split_path.read_text(encoding="utf-8"))["known_train"])
    comparison = _corrected_comparison(args.corrected_dir, args.pilot_dir, args.receipt, classes)
    wt = _weighted_throughputs(cal, bb)
    recommendation = _summarize_comparison(comparison, wt)
    for key in DINO_STAGES:
        result = comparison["stages"][key]
        finding = comparison["findings"][key]
        evidence[key] = {
            "status": "complete", "source": "corrected_dinov3_comparison",
            "historical": evidence[key], "stage_report_json_sha256": json_digest(result),
            "recorded_segments": 10, "recorded_gpu_hours": round(finding["gpu_seconds"] / 3600, 4),
            "pilot_settings": result["spec"], "screen_ranking": result["summary"]["lr_selection_knn_scores"],
            "findings": finding,
        }
        pstages[key] = finding
    pilot.update(historical_gpu_hours=pilot["recorded_gpu_hours"],
                 corrected_gpu_hours=round(comparison["corrected_gpu_seconds"] / 3600, 4),
                 recorded_gpu_hours=round(comparison["cumulative_gpu_seconds"] / 3600, 4),
                 remaining_gpu_hours=round(comparison["remaining_gpu_seconds"] / 3600, 4),
                 corrected_summary_sha256=comparison["pilot_summary_sha256"],
                 corrected_ledger_sha256=comparison["ledger_sha256"])

    def _p_val_sec(sk: str, fallback_frac: float, train_s_ep: float) -> float:
        s = pstages.get(sk) or {}
        fv = s.get("full_known_validation_seconds")
        if fv:
            return float(fv)
        return train_s_ep * fallback_frac

    # 1. Bind the researcher's accepted settings and keep the DINOv3 proposal reviewable.
    resolved_cfgs: dict[str, dict[str, Any]] = {}

    # ResNet-50 (preserves approved 90-ep adaptive progressive SGD schedule!)
    r_cfg = json.loads((ROOT / "configs" / "resnet50_adaptive.json").read_text(encoding="utf-8"))
    r_cfg["dynamic"] = {
        "version": 2,
        "bucket_bank_sha256": digest(bank_path),
        "noise_atlas_sha256": digest(atlas_path),
    }
    r_cfg["runtime"]["micro_batch_size"] = 32
    r_cfg["runtime"]["accumulation"] = 8
    r_cfg["runtime"]["workers"] = 4
    r_cfg["runtime"]["pin_memory"] = True
    resolved_cfgs["resnet50"] = r_cfg

    # ViT-SupCon
    v_cfg = json.loads((ROOT / "configs" / "recipes" / "vit_supcon_pilot.json").read_text(encoding="utf-8"))
    v_s1_lr = ACCEPTED_RATES["vit:supcon_stage1"]
    v_s2_lr = ACCEPTED_RATES["vit:linear_probe"]
    v_s1_ep = SCHEDULES["vit:supcon_stage1"]["horizon"]
    v_s2_ep = SCHEDULES["vit:linear_probe"]["horizon"]
    v_cfg["stage1"].update({
        "epochs": v_s1_ep, "accumulation": 4, "lr": v_s1_lr, "min_lr": v_s1_lr * 0.01,
        "warmup_updates": max(1, round(v_s1_ep * (KNOWN_TRAIN_COUNT // 128) * 0.10)),
        "workers": 4, "pin_memory": True,
    })
    v_cfg["stage2"].update({
        "epochs": v_s2_ep, "micro_batch_size": 64, "accumulation": 2, "lr": v_s2_lr, "min_lr": v_s2_lr * 0.01,
        "warmup_updates": max(1, round(v_s2_ep * (KNOWN_TRAIN_COUNT // 128) * 0.05)),
        "workers": 4, "pin_memory": True,
    })
    v_cfg["selection_condition"] = "foreground"
    resolved_cfgs["vit"] = v_cfg

    # Hiera-MAE
    h_cfg = json.loads((ROOT / "configs" / "recipes" / "hiera_mae_pilot.json").read_text(encoding="utf-8"))
    h_s1_lr = ACCEPTED_RATES["hiera:mae_pretrain"]
    h_s2_lr = ACCEPTED_RATES["hiera:finetune"]
    h_s1_ep = SCHEDULES["hiera:mae_pretrain"]["horizon"]
    h_s2_ep = SCHEDULES["hiera:finetune"]["horizon"]
    h_cfg["stage1"].update({
        "epochs": h_s1_ep, "micro_batch_size": 64, "accumulation": 2, "lr": h_s1_lr, "min_lr": h_s1_lr * 0.01,
        "warmup_updates": max(1, round(h_s1_ep * (KNOWN_TRAIN_COUNT // 128) * 0.05)),
        "workers": 4, "pin_memory": True,
    })
    h_cfg["stage2"].update({
        "epochs": h_s2_ep, "micro_batch_size": 64, "accumulation": 2, "lr": h_s2_lr, "min_lr": h_s2_lr * 0.01,
        "warmup_updates": max(1, round(h_s2_ep * (KNOWN_TRAIN_COUNT // 128) * 0.05)),
        "workers": 4, "pin_memory": True,
    })
    h_cfg["selection_condition"] = "foreground"
    resolved_cfgs["hiera"] = h_cfg

    # ConvNeXt V2
    c_cfg = json.loads((ROOT / "configs" / "recipes" / "convnextv2_pilot.json").read_text(encoding="utf-8"))
    c_s1_lr = ACCEPTED_RATES["convnextv2:fcmae_pretrain"]
    c_s2_lr = ACCEPTED_RATES["convnextv2:finetune"]
    c_s1_steps = _updates_for_stage("convnextv2:fcmae_pretrain", SCHEDULES["convnextv2:fcmae_pretrain"]["horizon"], 128)
    c_s2_steps = _updates_for_stage("convnextv2:finetune", SCHEDULES["convnextv2:finetune"]["horizon"], 128)
    c_cfg["runtime"].update({"micro_batch_size": 16, "accumulation": 8, "workers": 4, "pin_memory": True, "precision": "bf16"})
    c_cfg["pretrain"].update({"steps": c_s1_steps, "lr": c_s1_lr, "min_lr": c_s1_lr * 0.01, "warmup_steps": max(1, round(c_s1_steps * 0.08))})
    c_cfg["finetune"].update({"steps": c_s2_steps, "lr": c_s2_lr, "min_lr": c_s2_lr * 0.01, "warmup_steps": max(1, round(c_s2_steps * 0.08))})
    resolved_cfgs["convnextv2"] = c_cfg

    # SigLIP 2
    s_cfg = json.loads((ROOT / "configs" / "siglip2.json").read_text(encoding="utf-8"))
    s_lr = ACCEPTED_RATES["siglip2:finetune"]
    s_ep = SCHEDULES["siglip2:finetune"]["horizon"]
    s_cfg["runtime"].update({"micro_batch_size": 16, "accumulation": 2, "workers": 4, "pin_memory": True})
    s_cfg["training"].update({"epochs": s_ep, "warmup_epochs": max(1, round(s_ep * 0.10)), "lr": s_lr, "min_lr": s_lr * 0.10})
    resolved_cfgs["siglip2"] = s_cfg

    cache_dir = study / "siglip2_text_cache"
    siglip_assets = {}
    if cache_dir.is_dir():
        siglip_assets = _verify_siglip2_assets(
            s_cfg, cache_dir=cache_dir, class_split_path=split_path,
            class_mapping_path=(study / json.loads(data_path.read_text(encoding="utf-8"))["bbox_root"]
                                / "metadata" / "class_mapping.json").resolve(),
            cohort_split_sha256=receipt["dataset"]["class_split"],
        )

    # DINOv3 (researcher accepted 16x2, shared unscaled base LR 0.002 -> peak 0.0003535533905932738 after one scaling)
    d_cfg = json.loads((ROOT / "configs" / "dinov3.json").read_text(encoding="utf-8"))
    d_ssl_steps = _updates_for_stage("dinov3:ssl", SCHEDULES["dinov3:ssl"]["horizon"], ACCEPTED_DINOV3_EFFECTIVE_BATCH)
    d_gram_steps = _updates_for_stage("dinov3:gram", SCHEDULES["dinov3:gram"]["horizon"], ACCEPTED_DINOV3_EFFECTIVE_BATCH)
    d_base_lr = ACCEPTED_DINOV3_BASE_LR
    d_ssl_ref_lr = d_base_lr * math.sqrt(ACCEPTED_DINOV3_EFFECTIVE_BATCH / 1024)
    d_cfg["runtime"].update({
        "micro_batch_size": ACCEPTED_DINOV3_PHYSICAL_BATCH,
        "accumulation": ACCEPTED_DINOV3_ACCUMULATION,
        "workers": 4,
        "pin_memory": True,
    })
    d_cfg["optimizer"].update({
        "steps": d_ssl_steps,
        "lr": d_base_lr,
        "warmup_steps": max(1, round(d_ssl_steps * 0.10)),
        "temperature_warmup_steps": max(1, round(d_ssl_steps * 0.25)),
        "freeze_last_steps": max(1, round(d_ssl_steps * 0.02)),
    })
    d_cfg["gram"].update({
        "steps": d_gram_steps,
        "refresh_from_step": max(1, round(d_gram_steps * 0.33)),
        "refresh_every": max(1, round(d_gram_steps * 0.33)),
        "max_refreshes": 2,
    })
    d_cfg["validation"]["interval_steps"] = KNOWN_TRAIN_COUNT // 32
    d_cfg["linear"].update({
        "epochs": SCHEDULES["dinov3:linear_probe"]["horizon"],
        "lr": ACCEPTED_RATES["dinov3:linear_probe"],
        "batch_size": 16,
    })
    resolved_cfgs["dinov3"] = d_cfg

    resolved_cfgs = {arch: revised_recipe(cfg, arch) for arch, cfg in resolved_cfgs.items()}
    recipes_map: dict[str, str] = {}
    recipes_sha: dict[str, str] = {}
    recipe_file_sha: dict[str, str] = {}
    resource_reports_map: dict[str, str] = {}
    resource_reports_sha: dict[str, str] = {}

    for arch in ARCHITECTURES:
        rp = rec_dir / f"{arch}.resolved.json"
        write_json(rp, resolved_cfgs[arch])
        entry = next(e for e in load_registry()["experiments"].values() if e["architecture"] == arch)
        if _load_architecture_config(entry, rp)[1] != resolved_cfgs[arch]:
            raise ValueError(f"Resolved recipe changed during validation for {arch}")
        recipes_map[arch] = str(rp)
        recipes_sha[arch] = json_digest(resolved_cfgs[arch])
        recipe_file_sha[arch] = digest(rp)

        # Build per-architecture resource report bound to exact resolved recipe SHA-256 (approved=False!).
        primary_stage = {
            "resnet50": "resnet50:train",
            "vit": "vit:supcon_stage1",
            "hiera": "hiera:finetune",
            "convnextv2": "convnextv2:fcmae_pretrain",
            "siglip2": "siglip2:finetune",
            "dinov3": "dinov3:gram",
        }[arch]
        ps = pstages.get(primary_stage) or {}
        w_info = wt[primary_stage]
        phys_b, accum = RECOMMENDED_BATCH[primary_stage]
        rep_payload = {
            "schema": 1,
            "architecture": arch,
            "approved": False,
            "stopping_mode": EARLY_ONLY,
            "checkpoint_policy_sha256": digest(ROOT / "configs/checkpoint_policy.json"),
            "recipe_path": str(rp),
            "recipe_sha256": recipes_sha[arch],
            "recipe_file_sha256": recipe_file_sha[arch],
            "calibration_report_sha256": digest(cal_path),
            "verified_measurements": {k: v for k, v in wt.items() if k.startswith(arch + ":")},
            "measurement_source": "final_nvme_bucketed_calibration",
            "pilot_evidence": {k: v for k, v in evidence.items() if k.startswith(arch + ":")},
            "throughput_source": ("corrected E1/E4 screens and NVMe rectangular estimates" if arch == "dinov3"
                                  else "estimated weighted blend of NVMe measurements"),
            "peak_reserved_bytes_nvme": w_info["peak_reserved_bytes"],
            "gpu_peak_allocated_bytes": ps.get("peak_allocated_bytes"),
            "host_peak_rss_bytes": ps.get("host_peak_rss_bytes"),
            "images_per_second": round(w_info["avg5c_ips"], 3),
            "physical_micro_batch_size": phys_b,
            "accumulation": accum,
            "max_effective_batch_size_tested": ps.get("max_effective_batch_size_tested", phys_b * accum),
            "covers_accumulation_transitions": ps.get("covers_accumulation_transitions"),
            "dataloader": {"num_workers": 4, "persistent_workers": True, "pin_memory": True, "non_blocking": True, "prefetch_factor": 2},
        }
        res_p = rep_dir / f"{arch}.resource_report.json"
        write_json(res_p, rep_payload)
        resource_reports_map[arch] = str(res_p)
        resource_reports_sha[arch] = digest(res_p)

    write_json(out_dir / "recipes_map.json", recipes_map)
    write_json(out_dir / "resource_reports_map.json", resource_reports_map)

    # Copy authoritative annotation policy reference.
    ann_policy = out_dir / "annotation_policy.md"
    from standard_vit.repro import atomic_write
    atomic_write(ann_policy, lambda out: out.write((ROOT / "docs" / "IMPLEMENTATION_RECORD.md").read_bytes()))

    proposed_rates = {
        "resnet50:train": r_cfg["training"]["reference_lr"],
        "vit:supcon_stage1": v_s1_lr, "vit:linear_probe": v_s2_lr,
        "hiera:mae_pretrain": h_s1_lr, "hiera:finetune": h_s2_lr,
        "convnextv2:fcmae_pretrain": c_s1_lr, "convnextv2:finetune": c_s2_lr,
        "siglip2:finetune": s_lr,
        "dinov3:ssl": d_ssl_ref_lr, "dinov3:gram": d_ssl_ref_lr,
        "dinov3:linear_probe": d_cfg["linear"]["lr"],
    }
    # 2. Project time at the draft caps and under illustrative stopping assumptions.
    stage_table: dict[str, Any] = {}
    architecture_hours = {name: dict.fromkeys(ARCHITECTURES, 0.0)
                          for name in ("horizon_plus_patience", "halfway_plus_patience")}
    for sk, spec in SCHEDULES.items():
        arch = sk.split(":")[0]
        cfg = resolved_cfgs[arch]
        opts = stage_options(cfg, sk)
        phys_b, accum = RECOMMENDED_BATCH[sk]
        eff_b = phys_b * accum
        intervals = spec["horizon"]
        per_epoch = KNOWN_TRAIN_COUNT // eff_b
        train_s = KNOWN_TRAIN_COUNT / wt[sk]["avg5c_ips"]
        overhead = STAGE_PILOT_SPECS[sk]["validation_overhead_fraction"]
        val_s = _p_val_sec(sk, overhead, train_s)
        measured_val = bool(pstages.get(sk, {}).get("full_known_validation_seconds"))
        accepted = sk in ACCEPTED_RATES
        monitor = planning_monitor(sk, cfg, per_epoch)
        grace_end = max([monitor.warmup, *(end for _, end in monitor.transition_windows)])
        periodic = cfg["runtime"]["checkpoint_every"] if STAGES[sk][1] == "steps" else None
        scenarios = {}
        for name, last_improvement in (("horizon_plus_patience", intervals),
                                       ("halfway_plus_patience", math.ceil(intervals / 2))):
            n = max(last_improvement, grace_end, 1) + monitor.patience
            saves = n
            if periodic:
                saves += n * per_epoch // periodic - n // (periodic // math.gcd(periodic, per_epoch))
            # One separate best save per condition. Periodic and boundary writes can coincide.
            seconds = n * (train_s + val_s) + (saves + 1) * 2.5
            hours = 5 * seconds / 3600
            architecture_hours[name][arch] += hours
            scenarios[name] = {"last_meaningful_improvement": max(last_improvement, grace_end, 1),
                               "validation_intervals": n, "checkpoint_events_per_condition": saves + 1,
                               "five_conditions_hours": hours}
        stage_table[sk] = {
            "pilot_evidence": evidence[sk],
            "stopping_mode": EARLY_ONLY,
            "policy": stage_policy(sk),
            "stage_options_sha256": json_digest(opts),
            "runtime_selection": monitor.state["policy"],
            "assumed_updates_per_epoch": per_epoch,
            "schedule_horizon_intervals": intervals,
            "schedule_unit": spec["kind"],
            "schedule_optimizer_updates_estimate": _updates_for_stage(sk, intervals, eff_b),
            "throughput_source": ("corrected E1/E4 screens and NVMe rectangular estimates" if sk in DINO_STAGES
                                  else "NVMe calibration, weighted blend of four measured shapes"),
            "screening_scope": "E1/E4, known-only, foreground validation",
            "calibrated_square_ips": round(wt[sk]["E1_ips"], 2),
            "validation_time_source": "pilot_full_known_validation" if measured_val else "fallback_fraction_of_train",
            "validation_fraction_assumption": None if measured_val else overhead,
            "checkpoint_seconds_assumption": 2.5,
            "periodic_checkpoint_steps": periodic,
            "physical_batch_size": phys_b,
            "accumulation": accum,
            "effective_batch_size": eff_b,
            "accumulation_schedule": [8, 16, 32] if sk == "resnet50:train" else [accum],
            "bucket_weighted_5c_ips": wt[sk]["avg5c_ips"],
            "patience": monitor.patience,
            "primary_metric": monitor.primary_metric,
            "min_delta": monitor.min_delta,
            "min_delta_source": "researcher_approved_relative_floor" if monitor.mode == "min" else "policy_fixed_0.001",
            "pilot_selected_lr_multiplier": pstages[sk].get("selected_lr_multiplier") if accepted else None,
            "proposed_lr": proposed_rates[sk],
            "configuration_status": "researcher_accepted" if accepted else "pending_researcher_review",
            "lr_source": ("researcher_accepted_from_corrected_pilot" if sk in DINO_STAGES
                          else "researcher_accepted" if accepted
                          else "reference_pending_review"),
            "lr_gap": None if accepted else "Shared SSL/Gram LR and KoLeo batch require researcher review.",
            "train_seconds_per_interval": train_s,
            "validation_seconds_per_interval": val_s,
            "scenarios": scenarios,
        }
    order = order_by_duration(architecture_hours["horizon_plus_patience"])
    queue = build_queue(architecture_order=order)
    queue["architecture_hours"] = architecture_hours
    queue_path = out_dir / "sequential_30run_queue.json"
    write_json(queue_path, queue)
    plan_path = out_dir / "dinov3_comparison_plan.json"
    write_json(plan_path, comparison["plan"])
    comparison_path = out_dir / "dinov3_comparison_report.json"
    write_json(comparison_path, comparison)

    # 3. Stage approval map template (all awaiting researcher approval).
    reg = load_registry()
    stage_map_template: dict[str, Any] = {}
    for arch in order:
        for cond in CONDITIONS:
            entry = next(e for e in reg["experiments"].values() if e["architecture"] == arch and e["condition"] == cond)
            for st in entry["stages"]:
                sid = st["stage_id"]
                if sid == "cache_text":
                    continue
                key = _approval_lookup_keys(entry, sid)[0]
                stage_map_template[key] = {
                    "path": f"<RESEARCHER_SIGNED_APPROVAL_{entry['experiment_id']}_{sid}.json>",
                    "sha256": "<SHA256_OF_SIGNED_APPROVAL_FILE>",
                    "approved": False,
                    "configuration_status": stage_table[f"{arch}:{sid}"]["configuration_status"],
                    "recipe_sha256": recipes_sha[arch],
                    "recipe_file_sha256": recipe_file_sha[arch],
                    "resource_report_sha256": resource_reports_sha[arch],
                    "stage_options_sha256": stage_table[f"{arch}:{sid}"]["stage_options_sha256"],
                    "runtime_selection_sha256": json_digest(stage_table[f"{arch}:{sid}"]["runtime_selection"]),
                    "checkpoint_policy_sha256": digest(ROOT / "configs/checkpoint_policy.json"),
                }
    stage_map_path = out_dir / "stage_approval_map_template.json"
    write_json(stage_map_path, stage_map_template)

    sig_cache_fp = siglip_assets.get("text_cache_fingerprint")

    # 4. Q8 draft with researcher-controlled approval flags disabled.
    budget_doc = {
        "schema": 3,
        "decision": "Q8",
        "stopping_mode": EARLY_ONLY,
        "pilot_authorized": False,
        "known_train_count": KNOWN_TRAIN_COUNT,
        "dinov3_lr_choice": "researcher_accepted_base_0.002_effective_peak_0.0003535534",
        "dinov3_recommendation": recommendation,
        "dinov3_accepted_settings": {
            "physical_batch_size": d_cfg["runtime"]["micro_batch_size"],
            "accumulation": d_cfg["runtime"]["accumulation"],
            "effective_batch_size": ACCEPTED_DINOV3_EFFECTIVE_BATCH,
            "base_lr": d_base_lr,
            "effective_peak_lr": d_ssl_ref_lr,
            "lr_scaling": "sqrt_wrt_1024_once",
            "status": "researcher_accepted",
            "approval_date": "2026-12-29",
            "rationale": (
                "Adopted from completed corrected GPU pilot evidence: 16x2 improved throughput "
                "43-45% (SSL) and 16-18% (Gram) with comparable/higher k-NN and zero Gram collapse "
                "warnings; base LR 0.002 (2x) tied for top SSL paired k-NN (0.8750%), cleared endpoint "
                "feature-spread warning in both views (0.002105/0.002280 vs 0.001 threshold), and "
                "reduced SSL gradient clipping (37 vs 66/68 at 0.5x)."
            ),
            "limitations": [
                "Short bounded screens do not establish full-run convergence or OSR performance.",
                "Gram pilot used the 0.5x SSL parent checkpoints (first tied maximum rule) rather than 2x SSL parents.",
                "10 of 16 SSL screen intervals emitted collapse warnings; monitor full training collapse diagnostics.",
            ],
            "gram_pilot_parent_selection": comparison.get("gram_parent_selection"),
        },
        "dinov3_draft_settings": {"physical_batch_size": d_cfg["runtime"]["micro_batch_size"],
                                  "accumulation": d_cfg["runtime"]["accumulation"],
                                  "base_lr": d_base_lr, "effective_peak_lr": d_ssl_ref_lr,
                                  "status": "researcher_accepted"},
        "researcher_accepted_configurations": {key: {
            "physical_batch_size": RECOMMENDED_BATCH[key][0],
            "accumulation_schedule": stage_table[key]["accumulation_schedule"],
            "lr": rate,
        } for key, rate in ACCEPTED_RATES.items()},
        "approved_architecture_order": order,
        "ordered_experiment_ids": queue["ordered_experiment_ids"],
        "architecture_hours": architecture_hours,
        "ordering_scenario": "horizon_plus_patience",
        "planning_assumptions": "Last meaningful improvement at horizon or halfway, after grace. Full patience follows. No time or update limits. One separate best write per condition. ResNet throughput extrapolated across batch phases.",
        "status": "AWAITING_RESEARCHER_APPROVAL",
        "approved": False,
        "q8_production_budget_finalized": False,
        "launch_authorized": False,
        "scenario_hours": {name: sum(hours.values()) for name, hours in architecture_hours.items()},
        "pilot_compute_consumed_gpu_hours": pilot["recorded_gpu_hours"],
        "pilot_snapshot": pilot,
        "koleo_batch_choice": "researcher_accepted_physical_16_accum_2",
        "siglip2_assets": siglip_assets or None,
        "koleo_nvme_comparisons": cal.get("dinov3_koleo_comparisons"),
        "selection_condition": "foreground",
        "dataloader": {"num_workers": 4, "persistent_workers": True, "pin_memory": True, "non_blocking": True, "prefetch_factor": 2},
        "bindings": {
            "checkpoint_policy_sha256": digest(ROOT / "configs/checkpoint_policy.json"),
            "queue_order_sha256": queue["order_sha256"],
            "queue_sha256": digest(queue_path),
            "comparison_plan_sha256": digest(plan_path),
            "comparison_report_sha256": digest(comparison_path),
            "recipe_files": recipe_file_sha,
            "dataset_sha256": digest(data_path) if data_path.is_file() else None,
            "dataset_receipt_sha256": digest(args.receipt) if args.receipt.is_file() else None,
            "cohort_sha256": digest(cohort_path) if cohort_path.is_file() else None,
            "class_split_sha256": digest(split_path) if split_path.is_file() else None,
            "bucket_bank_sha256": digest(bank_path) if bank_path.is_file() else None,
            "noise_atlas_sha256": digest(atlas_path) if atlas_path.is_file() else None,
            "calibration_report_sha256": digest(cal_path) if cal_path.is_file() else None,
            "approval_map_sha256": digest(stage_map_path),
            "annotation_policy_sha256": digest(ann_policy),
            "resolved_recipes": recipes_sha,
            "resource_reports": resource_reports_sha,
            "siglip2_weights_sha256": siglip_assets.get("weights_sha256"),
            "siglip2_text_cache_fingerprint": sig_cache_fp,
        },
        "stages": stage_table,
    }
    budget_doc_path = out_dir / "q8_production_budget_approval.json"
    write_json(budget_doc_path, budget_doc)

    index = {
        "schema": 2,
        "kind": "osr_consolidated_production_approval_package",
        "approved": False,
        "dataset_receipt": str(args.receipt),
        "dataset_receipt_exists": args.receipt.is_file(),
        "dataset_receipt_sha256": digest(args.receipt) if args.receipt.is_file() else None,
        "recipes_map": str(out_dir / "recipes_map.json"),
        "recipes_sha256": recipes_sha,
        "resource_reports_map": str(out_dir / "resource_reports_map.json"),
        "resource_reports_sha256": resource_reports_sha,
        "annotation_policy": str(ann_policy),
        "stage_approval_map_template": str(stage_map_path),
        "q8_budget_approval_document": str(budget_doc_path),
        "pilot_summary": str(pilot_summary_path) if pilot_summary_path.is_file() else None,
        "pilot_snapshot": pilot,
        "stage_evidence": {key: state["status"] for key, state in evidence.items()},
        "q8_production_budget_finalized": False,
        "launch_authorized": False,
        "pilot_compute_consumed_gpu_hours": budget_doc["pilot_compute_consumed_gpu_hours"],
        "stopping_mode": EARLY_ONLY,
        "pilot_authorized": False,
        "scenario_hours": budget_doc["scenario_hours"],
        "architecture_hours": architecture_hours,
        "approved_architecture_order": order,
        "queue": str(queue_path),
        "queue_order_sha256": queue["order_sha256"],
        "dinov3_comparison_plan": str(plan_path),
        "dinov3_comparison_report": str(comparison_path),
        "dinov3_comparison_report_sha256": digest(comparison_path),
        "dinov3_recommendation": recommendation,
        "researcher_accepted_configurations": budget_doc["researcher_accepted_configurations"],
        "dinov3_lr_choice": "researcher_accepted_base_0.002_effective_peak_0.0003535534",
        "koleo_batch_choice": "researcher_accepted_physical_16_accum_2",
        "dinov3_accepted_settings": budget_doc["dinov3_accepted_settings"],
        "note": "All 11 stage configurations accepted by researcher. NVMe calibration approval, six resource reports, 55 signed stage approvals, Q8 finalization, and production launch authorization remain pending.",
    }
    if len(stage_map_template) != 55:
        raise ValueError("Expected 55 stage approvals")
    index["q8_document_sha256"] = digest(budget_doc_path)
    write_json(out_dir / "APPROVAL_PACKAGE.json", index)
    print(json.dumps(index, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
