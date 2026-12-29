"""Build the compact Q8 production approval package (all researcher approvals remain false).

Reads:
- Verified C:/OSR-Training/v1.3-c0/dataset-receipt.json
- C:/OSR-Training/study/{dataset.json,cohort.csv,bucket_bank.json,noise_atlas/manifest.json,
  final_nvme_batch_calibration_report.json,class_split.json}
- Bounded pilot outputs under C:/OSR-Training/pilots/q8-bounded-v1/{pilot_summary.json,budget_ledger.json}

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
from run_bounded_pilots import DEFAULT_PILOT_SPECS, dino_comparison_plan
from run_study import _load_architecture_config, _verify_siglip2_assets

KNOWN_TRAIN_COUNT = 412_580
ARCHITECTURES = ("resnet50", "vit", "hiera", "convnextv2", "siglip2", "dinov3")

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
    "dinov3:ssl": (16, 2),                # B=32 (or b=4x8 if researcher chooses KoLeo b=4)
    "dinov3:gram": (16, 2),               # B=32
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
                if (r.get("micro_batch_size") == b_rec and r.get("status") == "ok"
                        and r.get("accumulation") == RECOMMENDED_BATCH[sk][1]):
                    tps_map[sname] = float(r["images_per_second"])
                    peak_res = max(peak_res, int(r.get("peak_reserved_bytes") or 0))
        t_e1 = tps_map["224x224"]
        t_e2 = 1.0 / sum((v["samples"] / e2_tot) / tps_map[_closest_measured_bucket(bn)] for bn, v in e2_pb.items())
        t_e3 = 1.0 / sum((v["samples"] / e3_tot) / tps_map[_closest_measured_bucket(bn)] for bn, v in e3_pb.items())
        t_5c = 5.0 / (1.0 / t_e1 + 1.0 / t_e2 + 3.0 / t_e3)
        out[sk] = {"E1_ips": t_e1, "E2_ips": t_e2, "E3E5_ips": t_e3, "avg5c_ips": t_5c, "peak_reserved_bytes": peak_res}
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
    scores = {}
    for mult in spec["lr_mults"]:
        values = []
        for condition in ("original", "foreground"):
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
            values.append(history[-1][metric])
        scores[mult] = sum(values) / 2
    for condition in ("original", "foreground"):
        lengths = [len(runs[f"{condition}:lr_{m}x"]["history"]) for m in spec["lr_mults"]]
        if lengths.count(spec["epochs"]) != (3 if is_dino else 2):
            return "Missing pilot continuation"
    if selected != (min if loss else max)(scores, key=scores.get):
        return "Selected LR disagrees with paired curves"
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

    wt = _weighted_throughputs(cal, bb)

    def _p_lr(sk: str, fallback: float) -> float:
        s = pstages.get(sk) or {}
        val = s.get("selected_lr") if sk not in {"dinov3:ssl", "dinov3:gram"} else None
        return float(val) if val else float(fallback)

    def _p_val_sec(sk: str, fallback_frac: float, train_s_ep: float) -> float:
        s = pstages.get(sk) or {}
        fv = s.get("full_known_validation_seconds")
        if fv:
            return float(fv)
        return train_s_ep * fallback_frac

    # 1. Draft recipes with reference rates wherever pilot evidence is unavailable.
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
    v_s1_lr = _p_lr("vit:supcon_stage1", v_cfg["stage1"]["lr"])
    v_s2_lr = _p_lr("vit:linear_probe", v_cfg["stage2"]["lr"])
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
    h_s1_lr = _p_lr("hiera:mae_pretrain", h_cfg["stage1"]["lr"])
    h_s2_lr = _p_lr("hiera:finetune", h_cfg["stage2"]["lr"])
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
    c_s1_lr = _p_lr("convnextv2:fcmae_pretrain", c_cfg["pretrain"]["lr"])
    c_s2_lr = _p_lr("convnextv2:finetune", c_cfg["finetune"]["lr"])
    c_s1_steps = _updates_for_stage("convnextv2:fcmae_pretrain", SCHEDULES["convnextv2:fcmae_pretrain"]["horizon"], 128)
    c_s2_steps = _updates_for_stage("convnextv2:finetune", SCHEDULES["convnextv2:finetune"]["horizon"], 128)
    c_cfg["runtime"].update({"micro_batch_size": 16, "accumulation": 8, "workers": 4, "pin_memory": True, "precision": "bf16"})
    c_cfg["pretrain"].update({"steps": c_s1_steps, "lr": c_s1_lr, "min_lr": c_s1_lr * 0.01, "warmup_steps": max(1, round(c_s1_steps * 0.08))})
    c_cfg["finetune"].update({"steps": c_s2_steps, "lr": c_s2_lr, "min_lr": c_s2_lr * 0.01, "warmup_steps": max(1, round(c_s2_steps * 0.08))})
    resolved_cfgs["convnextv2"] = c_cfg

    # SigLIP 2
    s_cfg = json.loads((ROOT / "configs" / "siglip2.json").read_text(encoding="utf-8"))
    s_lr = _p_lr("siglip2:finetune", s_cfg["training"]["lr"])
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

    # DINOv3
    d_cfg = json.loads((ROOT / "configs" / "dinov3.json").read_text(encoding="utf-8"))
    d_ssl_steps = _updates_for_stage("dinov3:ssl", SCHEDULES["dinov3:ssl"]["horizon"], 32)
    d_gram_steps = _updates_for_stage("dinov3:gram", SCHEDULES["dinov3:gram"]["horizon"], 32)
    d_ssl_ref_lr = _p_lr("dinov3:ssl", d_cfg["optimizer"]["lr"] * math.sqrt(32 / 1024))
    # Config stores unscaled base lr (scaled by sqrt(32/1024) inside trainer if lr_scaling='sqrt_wrt_1024').
    d_base_lr = d_ssl_ref_lr / math.sqrt(32 / 1024)
    d_cfg["runtime"].update({"micro_batch_size": 16, "accumulation": 2, "workers": 4, "pin_memory": True})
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
        "lr": _p_lr("dinov3:linear_probe", d_cfg["linear"]["lr"]),
        "batch_size": 16,
    })
    resolved_cfgs["dinov3"] = d_cfg

    resolved_cfgs = {arch: revised_recipe(cfg, arch) for arch, cfg in resolved_cfgs.items()}
    recipes_map: dict[str, str] = {}
    recipes_sha: dict[str, str] = {}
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
            "calibration_report_sha256": digest(cal_path),
            "measurement_source": "final_nvme_bucketed_calibration",
            "pilot_evidence": {k: v for k, v in evidence.items() if k.startswith(arch + ":")},
            "throughput_source": "estimated weighted blend of NVMe measurements",
            "peak_reserved_bytes_nvme": w_info["peak_reserved_bytes"],
            "gpu_peak_allocated_bytes": ps.get("peak_allocated_bytes"),
            "host_peak_rss_bytes": ps.get("host_peak_rss_bytes"),
            "images_per_second": round(w_info["avg5c_ips"], 3),
            "physical_micro_batch_size": phys_b,
            "accumulation": accum,
            "max_effective_batch_size_tested": ps.get("max_effective_batch_size_tested"),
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
        measured_lr = sk in pstages and sk not in {"dinov3:ssl", "dinov3:gram"}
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
            "throughput_source": "NVMe calibration, weighted blend of four measured shapes",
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
            "pilot_selected_lr_multiplier": (pstages.get(sk) or {}).get("selected_lr_multiplier") if measured_lr else None,
            "proposed_lr": proposed_rates[sk],
            "lr_source": "measured_pilot_selection" if measured_lr else "reference_recipe_fallback",
            "lr_gap": "Historical double scaling. Corrected SSL/Gram comparison pending review."
                      if sk in {"dinov3:ssl", "dinov3:gram"} else None,
            "train_seconds_per_interval": train_s,
            "validation_seconds_per_interval": val_s,
            "scenarios": scenarios,
        }
    order = order_by_duration(architecture_hours["horizon_plus_patience"])
    queue = build_queue(architecture_order=order)
    queue["architecture_hours"] = architecture_hours
    queue_path = out_dir / "sequential_30run_queue.json"
    write_json(queue_path, queue)
    classes = len(json.loads(split_path.read_text(encoding="utf-8"))["known_train"])
    comparison = dino_comparison_plan(
        {key: classes * DEFAULT_PILOT_SPECS[key]["train_per_class"] for key in ("dinov3:ssl", "dinov3:gram")},
        validation_count=classes * DEFAULT_PILOT_SPECS["dinov3:ssl"]["val_per_class"])
    comparison_path = out_dir / "dinov3_comparison_plan.json"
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
                if arch == "resnet50":
                    key = f"train:{entry['experiment_id']}"
                elif arch == "dinov3" and sid == "linear_probe":
                    key = f"{entry['experiment_id']}:linear:gram"
                elif arch == "siglip2" and sid == "finetune":
                    key = f"{entry['experiment_id']}:train"
                else:
                    key = f"{entry['experiment_id']}:{sid}"
                stage_map_template[key] = {
                    "path": f"<RESEARCHER_SIGNED_APPROVAL_{entry['experiment_id']}_{sid}.json>",
                    "sha256": "<SHA256_OF_SIGNED_APPROVAL_FILE>",
                    "approved": False,
                    "recipe_sha256": recipes_sha[arch],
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
        "dinov3_lr_choice": "pending_researcher_review",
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
        "koleo_batch_choice": "pending_researcher_review",
        "siglip2_assets": siglip_assets or None,
        "koleo_nvme_comparisons": cal.get("dinov3_koleo_comparisons"),
        "selection_condition": "foreground",
        "dataloader": {"num_workers": 4, "persistent_workers": True, "pin_memory": True, "non_blocking": True, "prefetch_factor": 2},
        "bindings": {
            "checkpoint_policy_sha256": digest(ROOT / "configs/checkpoint_policy.json"),
            "queue_order_sha256": queue["order_sha256"],
            "queue_sha256": digest(queue_path),
            "comparison_plan_sha256": digest(comparison_path),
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
        "dinov3_comparison_plan": str(comparison_path),
        "dinov3_lr_choice": "pending_researcher_review",
        "koleo_batch_choice": "pending_researcher_review",
        "note": "All researcher-controlled approval flags remain strictly false pending explicit researcher sign-off.",
    }
    if len(stage_map_template) != 55:
        raise ValueError("Expected 55 stage approvals")
    index["q8_document_sha256"] = digest(budget_doc_path)
    write_json(out_dir / "APPROVAL_PACKAGE.json", index)
    print(json.dumps(index, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
