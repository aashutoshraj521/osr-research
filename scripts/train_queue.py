"""Restartable sequential 30-run single-GPU production training queue (launch-gated).

Approved architecture order (researcher decision 2026-12-28):
1. ResNet-50: E1-E5
2. ViT-B/16: E1-E5
3. Hiera-Base: E1-E5
4. ConvNeXt V2-Base: E1-E5
5. SigLIP 2 Base/16: E1-E5
6. DINOv3 ViT-B/16: E1-E5

Strictly single-GPU, one pipeline at a time, seed 42, initial_repeats=1,
selection_condition='foreground' (Option B). Automatically skips verified completed runs
using durable ``queue_state.json`` + on-disk ``final-model-registry.json`` checks and
resumes interrupted runs cleanly via ``scripts/run_study.py --execute``.

Launch remains strictly BLOCKED until ``--budget-approval`` (``approved: true``,
``q8_production_budget_finalized: true``), ``--approval-map``, and all required dataset
and calibration artifacts are provided and validated.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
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

from experiments.study_registry import CONDITIONS, load_registry
from standard_vit.repro import atomic_write, exclusive_writer

APPROVED_QUEUE_ORDER: tuple[str, ...] = (
    "resnet50",
    "vit",
    "hiera",
    "convnextv2",
    "siglip2",
    "dinov3",
)

PROVISIONAL_CALIBRATION_CANDIDATES: dict[str, dict[str, Any]] = {
    "resnet50:train": {"b": 32, "a": "8/16/32", "B": "256/512/1024", "note": "Adaptive progressive SGD preserved"},
    "vit:supcon_stage1": {"b": 32, "a": 4, "B": 128, "note": "8 classes x 4 samples preserved"},
    "vit:linear_probe": {"b": "64-128", "a": "2-1", "B": 128, "note": "Choose smaller within 5% on NVMe"},
    "hiera:mae_pretrain": {"b": 128, "a": 1, "B": 128, "note": "Re-verify max-area buckets post-BUG-025"},
    "hiera:finetune": {"b": 64, "a": 2, "B": 128, "note": "Re-verify max-area buckets post-BUG-025"},
    "convnextv2:fcmae_pretrain": {"b": 16, "a": 8, "B": 128, "note": "Avoids 256x384 WDDM spillover"},
    "convnextv2:finetune": {"b": 16, "a": 8, "B": 128, "note": "Matches pretrain shared runtime keys"},
    "siglip2:finetune": {"b": 32, "a": 1, "B": 32, "note": "Exact B=32 preserved"},
    "dinov3:ssl": {"b": 16, "a": 2, "B": 32, "note": "Explicitly compare b=4 vs b=16 (KoLeo); k-NN early stopping"},
    "dinov3:gram": {"b": 16, "a": 2, "B": 32, "note": "Explicitly compare b=4 vs b=16 (KoLeo); k-NN early stopping"},
    "dinov3:linear_probe": {"b": 16, "a": 1, "B": 16, "note": "No accumulation in current linear loop"},
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    text = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(text))


def build_queue(*, repeat: int = 1, budget_finalized: bool = False, launch_authorized: bool = False) -> dict[str, Any]:
    reg = load_registry()
    exps = reg["experiments"]
    queue: list[dict[str, Any]] = []
    pos = 1
    for arch in APPROVED_QUEUE_ORDER:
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
                    "--data C:/OSR-Training/study/dataset.json "
                    "--receipt C:/OSR-Training/v1.3-c0/dataset-receipt.json "
                    "--bucket-bank <FROZEN_BUCKET_BANK_JSON> "
                    "--noise-atlas <E5_NOISE_ATLAS_MANIFEST_JSON> "
                    "--resource-report <APPROVED_FINAL_NVME_CALIBRATION_JSON> "
                    "--approval-map <PRODUCTION_APPROVAL_MAP_JSON> "
                    "--run-dir C:/OSR-Training/runs --device cuda:0 --execute"
                ),
            })
            pos += 1
    if len(queue) != 30:
        raise ValueError(f"Expected 30 primary runs, got {len(queue)}")
    return {
        "schema": 2,
        "queue_policy": "sequential_single_gpu_one_pipeline_at_a_time_restartable",
        "approved_architecture_order": list(APPROVED_QUEUE_ORDER),
        "total_primary_runs": len(queue),
        "master_seed": 42,
        "initial_repeats": 1,
        "selection_condition": "foreground",
        "osr_evaluation_detectors": reg["osr_methods"],
        "q8_production_budget_finalized": bool(budget_finalized),
        "launch_authorized": bool(launch_authorized),
        "provisional_calibration_candidates": PROVISIONAL_CALIBRATION_CANDIDATES,
        "runs": queue,
    }


def validate_launch_gate(args) -> dict[str, Any]:
    """Fail-closed validation requiring explicit researcher budget & stage approvals."""
    if not args.budget_approval or not Path(args.budget_approval).is_file():
        raise PermissionError(
            "Production queue launch is BLOCKED: missing --budget-approval JSON proving measured NVMe pilot budgets are approved."
        )
    budget = json.loads(Path(args.budget_approval).read_text(encoding="utf-8"))
    if budget.get("approved") is not True or budget.get("q8_production_budget_finalized") is not True:
        raise PermissionError(
            "Production queue launch is BLOCKED: budget approval lacks approved=true and q8_production_budget_finalized=true."
        )
    missing = [
        name for name in ("data", "receipt", "bucket_bank", "noise_atlas", "resource_report", "approval_map", "run_dir")
        if getattr(args, name) is None or (name != "run_dir" and not Path(getattr(args, name)).is_file())
    ]
    if missing:
        raise PermissionError(f"Production queue launch is BLOCKED: missing required artifact(s): {missing}")
    return {"budget_approval_sha256": _sha256(Path(args.budget_approval))}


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
        exp_sha = state_entry.get("final_checkpoint_sha256")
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
    runner = runner or (lambda cmd: subprocess.run(cmd, check=False).returncode)
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_writer(state_path.with_suffix(".lock")):
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("approved_architecture_order") != queue_spec["approved_architecture_order"]:
                raise ValueError("Existing queue_state.json order disagrees with approved queue order")
        else:
            state = {
                "schema": 2,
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
            rc = int(runner(cmd))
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
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--budget-approval", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--bucket-bank", type=Path, default=None)
    parser.add_argument("--noise-atlas", type=Path, default=None)
    parser.add_argument("--resource-report", type=Path, default=None)
    parser.add_argument("--approval-map", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=Path("C:/OSR-Training/runs"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    if args.launch:
        gate = validate_launch_gate(args)
        queue_spec = build_queue(repeat=1, budget_finalized=True, launch_authorized=True)
        queue_spec["budget_approval_sha256"] = gate["budget_approval_sha256"]

        def _build_cmd(item: dict[str, Any]) -> list[str]:
            return [
                sys.executable, "-B", str(ROOT / "scripts" / "run_study.py"),
                "--experiment", item["experiment_id"],
                "--repeat", str(item["repeat"]),
                "--data", str(args.data),
                "--receipt", str(args.receipt),
                "--bucket-bank", str(args.bucket_bank),
                "--noise-atlas", str(args.noise_atlas),
                "--resource-report", str(args.resource_report),
                "--approval-map", str(args.approval_map),
                "--run-dir", str(args.run_dir),
                "--device", str(args.device),
                "--execute",
            ]

        result = execute_queue(queue_spec, state_path=args.state, run_dir=args.run_dir, command_builder=_build_cmd, dry_run=args.dry_run)
        print(json.dumps({"status": result["status"], "executed": len(result["executed"]), "skipped": len(result["skipped"])}, indent=2))
        return 0 if result["status"] in {"complete", "dry_run"} else 1

    data = build_queue(repeat=1)
    text = json.dumps(data, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
