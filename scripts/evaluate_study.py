"""Common evaluation and full 10-step automatic OSR lifecycle across all 6 architectures.

Covers:
- 6 finalized architectures x 5 conditions (E1-E5) = 30 trained checkpoints.
- 2 common label-independent test views (original, foreground) per checkpoint
  = 10 primary model-by-view combinations per architecture, 60 across the full study.
- Unconditional --bucket-bank binding for ALL five conditions (E1-E5) so test-view
  preprocessing, object geometry, and bucket routing never vary with training condition.
- Resolved production recipe loaded strictly from final-model-registry.json (never silently
  falling back to a historical pilot recipe).
- Complete automatic OSR lifecycle (--execute-all):
    1. Verify final trained checkpoint and provenance.
    2. Export known_train representations (calibration reference view).
    3. Export known_validation representations (calibration reference view).
    4. Export held-out known_test and unknown_test representations for both common views.
    5. Export and verify classifier.zip parameter sidecar for applicable detectors (COSTARR).
    6. Fit all 8 finalized OSR detectors (S01-S08) reusing the single known_train shard
       (+ COSTARR verify-detector).
    7. Calibrate all 8 detectors strictly on known_validation (zero test leakage).
    8. Evaluate all 8 detectors on both common test views (+ primary arch evaluations).
    9. Run approved diagnostics (oracle noise strictly gated and excluded from primary).
   10. Aggregate experiment-level, architecture-level, and study-level reports.
- Verified artifact reuse: sibling .provenance.json + SHA-256 checks fail closed on
  missing/mismatched/tampered provenance instead of trusting file existence alone.
- Inference-only SIGLIP2-PRETRAINED listed separately (never counted in the 60 primary cells).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for path in (str(SCRIPTS), str(SRC)):
    if path in sys.path:
        sys.path.remove(path)
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))

from evaluate_resnet50_study import COMMON_TEST_VIEWS, PRIMARY_DIAGNOSTICS, REPORTED_METRICS
from experiments.study_registry import ARCHITECTURES, CONDITIONS, INFERENCE_ONLY_REFERENCES, plan_study
from osr.config import DEFAULT_CONFIG as OSR_DEFAULT_CONFIG, METHODS as OSR_METHODS, load_config as load_osr_config
from osr.serialization import read_package
from run_study import experiment_root_dir, inspect_experiment_completion, load_registered_recipe
from standard_vit.config import read_json
from standard_vit.repro import digest, json_digest, write_json

VLM_EXTRA_SCORES = ("max_image_text_cosine", "max_sigmoid", "mcm", "msp")
ORACLE_DIAGNOSTIC_ID = "DIAGNOSTIC_ORACLE_KNOWN_NOISE"


def _calibration_reference_view(entry: dict[str, Any], selection_condition: str) -> str:
    """Resolve each checkpoint's approved calibration/feature-fit view matching osr.artifacts."""
    arch = entry["architecture"]
    cond = entry["condition"]
    if arch == "resnet50":
        return selection_condition
    if cond == "E1":
        return "original"
    if cond == "E4":
        return "foreground"
    # E2, E3, E5 use the study's shared label-independent selection_condition (never E5 noise).
    return selection_condition


def _provenance_sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".provenance.json")


def _write_artifact_provenance(artifact_path: Path, expected_meta: dict[str, Any]) -> Path:
    sidecar = _provenance_sidecar(artifact_path)
    write_json(sidecar, {
        "schema": 1,
        "artifact_path": str(artifact_path.resolve()),
        "artifact_sha256": digest(artifact_path),
        "provenance": expected_meta,
    })
    return sidecar


def check_reusable_artifact(artifact_path: Path, expected_meta: dict[str, Any]) -> str:
    """Return 'missing', 'verified_reuse', or raise ValueError on stale/tampered artifacts."""
    if not artifact_path.exists():
        return "missing"
    sidecar = _provenance_sidecar(artifact_path)
    if not sidecar.is_file():
        raise ValueError(
            f"Existing artifact lacks provenance sidecar (refusing blind reuse): {artifact_path}"
        )
    rec = read_json(sidecar)
    if not isinstance(rec, dict) or rec.get("schema") != 1:
        raise ValueError(f"Malformed artifact provenance sidecar: {sidecar}")
    actual_sha = digest(artifact_path)
    if rec.get("artifact_sha256") != actual_sha:
        raise ValueError(
            f"Existing artifact bytes changed since provenance was recorded: {artifact_path}"
        )
    if rec.get("provenance") != expected_meta:
        raise ValueError(
            f"Existing artifact provenance disagrees with current checkpoint/config/cohort/view: {artifact_path}"
        )
    return "verified_reuse"


def _resolve_osr_approval(
    approval_map: dict[str, Any],
    approval_map_path: Path | None,
    keys: list[str],
) -> tuple[dict[str, str] | None, str]:
    for key in keys:
        item = approval_map.get(key)
        if isinstance(item, dict) and item.get("path") and item.get("sha256"):
            p = Path(item["path"])
            if not p.is_absolute() and approval_map_path is not None:
                p = (approval_map_path.parent / p).resolve()
            return {"path": str(p), "sha256": str(item["sha256"])}, key
    return None, keys[0]


def _feature_command(
    entry: dict[str, Any], *, python_exe: str, data_arg: str, receipt_arg: str, run_root: Path,
    view: str, partition: str, weights_pkg: Path, pq_out: Path, bank_arg: str, cfg_arg: str,
    device: str, cache_dir_arg: str | None = None,
) -> list[str]:
    """Generate CLI-compatible feature export command with unconditional common --bucket-bank."""
    arch = entry["architecture"]
    exp_id = entry["experiment_id"]
    repeat = int(entry["repeat"])
    trial = repeat - 1
    exp_dir = experiment_root_dir(entry, run_root)
    # ALWAYS pass --bucket-bank across E1-E5 so common evaluation views share identical preprocessing.
    bank_flags = ["--bucket-bank", bank_arg]
    if arch == "resnet50":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "resnet50.py"), "features",
            "--profile", exp_id, "--repeat", str(repeat), "--condition", view,
            "--partition", partition, "--config", cfg_arg, "--data", data_arg,
            *bank_flags, "--run-dir", str(run_root / "resnet50"),
            "--device", device, "--classifier-parameters", str(weights_pkg), "--output", str(pq_out),
        ]
    if arch in {"vit", "hiera"}:
        return [
            python_exe, "-B", str(ROOT / entry["runner_cli"]), "features",
            "--data", data_arg, "--receipt", receipt_arg, "--profile", exp_id,
            "--trial", str(trial), "--run-root", str(run_root), "--device", device,
            "--condition", view, "--partition", partition,
            "--classifier-parameters", str(weights_pkg), "--output", str(pq_out), *bank_flags,
        ]
    if arch == "dinov3":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "dinov3.py"), "features",
            "--profile", exp_id, "--data", data_arg, "--run-dir", str(exp_dir),
            "--config", cfg_arg, "--device", device, "--source-stage", "gram",
            "--test-condition", view, "--partition", partition,
            "--classifier-parameters", str(weights_pkg), "--output", str(pq_out), *bank_flags,
        ]
    if arch == "convnextv2":
        return [
            python_exe, "-B", str(ROOT / "scripts" / "convnextv2.py"), "features",
            "--profile", exp_id, "--data", data_arg,
            "--run-dir", str(run_root / "convnextv2" / f"repeat-{repeat}"),
            "--config", cfg_arg, "--device", device, "--stage", "finetune",
            "--condition", view, "--partition", partition,
            "--classifier-parameters", str(weights_pkg), "--output", str(pq_out), *bank_flags,
        ]
    if arch == "siglip2":
        cache_flags = ["--cache-dir", cache_dir_arg] if cache_dir_arg else []
        return [
            python_exe, "-B", str(ROOT / "scripts" / "siglip2.py"), "features",
            "--config", cfg_arg, *cache_flags, "--profile", exp_id, "--repeat", str(repeat),
            "--data", data_arg, "--run-dir", str(run_root / "siglip2"),
            "--device", device, "--condition", view, "--partition", partition,
            "--representation", "pooled", "--classifier-parameters", str(weights_pkg),
            "--output", str(pq_out), *bank_flags,
        ]
    raise ValueError(f"Unsupported architecture: {arch!r}")


def _evaluate_command(
    entry: dict[str, Any], *, python_exe: str, data_arg: str, receipt_arg: str, run_root: Path,
    view: str, exp_out: Path, stem: Path, bank_arg: str, cfg_arg: str, device: str,
    cache_dir_arg: str | None = None,
) -> tuple[list[str], Path]:
    """Generate CLI-compatible primary evaluation command and return (command, actual_output_json)."""
    arch = entry["architecture"]
    exp_id = entry["experiment_id"]
    repeat = int(entry["repeat"])
    trial = repeat - 1
    exp_dir = experiment_root_dir(entry, run_root)
    # ALWAYS pass --bucket-bank across E1-E5 so common evaluation views share identical preprocessing.
    bank_flags = ["--bucket-bank", bank_arg]
    if arch == "resnet50":
        return (
            [
                python_exe, "-B", str(ROOT / "scripts" / "resnet50.py"), "evaluate",
                "--profile", exp_id, "--repeat", str(repeat), "--condition", view,
                "--config", cfg_arg, "--data", data_arg, *bank_flags,
                "--run-dir", str(run_root / "resnet50"), "--device", device,
                "--output", f"{stem}.json", "--artifacts", f"{stem}.parquet",
            ],
            Path(f"{stem}.json"),
        )
    if arch in {"vit", "hiera"}:
        # vit_supcon.py & hiera_mae.py expect --output to be a DIRECTORY and emit:
        #   <output>/<profile>/trial-<trial:03>/<view>/evaluation.json
        arch_eval_dir = exp_out / "arch-eval"
        actual_json = arch_eval_dir / exp_id / f"trial-{trial:03}" / view / "evaluation.json"
        return (
            [
                python_exe, "-B", str(ROOT / entry["runner_cli"]), "evaluate",
                "--data", data_arg, "--receipt", receipt_arg, "--profile", exp_id,
                "--trial", str(trial), "--run-root", str(run_root), "--device", device,
                "--test-condition", view, "--output", str(arch_eval_dir), "--semantic", *bank_flags,
            ],
            actual_json,
        )
    if arch == "dinov3":
        return (
            [
                python_exe, "-B", str(ROOT / "scripts" / "dinov3.py"), "evaluate",
                "--profile", exp_id, "--data", data_arg, "--run-dir", str(exp_dir),
                "--config", cfg_arg, "--device", device, "--source-stage", "gram",
                "--test-condition", view, "--output", f"{stem}.json", *bank_flags,
            ],
            Path(f"{stem}.json"),
        )
    if arch == "convnextv2":
        return (
            [
                python_exe, "-B", str(ROOT / "scripts" / "convnextv2.py"), "evaluate",
                "--profile", exp_id, "--data", data_arg,
                "--run-dir", str(run_root / "convnextv2" / f"repeat-{repeat}"),
                "--config", cfg_arg, "--device", device, "--condition", view,
                "--output", f"{stem}.json", "--artifacts", f"{stem}.parquet", *bank_flags,
            ],
            Path(f"{stem}.json"),
        )
    if arch == "siglip2":
        cache_flags = ["--cache-dir", cache_dir_arg] if cache_dir_arg else []
        return (
            [
                python_exe, "-B", str(ROOT / "scripts" / "siglip2.py"), "evaluate",
                "--config", cfg_arg, *cache_flags, "--profile", exp_id, "--repeat", str(repeat),
                "--data", data_arg, "--run-dir", str(run_root / "siglip2"),
                "--device", device, "--condition", view,
                "--output", f"{stem}.json", "--artifacts", f"{stem}.parquet", *bank_flags,
            ],
            Path(f"{stem}.json"),
        )
    raise ValueError(f"Unsupported architecture: {arch!r}")


def _osr_command(
    action: str,
    *,
    python_exe: str,
    osr_config_path: Path,
    data_arg: str,
    receipt_arg: str,
    approval_arg: str,
    approval_sha: str,
    rec_approval_arg: str | None,
    checkpoint_arg: str,
    features: list[str],
    view: str,
    method: str,
    output: Path,
    detector: Path | None = None,
    calibration: Path | None = None,
    verification: Path | None = None,
    classifier_params: Path | None = None,
    workspace: Path | None = None,
) -> list[str]:
    cmd = [
        python_exe, "-B", str(ROOT / "scripts" / "osr.py"), "--config", str(osr_config_path), action,
        "--data", data_arg, "--receipt", receipt_arg,
        "--approval", approval_arg, "--approval-sha256", approval_sha,
        "--checkpoint", checkpoint_arg,
        "--features", *features, "--view", view,
        "--method", method, "--output", str(output),
    ]
    if rec_approval_arg:
        cmd.extend(["--recognition-approval", rec_approval_arg])
    if detector is not None:
        cmd.extend(["--detector", str(detector)])
    if calibration is not None:
        cmd.extend(["--calibration", str(calibration)])
    if verification is not None:
        cmd.extend(["--verification", str(verification)])
    if classifier_params is not None:
        cmd.extend(["--classifier-parameters", str(classifier_params)])
    if workspace is not None:
        cmd.extend(["--workspace", str(workspace)])
    return cmd


def _resolve_recipe_for_entry(
    entry: dict[str, Any],
    *,
    run_dir: Path | None,
    explicit_config: Path | None,
    recipe_map: dict[str, Any],
    recipe_map_path: Path | None,
    allow_plan_template_fallback: bool,
) -> tuple[str, str | None, str]:
    """Resolve authoritative recipe path/sha (never silently substitute pilot during execution)."""
    exp_id = entry["experiment_id"]
    selected_cfg = explicit_config
    if selected_cfg is None and exp_id in recipe_map:
        raw = Path(recipe_map[exp_id])
        selected_cfg = (recipe_map_path.parent / raw).resolve() if (not raw.is_absolute() and recipe_map_path) else raw
    if run_dir is not None and run_dir.exists():
        reg_path = experiment_root_dir(entry, run_dir) / "final-model-registry.json"
        if reg_path.is_file() or selected_cfg is not None:
            resolved, _cfg, sha, _reg = load_registered_recipe(entry, run_dir, explicit_config=selected_cfg)
            return str(resolved), sha, "final_model_registry" if reg_path.is_file() else "explicit_config"
    if selected_cfg is not None:
        resolved = Path(selected_cfg).resolve()
        return str(resolved), (digest(resolved) if resolved.is_file() else None), "explicit_config"
    if allow_plan_template_fallback:
        return str(ROOT / entry["recipe_path"]), None, "plan_reference_only_unverified"
    raise FileNotFoundError(
        f"Missing final-model-registry.json for {exp_id}; pass --config or --recipe-map "
        "rather than silently falling back to a historical pilot recipe"
    )


def build_common_evaluation_plan(
    *,
    architecture: str | None = None,
    condition: str | None = None,
    experiment: str | None = None,
    repeat: int = 1,
    run_dir: Path | None = None,
    output_dir: Path | None = None,
    data_path: Path | None = None,
    receipt_path: Path | None = None,
    bucket_bank_path: Path | None = None,
    osr_config_path: Path = OSR_DEFAULT_CONFIG,
    osr_approval_map_path: Path | None = None,
    recognition_approval_map_path: Path | None = None,
    recipe_map_path: Path | None = None,
    explicit_config: Path | None = None,
    cache_dir: Path | None = None,
    probes_path: Path | None = None,
    allow_oracle_diagnostic: bool = False,
    device: str = "cuda:0",
    python_exe: str = sys.executable,
    strict_recipes: bool = False,
) -> dict[str, Any]:
    """Build the 60-cell (or filtered) common evaluation + full OSR lifecycle plan."""
    study_plan = plan_study(architecture=architecture, experiment=experiment, condition=condition, repeat=repeat)
    selection_cond = "<STUDY_SELECTION_CONDITION>"
    dataset_sha: str | None = None
    semantic_binding = None
    if data_path is not None and data_path.is_file():
        spec = read_json(data_path)
        if isinstance(spec, dict) and spec.get("selection_condition") in COMMON_TEST_VIEWS:
            selection_cond = str(spec["selection_condition"])
        dataset_sha = digest(data_path)
        if spec.get("class_split"):
            from osr.semantic import MANIFEST_SHA256, PROTOCOL, approved_manifest

            split = data_path.parent / spec["class_split"]
            approved_manifest(split)
            semantic_binding = {"name": PROTOCOL, "manifest_sha256": MANIFEST_SHA256,
                                "study_split_sha256": digest(split), "master_seed": 42}

    osr_cfg = load_osr_config(osr_config_path)
    osr_cfg_sha = json_digest(osr_cfg)
    bank_sha = digest(bucket_bank_path) if (bucket_bank_path and bucket_bank_path.is_file()) else None
    osr_apprs = read_json(osr_approval_map_path) if (osr_approval_map_path and osr_approval_map_path.is_file()) else {}
    rec_apprs = read_json(recognition_approval_map_path) if (recognition_approval_map_path and recognition_approval_map_path.is_file()) else {}
    recipe_map = read_json(recipe_map_path) if (recipe_map_path and recipe_map_path.is_file()) else {}

    run_root = Path(run_dir) if run_dir else Path("<RUN_ROOT>")
    out_root = Path(output_dir) if output_dir else Path("<EVAL_OUTPUT_DIR>")
    data_arg = str(data_path) if data_path else "<STUDY_DATASET_JSON>"
    receipt_arg = str(receipt_path) if receipt_path else "<DATASET_RECEIPT_JSON>"
    bank_arg = str(bucket_bank_path) if bucket_bank_path else "<FROZEN_BUCKET_BANK_JSON>"
    cache_arg = str(cache_dir) if cache_dir else None

    checkpoints = []
    primary_cells = []
    feature_exports = []
    osr_pipeline = []
    secondary_ovr_pipeline = []
    semantic_analyses = []
    diagnostics = []

    for entry in study_plan["runs"]:
        exp_id = entry["experiment_id"]
        arch = entry["architecture"]
        cfg_arg, cfg_sha, cfg_source = _resolve_recipe_for_entry(
            entry,
            run_dir=Path(run_dir) if run_dir is not None else None,
            explicit_config=explicit_config,
            recipe_map=recipe_map,
            recipe_map_path=recipe_map_path,
            allow_plan_template_fallback=not strict_recipes,
        )
        cal_ref_view = _calibration_reference_view(entry, selection_cond)
        exp_out = out_root / f"repeat-{repeat}" / arch / exp_id
        weights_pkg = exp_out / "classifier.zip"
        exp_dir = experiment_root_dir(entry, run_root)

        cfg_path_for_inspect = Path(cfg_arg) if Path(cfg_arg).is_file() else None
        status = (
            inspect_experiment_completion(entry, Path(run_dir), config_path=cfg_path_for_inspect)
            if run_dir is not None and Path(run_dir).exists()
            else {"action": "pending_run", "completed_verified": False}
        )
        ckpt_arg = status.get("final_checkpoint") or f"<FINAL_CHECKPOINT_{exp_id}>"
        ckpt_sha = status.get("best_sha256") or status.get("latest_sha256")
        rec_appr_entry, _ = _resolve_osr_approval(
            rec_apprs, recognition_approval_map_path, [exp_id, f"train:{exp_id}"]
        )
        rec_appr_arg = rec_appr_entry["path"] if rec_appr_entry else f"<RECOGNITION_APPROVAL_{exp_id}_JSON>"

        checkpoints.append({
            "experiment_id": exp_id,
            "architecture": arch,
            "condition": entry["condition"],
            "checkpoint_dir": str(exp_dir),
            "checkpoint_path": ckpt_arg,
            "checkpoint_sha256": ckpt_sha,
            "recipe_path": cfg_arg,
            "recipe_sha256": cfg_sha,
            "recipe_source": cfg_source,
            "checkpoint_status": status,
            "reuses_existing_checkpoint": True,
            "retrains_backbone": False,
            "selection_condition": selection_cond,
            "calibration_reference_view": cal_ref_view,
            "common_test_bucket_bank_bound": True,
            "e5_training_noise_excluded_from_fit_and_calibration": True,
            "classifier_parameters": str(weights_pkg),
            "experiment_report": str(exp_out / "experiment-report.json"),
        })

        for view in COMMON_TEST_VIEWS:
            stem = exp_out / f"eval-{view}"
            cmd, actual_json = _evaluate_command(
                entry, python_exe=python_exe, data_arg=data_arg, receipt_arg=receipt_arg,
                run_root=run_root, view=view, exp_out=exp_out, stem=stem, bank_arg=bank_arg,
                cfg_arg=cfg_arg, device=device, cache_dir_arg=cache_arg,
            )
            primary_cells.append({
                "experiment_id": exp_id,
                "architecture": arch,
                "condition": entry["condition"],
                "test_view": view,
                "calibration_reference_view": cal_ref_view,
                "bucket_bank_required_unconditionally": True,
                "output_json": str(actual_json),
                "recipe_path": cfg_arg,
                "recipe_sha256": cfg_sha,
                "checkpoint_sha256": ckpt_sha,
                "dataset_sha256": dataset_sha,
                "bucket_bank_sha256": bank_sha,
                "command": cmd,
            })

        slices = (
            (cal_ref_view, "known_train", "detector_fit"),
            (cal_ref_view, "known_validation", "detector_calibration"),
            ("original", "known_test", "held_out_eval_original"),
            ("original", "unknown_test", "held_out_eval_original"),
            ("foreground", "known_test", "held_out_eval_foreground"),
            ("foreground", "unknown_test", "held_out_eval_foreground"),
        )
        slice_paths: dict[tuple[str, str], Path] = {}
        for view, partition, role in slices:
            pq_out = exp_out / "features" / f"{view}-{partition}.parquet"
            slice_paths[(view, partition)] = pq_out
            feature_exports.append({
                "experiment_id": exp_id,
                "architecture": arch,
                "role": role,
                "view": view,
                "partition": partition,
                "bucket_bank_required_unconditionally": True,
                "classifier_parameters": str(weights_pkg),
                "output_parquet": str(pq_out),
                "recipe_sha256": cfg_sha,
                "checkpoint_sha256": ckpt_sha,
                "dataset_sha256": dataset_sha,
                "bucket_bank_sha256": bank_sha,
                "reused_across_detectors": list(OSR_METHODS),
                "command": _feature_command(
                    entry, python_exe=python_exe, data_arg=data_arg, receipt_arg=receipt_arg,
                    run_root=run_root, view=view, partition=partition, weights_pkg=weights_pkg,
                    pq_out=pq_out, bank_arg=bank_arg, cfg_arg=cfg_arg, device=device,
                    cache_dir_arg=cache_arg,
                ),
            })

        osr_dir = exp_out / "osr"
        fit_pq = slice_paths[(cal_ref_view, "known_train")]
        val_pq = slice_paths[(cal_ref_view, "known_validation")]
        for method in OSR_METHODS:
            det_path = osr_dir / f"{method}.zip"
            cal_path = osr_dir / f"{method}-calibration.json"
            ver_path = (osr_dir / "costarr-verification.json") if method == "costarr" else None
            ws_path = (osr_dir / "gmm-workspace") if method == "gmm" else None

            fit_appr, fit_key = _resolve_osr_approval(osr_apprs, osr_approval_map_path, [f"{exp_id}:fit:{method}"])
            cal_appr, cal_key = _resolve_osr_approval(osr_apprs, osr_approval_map_path, [f"{exp_id}:calibrate:{method}"])
            ver_appr, ver_key = _resolve_osr_approval(osr_apprs, osr_approval_map_path, [f"{exp_id}:verify:{method}"])

            eval_outputs: dict[str, dict[str, Any]] = {}
            for view in COMMON_TEST_VIEWS:
                ev_appr, ev_key = _resolve_osr_approval(osr_apprs, osr_approval_map_path, [f"{exp_id}:evaluate:{method}:{view}"])
                ev_out = osr_dir / f"{method}-{view}.json"
                eval_outputs[view] = {
                    "output_json": str(ev_out),
                    "approval_key": ev_key,
                    "command": _osr_command(
                        "evaluate", python_exe=python_exe, osr_config_path=osr_config_path,
                        data_arg=data_arg, receipt_arg=receipt_arg,
                        approval_arg=(ev_appr["path"] if ev_appr else f"<APPROVAL_{ev_key}>"),
                        approval_sha=(ev_appr["sha256"] if ev_appr else f"<SHA256_{ev_key}>"),
                        rec_approval_arg=rec_appr_arg, checkpoint_arg=ckpt_arg,
                        features=[str(slice_paths[(view, "known_test")]), str(slice_paths[(view, "unknown_test")])],
                        view=view, method=method, output=ev_out, detector=det_path,
                        calibration=cal_path, verification=ver_path,
                    ),
                }

            osr_pipeline.append({
                "experiment_id": exp_id,
                "architecture": arch,
                "method": method,
                "osr_config_sha256": osr_cfg_sha,
                "fit_partition": "known_train",
                "fit_view": cal_ref_view,
                "calibration_partition": "known_validation",
                "calibration_view": cal_ref_view,
                "unknown_test_used_for_fit_or_calibration": False,
                "reuses_exported_features": True,
                "detector_path": str(det_path),
                "calibration_path": str(cal_path),
                "verification_path": str(ver_path) if ver_path else None,
                "fit_features": str(fit_pq),
                "calibration_features": str(val_pq),
                "fit_approval_key": fit_key,
                "fit_command": _osr_command(
                    "fit", python_exe=python_exe, osr_config_path=osr_config_path,
                    data_arg=data_arg, receipt_arg=receipt_arg,
                    approval_arg=(fit_appr["path"] if fit_appr else f"<APPROVAL_{fit_key}>"),
                    approval_sha=(fit_appr["sha256"] if fit_appr else f"<SHA256_{fit_key}>"),
                    rec_approval_arg=rec_appr_arg, checkpoint_arg=ckpt_arg,
                    features=[str(fit_pq)], view=cal_ref_view, method=method, output=det_path,
                    classifier_params=(weights_pkg if method == "costarr" else None),
                    workspace=ws_path,
                ),
                "verify_approval_key": ver_key if method == "costarr" else None,
                "verify_command": (
                    _osr_command(
                        "verify-detector", python_exe=python_exe, osr_config_path=osr_config_path,
                        data_arg=data_arg, receipt_arg=receipt_arg,
                        approval_arg=(ver_appr["path"] if ver_appr else f"<APPROVAL_{ver_key}>"),
                        approval_sha=(ver_appr["sha256"] if ver_appr else f"<SHA256_{ver_key}>"),
                        rec_approval_arg=rec_appr_arg, checkpoint_arg=ckpt_arg,
                        features=[str(fit_pq)], view=cal_ref_view, method=method, output=ver_path,
                        detector=det_path, classifier_params=weights_pkg,
                    )
                    if method == "costarr" and ver_path is not None else None
                ),
                "calibrate_approval_key": cal_key,
                "calibrate_command": _osr_command(
                    "calibrate", python_exe=python_exe, osr_config_path=osr_config_path,
                    data_arg=data_arg, receipt_arg=receipt_arg,
                    approval_arg=(cal_appr["path"] if cal_appr else f"<APPROVAL_{cal_key}>"),
                    approval_sha=(cal_appr["sha256"] if cal_appr else f"<SHA256_{cal_key}>"),
                    rec_approval_arg=rec_appr_arg, checkpoint_arg=ckpt_arg,
                    features=[str(val_pq)], view=cal_ref_view, method=method, output=cal_path,
                    detector=det_path,
                ),
                "evaluations": eval_outputs,
            })

        # Secondary frozen-feature One-vs-Rest evaluator (NEVER counted in 660 primary combinations).
        ovr_out = exp_out / "secondary" / "ovr"
        ovr_head = ovr_out / "ovr-head.zip"
        ovr_cal = ovr_out / "ovr-calibration.json"
        ovr_fit_appr, ovr_fit_key = _resolve_osr_approval(
            osr_apprs, osr_approval_map_path, [f"{exp_id}:fit:secondary_ovr"]
        )
        ovr_fit_cmd = [
            python_exe, "-B", str(ROOT / "scripts" / "osr.py"), "--config", str(osr_config_path), "fit-ovr",
            "--data", data_arg, "--receipt", receipt_arg,
            "--approval", (ovr_fit_appr["path"] if ovr_fit_appr else f"<APPROVAL_{ovr_fit_key}>"),
            "--approval-sha256", (ovr_fit_appr["sha256"] if ovr_fit_appr else f"<SHA256_{ovr_fit_key}>"),
            "--checkpoint", ckpt_arg,
            "--train-features", str(fit_pq),
            "--val-features", str(val_pq),
            "--view", cal_ref_view,
            "--head-output", str(ovr_head),
            "--calibration-output", str(ovr_cal),
        ]
        if rec_appr_arg:
            ovr_fit_cmd.extend(["--recognition-approval", rec_appr_arg])
        ovr_eval_entries: dict[str, dict[str, Any]] = {}
        for view in COMMON_TEST_VIEWS:
            ovr_ev_appr, ovr_ev_key = _resolve_osr_approval(
                osr_apprs, osr_approval_map_path, [f"{exp_id}:evaluate:secondary_ovr:{view}"]
            )
            ovr_ev_out = ovr_out / f"ovr-{view}.json"
            ovr_ev_cmd = [
                python_exe, "-B", str(ROOT / "scripts" / "osr.py"), "--config", str(osr_config_path), "evaluate-ovr",
                "--data", data_arg, "--receipt", receipt_arg,
                "--approval", (ovr_ev_appr["path"] if ovr_ev_appr else f"<APPROVAL_{ovr_ev_key}>"),
                "--approval-sha256", (ovr_ev_appr["sha256"] if ovr_ev_appr else f"<SHA256_{ovr_ev_key}>"),
                "--checkpoint", ckpt_arg,
                "--features", str(slice_paths[(view, "known_test")]), str(slice_paths[(view, "unknown_test")]),
                "--view", view,
                "--head", str(ovr_head),
                "--calibration", str(ovr_cal),
                "--output", str(ovr_ev_out),
            ]
            if rec_appr_arg:
                ovr_ev_cmd.extend(["--recognition-approval", rec_appr_arg])
            ovr_eval_entries[view] = {
                "output_json": str(ovr_ev_out),
                "approval_key": ovr_ev_key,
                "command": ovr_ev_cmd,
            }
        secondary_ovr_pipeline.append({
            "experiment_id": exp_id,
            "architecture": arch,
            "evaluator_role": "secondary_frozen_feature_ovr",
            "counted_in_primary_660": False,
            "retrains_backbone": False,
            "osr_config_sha256": osr_cfg_sha,
            "fit_view": cal_ref_view,
            "train_features": str(fit_pq),
            "val_features": str(val_pq),
            "head_path": str(ovr_head),
            "calibration_path": str(ovr_cal),
            "fit_approval_key": ovr_fit_key,
            "fit_command": ovr_fit_cmd,
            "test_features": {
                view: [str(slice_paths[(view, "known_test")]), str(slice_paths[(view, "unknown_test")])]
                for view in COMMON_TEST_VIEWS
            },
            "siglip2_native_sigmoid_distinct": (arch == "siglip2"),
            "evaluations": ovr_eval_entries,
            "outputs": {view: info["output_json"] for view, info in ovr_eval_entries.items()},
        })

        # Comprehensive semantic representation analysis (retrieval, geometry, rank, unknown sep, PCA+UMAP).
        sem_out = exp_out / "semantic"
        sem_json = sem_out / "semantic-analysis.json"
        sem_plots = sem_out / "plots"
        sem_cmd = [
            python_exe, "-B", str(ROOT / "scripts" / "semantic_analysis.py"),
            "--reference", str(fit_pq),
            "--original", str(slice_paths[("original", "known_test")]), str(slice_paths[("original", "unknown_test")]),
            "--foreground", str(slice_paths[("foreground", "known_test")]), str(slice_paths[("foreground", "unknown_test")]),
            "--projection", "both",
            "--plot-dir", str(sem_plots),
            "--output", str(sem_json),
        ]
        semantic_analyses.append({
            "experiment_id": exp_id,
            "architecture": arch,
            "counted_in_primary_660": False,
            "reference_features": str(fit_pq),
            "test_features": {
                view: {
                    "known_test": str(slice_paths[(view, "known_test")]),
                    "unknown_test": str(slice_paths[(view, "unknown_test")]),
                }
                for view in COMMON_TEST_VIEWS
            },
            "metrics_included": [
                "hit_at_1_5_10", "precision_at_1_5_10", "macro_retrieval", "knn_majority_vote",
                "feature_geometry_and_silhouette", "effective_rank_and_diversity",
                "adjacent_unknown_separability", "pca_and_umap_projections",
            ],
            "output_json": str(sem_json),
            "plot_dir": str(sem_plots),
            "command": sem_cmd,
        })

        mls_cal_path = osr_dir / "mls-calibration.json"
        overlay_dir = exp_out / "diagnostics" / "overlays"
        diag_cmd: list[str] | None = None
        if probes_path is not None and arch == "siglip2":
            cache_flags = ["--cache-dir", cache_arg] if cache_arg else []
            diag_cmd = [
                python_exe, "-B", str(ROOT / "scripts" / "siglip2.py"), "diagnostics",
                "--config", cfg_arg, *cache_flags, "--profile", exp_id, "--repeat", str(repeat),
                "--data", data_arg, "--run-dir", str(run_root / "siglip2"),
                "--device", device, "--bucket-bank", bank_arg, "--probes", str(probes_path),
                "--attribution", "--overlay-dir", str(overlay_dir),
                "--osr-calibration", str(mls_cal_path),
                "--output", str(exp_out / "diagnostics" / "probes.json"),
            ]
        elif probes_path is not None:
            diag_cmd, diag_output = _evaluate_command(
                entry, python_exe=python_exe, data_arg=data_arg, receipt_arg=receipt_arg,
                run_root=run_root, view="original", exp_out=exp_out / "diagnostics",
                stem=exp_out / "diagnostics" / "probes", bank_arg=bank_arg,
                cfg_arg=cfg_arg, device=device, cache_dir_arg=cache_arg,
            )
            attr_flag = "--input-gradient" if arch in {"vit", "hiera"} else "--attribution"
            diag_cmd.extend([
                "--probes", str(probes_path),
                attr_flag,
                "--overlay-dir", str(overlay_dir),
                "--osr-calibration", str(mls_cal_path),
            ])
        if probes_path is not None:
            if allow_oracle_diagnostic != (read_json(probes_path).get("allow_oracle") is True):
                raise ValueError("Oracle diagnostic requires matching explicit flag and probe specification")
            if arch == "siglip2":
                diag_output = Path(diag_cmd[-1])
        diagnostics.append({
            "experiment_id": exp_id,
            "architecture": arch,
            "diagnostic_modes": ["EVAL_ORIGINAL", "EVAL_BLACK_BG", *PRIMARY_DIAGNOSTICS, "EVAL_PADDING_ONLY"],
            "status": "planned" if diag_cmd else "deferred_no_probes",
            "output_json": str(diag_output) if diag_cmd else None,
            "overlay_dir": str(overlay_dir) if diag_cmd else None,
            "mls_calibration_path": str(mls_cal_path) if diag_cmd else None,
            "attribution_enabled": bool(diag_cmd),
            "probes_path": str(probes_path) if probes_path else None,
            "probes_sha256": digest(probes_path) if probes_path else None,
            "diagnostic_command": diag_cmd,
            "oracle_mode_id": ORACLE_DIAGNOSTIC_ID,
            "oracle_requires_explicit_gate": True,
            "oracle_enabled": bool(allow_oracle_diagnostic),
            "oracle_excluded_from_primary": True,
        })

    expected_primary = len(study_plan["runs"]) * len(COMMON_TEST_VIEWS)
    expected_detector_combos = expected_primary * len(OSR_METHODS)
    return {
        "schema": 2,
        "orchestrator": "osr_common_evaluation_v3",
        "semantic_protocol": semantic_binding,
        "semantic_groups": ["overall", "easy", "hard"],
        "semantic_group_count": expected_detector_combos * 3,
        "primary_endpoint": "overall_auoscr",
        "secondary_endpoints": ["easy", "hard", "easy_minus_hard"],
        "full_osr_primary_source": "verified_detector_scores" if semantic_binding else "architecture_runner",
        "reference_policy": {"separate": True, "external_pretraining_unknown_class_exposure_possible": True},
        "repeat": repeat,
        "architecture_count": study_plan["architecture_count"],
        "checkpoint_count": len(checkpoints),
        "primary_combinations": len(primary_cells),
        "expected_primary_combinations": expected_primary,
        "full_study_primary_combinations": 60,
        "primary_detector_count": len(OSR_METHODS),
        "primary_detector_combinations": expected_detector_combos,
        "full_study_primary_detector_combinations": 60 * len(OSR_METHODS),
        "reuses_existing_checkpoints": True,
        "trains_separate_backbones_for_detectors": False,
        "common_bucket_bank_unconditional": True,
        "detectors": list(OSR_METHODS),
        "osr_config_path": str(osr_config_path),
        "osr_config_sha256": osr_cfg_sha,
        "architecture_extra_scores": {"siglip2": list(VLM_EXTRA_SCORES)},
        "reported_metrics": list(REPORTED_METRICS),
        "paired_comparisons_protocol": {
            "primary_comparison": "E3_vs_E4",
            "approved_comparisons": ["E1_vs_E2", "E2_vs_E3", "E3_vs_E4", "E4_vs_E5", "E1_vs_E4", "E1_vs_E5"],
            "scalar_metrics_only_across_checkpoints": True,
            "analysis_stage": "preliminary_single_seed",
        },
        "reference_condition_policy": {
            "selection_condition": selection_cond,
            "label_independent": True,
            "e5_training_noise_excluded": True,
            "common_test_preprocessing_shared_across_e1_e5": True,
        },
        "inference_only_references": list(INFERENCE_ONLY_REFERENCES.keys()),
        "inference_only_counted_in_60": False,
        "secondary_ovr_counted_in_660": False,
        "checkpoints": checkpoints,
        "primary_evaluations": primary_cells,
        "feature_exports": feature_exports,
        "osr_detector_pipeline": osr_pipeline,
        "secondary_ovr_pipeline": secondary_ovr_pipeline,
        "semantic_analyses": semantic_analyses,
        "diagnostics": diagnostics,
    }


def _run_step(cmd: list[str], label: str) -> None:
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Evaluation lifecycle step failed: {label} (exit={proc.returncode})")


def _verify_classifier_package(path: Path, expected_checkpoint_sha: str | None) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required classifier parameter sidecar missing after feature export: {path}")
    meta, arrays = read_package(path)
    if set(arrays) != {"weight", "bias"}:
        raise ValueError(f"Unexpected classifier sidecar arrays in {path}: {sorted(arrays)}")
    if expected_checkpoint_sha and meta.get("checkpoint_sha256") != expected_checkpoint_sha:
        raise ValueError(
            f"Classifier sidecar checkpoint_sha256 mismatch in {path}: "
            f"expected {expected_checkpoint_sha}, got {meta.get('checkpoint_sha256')}"
        )
    return {"path": str(path), "sha256": digest(path), "metadata": meta}


def _execute_verified_step(
    artifact_path: Path,
    expected_meta: dict[str, Any],
    cmd: list[str],
    label: str,
) -> dict[str, Any]:
    state = check_reusable_artifact(artifact_path, expected_meta)
    if state == "verified_reuse":
        return {"step": label, "status": "reused_verified", "artifact": str(artifact_path), "sha256": digest(artifact_path)}
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    _run_step(cmd, label)
    if not artifact_path.is_file():
        raise RuntimeError(f"Step {label} exited 0 but expected output is missing: {artifact_path}")
    sidecar = _write_artifact_provenance(artifact_path, expected_meta)
    return {
        "step": label,
        "status": "executed_verified",
        "artifact": str(artifact_path),
        "sha256": digest(artifact_path),
        "provenance_sidecar": str(sidecar),
    }


def _publish_primary_scores(plan, logs):
    """Reuse the already scored exports in full mode, including native SigLIP 2 concepts."""
    paths = {(d["experiment_id"], d["method"], view): Path(info["output_json"])
             for d in plan["osr_detector_pipeline"] for view, info in d["evaluations"].items()}
    for cell in plan["primary_evaluations"]:
        exp, view = cell["experiment_id"], cell["test_view"]
        inputs = {method: paths[exp, method, view] for method in ("mls", "msp", "energy")}
        meta = {"kind": "primary_from_frozen_scores", "experiment_id": exp, "test_view": view,
                "semantic_protocol": plan["semantic_protocol"],
                "inputs_sha256": {method: digest(path) for method, path in inputs.items()}}
        path = Path(cell["output_json"])
        state = check_reusable_artifact(path, meta)
        if state == "missing":
            reports = {method: read_json(source) for method, source in inputs.items()}
            scores = {method: report["metrics"] for method, report in reports.items()}
            scores.update(scores["mls"].pop("native_concept_scores", {}))
            write_json(path, {"schema": 2, **meta, "identity": reports["mls"]["identity"], "scores": scores})
            _write_artifact_provenance(path, meta)
        logs.append({"step": f"primary:{exp}:{view}", "status": "reused_verified" if state != "missing"
                     else "executed_verified", "artifact": str(path), "sha256": digest(path)})


def _compare_reports(plan, directory, bootstrap, scalar_rep_map):
    from osr.reporting import export_semantic
    from osr.summary import summarize_e1_e5_comparisons

    # Bound memory to one architecture/detector family, even for all 660 reports.
    families = defaultdict(list)
    checkpoints = {item["experiment_id"]: item for item in plan["checkpoints"]}
    for det in plan["osr_detector_pipeline"]:
        families[det["architecture"], det["method"]].append(det)
    combined, exports, cohort = None, [], None
    fingerprints = {}
    for (arch, method), detectors in sorted(families.items()):
        sources = []
        for det in detectors:
            for view, info in det["evaluations"].items():
                path = Path(info["output_json"])
                report = read_json(path)
                if plan.get("semantic_protocol"):
                    identity = report["identity"]
                    checkpoint = checkpoints[det["experiment_id"]]
                    if (report["method"] != method or report["view"] != view
                            or identity["experiment"] != det["experiment_id"]
                            or identity["model_id"] != ARCHITECTURES[arch]["model_id"]
                            or identity["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
                            or report["detector_sha256"] != digest(det["detector_path"])
                            or report["calibration_sha256"] != digest(det["calibration_path"])):
                        raise ValueError("Evaluation report differs from its planned checkpoint, detector or calibration")
                    cell = (identity["experiment"], view)
                    predictions = json_digest(sorted((r["instance_id"], r["prediction"]) for r in report["rows"]))
                    if fingerprints.setdefault(cell, (identity, predictions)) != (identity, predictions):
                        raise ValueError("Detector reports disagree on classifier identity or original predictions")
                    binding = (report["dataset_sha256"], report["metrics"]["semantic_protocol"]["cohort_sha256"])
                    if cohort is not None and cohort != binding:
                        raise ValueError("Semantic study reports use different held-out cohorts")
                    cohort = binding
                if report.get("kind") == "osr_evaluation" and report.get("schema") == 1 and "rows" in report:
                    sources.append((report, digest(path)))
        if not sources:
            continue
        cache = None
        if plan.get("semantic_protocol"):
            meta = {"protocol": plan["semantic_protocol"], "bootstrap": bootstrap,
                    "inputs": sorted(sha for _, sha in sources),
                    "representation_sha256": json_digest(sorted(scalar_rep_map.items()))}
            cache = directory / "semantic-difficulty" / "comparisons" / f"{json_digest(meta)}.json"
        if cache and check_reusable_artifact(cache, meta) == "verified_reuse":
            summary = read_json(cache)
        else:
            summary = summarize_e1_e5_comparisons([report for report, _ in sources], bootstrap=bootstrap,
                                                   scalar_representation_metrics=scalar_rep_map)
            if cache:
                write_json(cache, summary)
                _write_artifact_provenance(cache, meta)
        bundle = export_semantic(directory, sources, summary)
        if bundle:
            exports.append({"architecture": arch, "method": method, **bundle})
        if combined is None:
            combined = summary
        else:
            combined["comparisons"].extend(summary["comparisons"])
            combined["pretrained_reference"].extend(summary["pretrained_reference"])
    if combined is None:
        combined = {"schema": 1, "primary_comparison": "E3_vs_E4",
                    "status": "deferred_no_row_level_osr_reports", "comparisons": []}
    return combined, exports


def _aggregate_reports(
    plan: dict[str, Any],
    output_dir: Path,
    repeat: int,
    execution_log: list[dict[str, Any]],
    *,
    paired_comparisons: dict[str, Any] | None = None,
    semantic_exports: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    by_exp: dict[str, dict[str, Any]] = {}
    by_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ovr_by_exp = {o["experiment_id"]: o for o in plan.get("secondary_ovr_pipeline", [])}
    sem_by_exp = {s["experiment_id"]: s for s in plan.get("semantic_analyses", [])}

    for ckpt in plan["checkpoints"]:
        exp_id = ckpt["experiment_id"]
        arch = ckpt["architecture"]
        prim = [
            {"test_view": c["test_view"], "output_json": c["output_json"], "sha256": digest(Path(c["output_json"])) if Path(c["output_json"]).is_file() else None}
            for c in plan["primary_evaluations"] if c["experiment_id"] == exp_id
        ]
        dets = []
        knn_sens_summary = {}
        for d in plan["osr_detector_pipeline"]:
            if d["experiment_id"] != exp_id:
                continue
            ev_summary = {}
            for view, info in d["evaluations"].items():
                p = Path(info["output_json"])
                m = read_json(p).get("metrics") if p.is_file() else None
                ev_summary[view] = {
                    "output_json": str(p),
                    "sha256": digest(p) if p.is_file() else None,
                    "metrics": m,
                }
                if m and "semantic_protocol" in m:
                    # Keep full curves and per-class records in the immutable per-view report.
                    if m.get("knn_sensitivity"):
                        knn_sens_summary[view] = {"output_json": str(p), "primary_k": m["knn_sensitivity"]["primary_k"]}
                    for group in (m, *m["difficulty"].values()):
                        for key in ("known_classification", "oscr_curve", "auroc_curve", "per_unknown_class",
                                    "knn_sensitivity", "native_concept_scores"):
                            group.pop(key, None)
                elif d["method"] == "knn" and isinstance(m, dict) and m.get("knn_sensitivity"):
                    knn_sens_summary[view] = m["knn_sensitivity"]
            dets.append({
                "method": d["method"],
                "detector_path": d["detector_path"],
                "calibration_path": d["calibration_path"],
                "evaluations": ev_summary,
            })

        ovr_info = ovr_by_exp.get(exp_id)
        ovr_summary = None
        if ovr_info is not None:
            hp = Path(ovr_info["head_path"])
            cp = Path(ovr_info["calibration_path"])
            ovr_evals = {}
            for view, ev_info in ovr_info["evaluations"].items():
                ep = Path(ev_info["output_json"])
                ovr_evals[view] = {
                    "output_json": str(ep),
                    "sha256": digest(ep) if ep.is_file() else None,
                }
                if ep.is_file() and plan.get("semantic_protocol"):
                    report = read_json(ep)
                    if (report["identity"]["checkpoint_sha256"] != ckpt["checkpoint_sha256"]
                            or report["calibration_sha256"] != digest(cp)
                            or report["calibration"]["ovr_head_sha256"] != digest(hp)
                            or report["view"] != view or report["threshold"] != report["calibration"]["threshold"]):
                        raise ValueError("Incompatible OvR checkpoint or calibration evidence")
                    ovr_evals[view]["semantic_scores"] = {
                        role: {name: {key: group[key] for key in ("auroc", "auoscr", "unknown_rejection")}
                               for name, group in {"overall": scores, **scores["difficulty"]}.items()}
                        for role, scores in report["semantic_scores"].items() if scores
                    }
            ovr_summary = {
                "evaluator_role": "secondary_frozen_feature_ovr",
                "counted_in_primary_660": False,
                "siglip2_native_sigmoid_distinct": ovr_info["siglip2_native_sigmoid_distinct"],
                "head_path": str(hp),
                "head_sha256": digest(hp) if hp.is_file() else None,
                "calibration_path": str(cp),
                "calibration_sha256": digest(cp) if cp.is_file() else None,
                "evaluations": ovr_evals,
            }

        sem_info = sem_by_exp.get(exp_id)
        sem_summary = None
        if sem_info is not None:
            sp = Path(sem_info["output_json"])
            sem_data = read_json(sp) if sp.is_file() else None
            sem_summary = {
                "output_json": str(sp),
                "sha256": digest(sp) if sp.is_file() else None,
                "plot_dir": sem_info["plot_dir"],
                "scalar_representation_summary": (sem_data or {}).get("scalar_representation_summary"),
            }

        exp_report = {
            "schema": 2,
            "experiment_id": exp_id,
            "architecture": arch,
            "condition": ckpt["condition"],
            "repeat": repeat,
            "checkpoint_sha256": ckpt["checkpoint_sha256"],
            "recipe_path": ckpt["recipe_path"],
            "recipe_sha256": ckpt["recipe_sha256"],
            "calibration_reference_view": ckpt["calibration_reference_view"],
            "primary_evaluations": prim,
            "osr_detectors": dets,
            "knn_sensitivity": knn_sens_summary or None,
            "secondary_ovr": ovr_summary,
            "semantic_analysis": sem_summary,
            "diagnostics": [step for step in execution_log if step["step"] == f"diag:{exp_id}"],
            "oracle_excluded_from_primary": True,
        }
        exp_report_path = Path(ckpt["experiment_report"])
        write_json(exp_report_path, exp_report)
        by_exp[exp_id] = exp_report
        by_arch[arch].append(exp_report)

    arch_reports: dict[str, str] = {}
    for arch, items in sorted(by_arch.items()):
        ap = output_dir / f"repeat-{repeat}" / arch / "architecture-report.json"
        arch_comps = None
        if paired_comparisons and paired_comparisons.get("comparisons"):
            arch_comps = [
                c for c in paired_comparisons["comparisons"]
                if c.get("model_id") == ARCHITECTURES[arch]["model_id"] or c.get("architecture") == arch
            ]
        write_json(ap, {
            "schema": 2,
            "architecture": arch,
            "repeat": repeat,
            "experiment_count": len(items),
            "experiments": [i["experiment_id"] for i in items],
            "primary_combinations": sum(len(i["primary_evaluations"]) for i in items),
            "primary_detector_combinations": sum(
                sum(len(d["evaluations"]) for d in i["osr_detectors"]) for i in items
            ),
            "secondary_ovr_counted_in_660": False,
            "paired_comparisons": arch_comps,
            "oracle_excluded_from_primary": True,
            "results": items,
        })
        arch_reports[arch] = str(ap)

    paired_path = None
    if paired_comparisons is not None:
        paired_path = output_dir / f"repeat-{repeat}" / "paired-comparisons.json"
        write_json(paired_path, paired_comparisons)

    study_report_path = output_dir / f"repeat-{repeat}" / "study-report.json"
    study_report = {
        "schema": 2,
        "repeat": repeat,
        "architecture_count": len(by_arch),
        "checkpoint_count": len(by_exp),
        "experiments": list(by_exp),
        "primary_combinations": plan["primary_combinations"],
        "primary_detector_count": plan.get("primary_detector_count", len(OSR_METHODS)),
        "primary_detector_combinations": plan.get("primary_detector_combinations", plan["primary_combinations"] * len(OSR_METHODS)),
        "secondary_ovr_counted_in_660": False,
        "architecture_reports": arch_reports,
        "paired_comparisons_path": str(paired_path) if paired_path else None,
        "paired_comparisons_sha256": digest(paired_path) if paired_path else None,
        "execution_steps": len(execution_log),
        "semantic_protocol": plan.get("semantic_protocol"),
        "semantic_exports": semantic_exports or [],
        "architecture_report_sha256": {arch: digest(path) for arch, path in arch_reports.items()},
        "primary_endpoint": "overall_auoscr",
        "reference_policy": plan.get("reference_policy"),
        "oracle_excluded_from_primary": True,
        "inference_only_excluded_from_60": True,
    }
    write_json(study_report_path, study_report)
    return {
        "study_report": str(study_report_path),
        "architecture_reports": arch_reports,
        "paired_comparisons": str(paired_path) if paired_path else None,
        "semantic_exports": semantic_exports or [],
    }


def execute_lifecycle(args, plan: dict[str, Any], *, full_osr: bool) -> dict[str, Any]:
    """Execute primary evaluations (and when full_osr=True, complete 10-step OSR lifecycle)."""
    if not args.bucket_bank or not args.bucket_bank.is_file():
        raise RuntimeError("Common evaluation execution requires an existing --bucket-bank JSON")
    if not args.output_dir:
        raise RuntimeError("Execution requires --output-dir")
    incomplete = [c["experiment_id"] for c in plan["checkpoints"] if not c["checkpoint_status"].get("completed_verified")]
    if incomplete:
        raise RuntimeError(f"Cannot execute evaluations; incomplete or unverified checkpoints: {incomplete}")
    if full_osr:
        missing_approvals = []
        for det in plan["osr_detector_pipeline"]:
            for token in (det["fit_command"], det["calibrate_command"], det["verify_command"]):
                if token and any(str(t).startswith("<APPROVAL_") for t in token):
                    missing_approvals.append(f"{det['experiment_id']}:{det['method']}")
            for view, ev in det["evaluations"].items():
                if any(str(t).startswith("<APPROVAL_") for t in ev["command"]):
                    missing_approvals.append(f"{det['experiment_id']}:{det['method']}:{view}")
        if missing_approvals:
            raise RuntimeError(
                f"Full OSR execution blocked; missing trusted approval entries in --osr-approval-map for: "
                f"{sorted(set(missing_approvals))[:10]}"
            )

    if plan.get("semantic_protocol"):
        if getattr(args, "bootstrap", 0) < 0:
            raise ValueError("Bootstrap iteration count must be nonnegative")
        previous = args.output_dir / f"repeat-{args.repeat}" / "study-report.json"
        if previous.is_file():
            prior = read_json(previous)
            if (prior.get("semantic_protocol") != plan["semantic_protocol"]
                    or prior.get("experiments") != [item["experiment_id"] for item in plan["checkpoints"]]
                    or bool(prior.get("paired_comparisons_path")) != full_osr):
                raise ValueError("Existing study report uses a different evaluation protocol or mode")
            for arch, sha in prior["architecture_report_sha256"].items():
                if digest(prior["architecture_reports"][arch]) != sha:
                    raise ValueError("Architecture report bytes changed")
            if full_osr:
                path = prior["paired_comparisons_path"]
                if digest(path) != prior["paired_comparisons_sha256"]:
                    raise ValueError("Paired comparison report bytes changed")
                if read_json(path)["bootstrap_iterations"] != int(getattr(args, "bootstrap", 0) or 0):
                    raise ValueError("Bootstrap settings changed. Use a fresh output directory.")
                for bundle in prior["semantic_exports"]:
                    if digest(bundle["path"]) != bundle["sha256"]:
                        raise ValueError("Semantic export index bytes changed")
    logs: list[dict[str, Any]] = []
    # Step 1-4: feature exports + Step 5: verify classifier.zip sidecar (when full_osr).
    ckpt_by_exp = {c["experiment_id"]: c for c in plan["checkpoints"]}
    if full_osr:
        for exp in plan["feature_exports"]:
            meta = {
                "kind": "features",
                "experiment_id": exp["experiment_id"],
                "checkpoint_sha256": exp["checkpoint_sha256"],
                "recipe_sha256": exp["recipe_sha256"],
                "dataset_sha256": exp["dataset_sha256"],
                "bucket_bank_sha256": exp["bucket_bank_sha256"],
                "view": exp["view"],
                "partition": exp["partition"],
            }
            if plan.get("semantic_protocol"):
                meta["semantic_protocol"] = plan["semantic_protocol"]
            logs.append(_execute_verified_step(Path(exp["output_parquet"]), meta, exp["command"], f"features:{exp['experiment_id']}:{exp['view']}:{exp['partition']}"))
        for exp_id, ckpt in ckpt_by_exp.items():
            pkg_info = _verify_classifier_package(Path(ckpt["classifier_parameters"]), ckpt["checkpoint_sha256"])
            logs.append({"step": f"verify_classifier_sidecar:{exp_id}", "status": "verified", **pkg_info})

    # Primary architecture-specific evaluations (60 cells across full study).
    reuse_scores = full_osr and plan.get("semantic_protocol") is not None
    for cell in plan["primary_evaluations"]:
        if reuse_scores:
            continue
        meta = {
            "kind": "primary_eval",
            "semantic_protocol": plan.get("semantic_protocol"),
            "experiment_id": cell["experiment_id"],
            "checkpoint_sha256": cell["checkpoint_sha256"],
            "recipe_sha256": cell["recipe_sha256"],
            "dataset_sha256": cell["dataset_sha256"],
            "bucket_bank_sha256": cell["bucket_bank_sha256"],
            "test_view": cell["test_view"],
            "calibration_reference_view": cell["calibration_reference_view"],
        }
        logs.append(_execute_verified_step(Path(cell["output_json"]), meta, cell["command"], f"primary:{cell['experiment_id']}:{cell['test_view']}"))

    # Steps 6-8: OSR detector fit, COSTARR verify, calibrate, evaluate on both views.
    paired_comparisons = None
    exports = []
    if full_osr:
        for det in plan["osr_detector_pipeline"]:
            ckpt = ckpt_by_exp[det["experiment_id"]]
            det_path = Path(det["detector_path"])
            fit_meta = {
                "kind": "osr_fit",
                "experiment_id": det["experiment_id"],
                "method": det["method"],
                "checkpoint_sha256": ckpt["checkpoint_sha256"],
                "recipe_sha256": ckpt["recipe_sha256"],
                "osr_config_sha256": det["osr_config_sha256"],
                "fit_view": det["fit_view"],
                "fit_partition": det["fit_partition"],
            }
            fit_res = _execute_verified_step(det_path, fit_meta, det["fit_command"], f"fit:{det['experiment_id']}:{det['method']}")
            logs.append(fit_res)
            det_sha = fit_res["sha256"]

            ver_sha = None
            if det["verify_command"] and det["verification_path"]:
                ver_path = Path(det["verification_path"])
                ver_meta = {**fit_meta, "kind": "osr_verify", "detector_sha256": det_sha}
                ver_res = _execute_verified_step(ver_path, ver_meta, det["verify_command"], f"verify:{det['experiment_id']}:{det['method']}")
                logs.append(ver_res)
                ver_sha = ver_res["sha256"]

            cal_path = Path(det["calibration_path"])
            cal_meta = {**fit_meta, "kind": "osr_calibrate", "detector_sha256": det_sha, "calibration_view": det["calibration_view"]}
            cal_res = _execute_verified_step(cal_path, cal_meta, det["calibrate_command"], f"calibrate:{det['experiment_id']}:{det['method']}")
            logs.append(cal_res)
            cal_sha = cal_res["sha256"]

            for view, ev in det["evaluations"].items():
                ev_path = Path(ev["output_json"])
                ev_meta = {
                    **fit_meta, "kind": "osr_evaluate", "detector_sha256": det_sha,
                    "calibration_sha256": cal_sha, "verification_sha256": ver_sha, "test_view": view,
                    "semantic_protocol": plan.get("semantic_protocol"),
                }
                logs.append(_execute_verified_step(ev_path, ev_meta, ev["command"], f"eval:{det['experiment_id']}:{det['method']}:{view}"))

        # Secondary frozen-feature OvR pipeline (fit once, calibrate once, evaluate both views).
        for ovr in plan.get("secondary_ovr_pipeline", []):
            exp_id = ovr["experiment_id"]
            ckpt = ckpt_by_exp[exp_id]
            fit_tokens = ovr["fit_command"]
            eval_tokens = [tok for info in ovr["evaluations"].values() for tok in info["command"]]
            if any(str(t).startswith("<APPROVAL_") for t in (*fit_tokens, *eval_tokens)):
                logs.append({"step": f"ovr:{exp_id}", "status": "deferred_missing_ovr_approval"})
                continue
            head_path = Path(ovr["head_path"])
            cal_path = Path(ovr["calibration_path"])
            ovr_meta = {
                "kind": "secondary_ovr_fit",
                "experiment_id": exp_id,
                "checkpoint_sha256": ckpt["checkpoint_sha256"],
                "recipe_sha256": ckpt["recipe_sha256"],
                "osr_config_sha256": ovr["osr_config_sha256"],
                "fit_view": ovr["fit_view"],
            }
            head_state = check_reusable_artifact(head_path, ovr_meta)
            cal_state = check_reusable_artifact(cal_path, {**ovr_meta, "kind": "secondary_ovr_calibration"})
            if head_state == "verified_reuse" and cal_state == "verified_reuse":
                head_sha = digest(head_path)
                cal_sha = digest(cal_path)
                logs.append({"step": f"ovr_fit:{exp_id}", "status": "reused_verified", "artifact": str(head_path), "sha256": head_sha})
            else:
                head_path.parent.mkdir(parents=True, exist_ok=True)
                _run_step(ovr["fit_command"], f"ovr_fit:{exp_id}")
                if not head_path.is_file() or not cal_path.is_file():
                    raise RuntimeError(f"OvR fit exited 0 but head or calibration output missing for {exp_id}")
                _write_artifact_provenance(head_path, ovr_meta)
                _write_artifact_provenance(cal_path, {**ovr_meta, "kind": "secondary_ovr_calibration"})
                head_sha = digest(head_path)
                cal_sha = digest(cal_path)
                logs.append({"step": f"ovr_fit:{exp_id}", "status": "executed_verified", "artifact": str(head_path), "sha256": head_sha})
            for view, ev in ovr["evaluations"].items():
                ev_path = Path(ev["output_json"])
                ev_meta = {
                    **ovr_meta, "kind": "secondary_ovr_evaluate",
                    "head_sha256": head_sha, "calibration_sha256": cal_sha, "test_view": view,
                    "semantic_protocol": plan.get("semantic_protocol"),
                }
                logs.append(_execute_verified_step(ev_path, ev_meta, ev["command"], f"ovr_eval:{exp_id}:{view}"))

        # Comprehensive semantic representation analysis (reusing exported shards).
        scalar_rep_map: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for sem in plan.get("semantic_analyses", []):
            exp_id = sem["experiment_id"]
            ckpt = ckpt_by_exp[exp_id]
            sem_out = Path(sem["output_json"])
            sem_meta = {
                "kind": "semantic_analysis",
                "semantic_protocol": plan.get("semantic_protocol"),
                "experiment_id": exp_id,
                "checkpoint_sha256": ckpt["checkpoint_sha256"],
                "recipe_sha256": ckpt["recipe_sha256"],
                "dataset_sha256": next(
                    (c["dataset_sha256"] for c in plan["primary_evaluations"] if c["experiment_id"] == exp_id),
                    None,
                ),
            }
            res = _execute_verified_step(sem_out, sem_meta, sem["command"], f"semantic:{exp_id}")
            logs.append(res)
            if sem_out.is_file():
                sem_data = read_json(sem_out)
                summaries = sem_data.get("scalar_representation_summary") or {}
                model_id = (sem_data.get("feature_contract") or {}).get("model_id") or ckpt["architecture"]
                seed_id = str((sem_data.get("feature_contract") or {}).get("seed_identity") or args.repeat)
                for view_name, metrics_dict in summaries.items():
                    if isinstance(metrics_dict, dict):
                        scalar_rep_map[(model_id, ckpt["condition"], view_name, seed_id)] = metrics_dict

        # Step 9: optional approved diagnostic probes (oracle stays gated and excluded from primary).
        for diag in plan["diagnostics"]:
            if diag["diagnostic_command"] is not None:
                out_p = Path(diag["output_json"])
                if digest(Path(diag["probes_path"])) != diag["probes_sha256"]:
                    raise ValueError("Diagnostic probe specification changed after planning")
                mls_cal_p = Path(diag["mls_calibration_path"]) if diag.get("mls_calibration_path") else None
                d_meta = {
                    "kind": "diagnostic_probes",
                    "experiment_id": diag["experiment_id"],
                    "checkpoint_sha256": ckpt_by_exp[diag["experiment_id"]]["checkpoint_sha256"],
                    "oracle_enabled": diag["oracle_enabled"],
                    "probes_sha256": diag["probes_sha256"],
                    "attribution_enabled": bool(diag.get("attribution_enabled")),
                    "mls_calibration_sha256": digest(mls_cal_p) if (mls_cal_p and mls_cal_p.is_file()) else None,
                }
                logs.append(_execute_verified_step(out_p, d_meta, diag["diagnostic_command"], f"diag:{diag['experiment_id']}"))
            else:
                logs.append({"step": f"diag:{diag['experiment_id']}", "status": diag["status"]})

        paired_comparisons, exports = _compare_reports(
            plan, args.output_dir / f"repeat-{args.repeat}", int(getattr(args, "bootstrap", 0) or 0), scalar_rep_map)
        if reuse_scores:
            _publish_primary_scores(plan, logs)

    agg = _aggregate_reports(plan, args.output_dir, args.repeat, logs, paired_comparisons=paired_comparisons,
                             semantic_exports=exports)
    return {"plan": plan, "executed": logs, "reports": agg}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=tuple(ARCHITECTURES))
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--experiment")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--bucket-bank", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--recipe-map", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--osr-config", type=Path, default=OSR_DEFAULT_CONFIG)
    parser.add_argument("--osr-approval-map", type=Path)
    parser.add_argument("--recognition-approval-map", type=Path)
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--allow-oracle-diagnostic", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Paired source-cluster draws, 0 disables intervals")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--execute-primary", action="store_true")
    parser.add_argument("--execute-all", action="store_true")
    parser.add_argument("--output-log", type=Path)
    args = parser.parse_args(argv)

    modes = sum(bool(x) for x in (args.plan, args.execute_primary, args.execute_all))
    if modes > 1:
        parser.error("Choose at most one of --plan, --execute-primary, or --execute-all")
    if modes == 0:
        args.plan = True

    plan = build_common_evaluation_plan(
        architecture=args.architecture,
        condition=args.condition,
        experiment=args.experiment,
        repeat=args.repeat,
        run_dir=args.run_dir,
        output_dir=args.output_dir,
        data_path=args.data,
        receipt_path=args.receipt,
        bucket_bank_path=args.bucket_bank,
        osr_config_path=args.osr_config,
        osr_approval_map_path=args.osr_approval_map,
        recognition_approval_map_path=args.recognition_approval_map,
        recipe_map_path=args.recipe_map,
        explicit_config=args.config,
        cache_dir=args.cache_dir,
        probes_path=args.probes,
        allow_oracle_diagnostic=args.allow_oracle_diagnostic,
        device=args.device,
        strict_recipes=bool(args.execute_primary or args.execute_all),
    )
    if args.plan:
        if args.output_log:
            write_json(args.output_log, plan)
        print(json.dumps(plan, indent=2, allow_nan=False))
        return

    result = execute_lifecycle(args, plan, full_osr=bool(args.execute_all))
    if args.output_log:
        write_json(args.output_log, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, PermissionError, RuntimeError, FileNotFoundError) as exc:
        print(json.dumps({"error": str(exc)}, allow_nan=False), file=sys.stderr)
        raise SystemExit(2)
