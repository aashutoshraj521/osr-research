"""Focused CPU-only tests for final pre-training integration corrections (main-only).

Covers:
1. CLI dry-parse compatibility for all 6 architectures + scripts/osr.py.
2. Unconditional common --bucket-bank across E1-E5 + ViT/Hiera directory --output resolution.
3. Full 10-step OSR evaluation lifecycle (mocked subprocesses), verified artifact reuse,
   fail-closed sidecar/byte/provenance checks, and oracle gating/exclusion.
4. osr.artifacts canonical E1-E5 / RESNET-E1..E5 dynamic contract check.
5. Resolved production recipe binding (refuses silent pilot fallback / digest mismatch).
6. Strengthened run_study.py preflight & stage-specific approval verification.
7. Verified NVMe relocation contract (BUG-018): valid publish/validate + tamper rejections
   without mutating original production provenance.
"""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for entry in (str(SCRIPTS), str(SRC)):
    if entry in sys.path:
        sys.path.remove(entry)
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))

from completion import BBOX, CONSTRUCTION_RECEIPT, FG, REPRO, REQUIRED_FILES, atomic_json, digest_file, provenance_signature, publish_construction
from evaluate_study import (
    ORACLE_DIAGNOSTIC_ID,
    build_common_evaluation_plan,
    check_reusable_artifact,
    execute_lifecycle,
)
from experiments.relocation import publish_relocation_receipt, validate_relocation_evidence
from experiments.study_registry import ARCHITECTURES, plan_study
from osr.cli import parse as parse_osr_cli
from osr.config import METHODS as OSR_METHODS
from osr.serialization import write_package
from run_study import (
    _expected_stage_approval,
    _register_final_model,
    load_registered_recipe,
    preflight_selection,
)
from standard_vit.features import feature_contract
from standard_vit.repro import digest, json_digest, write_json


def _make_minimal_relocation_fixture(base: Path) -> tuple[Path, Path, Path, str]:
    """Create a tiny synthetic completed production root + matching destination copy."""
    base = base.resolve()
    orig = base / "original"
    dest = base / "destination"
    cfg_path = base / "prod.yaml"
    cfg_data = {"destination": str(orig), "smoke": False}
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    cfg_sha = digest_file(cfg_path)

    for rel in REQUIRED_FILES:
        p = orig / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith(".csv"):
            p.write_text("h\n", encoding="utf-8")
        elif rel.endswith(".md"):
            p.write_text("# Production — checks passed\n", encoding="utf-8")
        elif rel.endswith(".yaml"):
            p.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
        elif rel.endswith(".sqlite"):
            continue
        elif rel != REPRO:
            p.write_text("{}", encoding="utf-8")

    # Minimal image/xml/fg files matching counts below.
    for sub in (f"{BBOX}/images/train/n01/s1.JPEG", f"{BBOX}/annotations/train/s1.xml", f"{FG}/images/train/n01/s1__box_00.png"):
        f = orig / sub
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"img-bytes-" + sub.encode("utf-8"))

    repro = {
        "smoke": False, "schema_version": "1.3.0", "preprocessing_version": "1.3",
        "component_filtering_strategy": "C0", "boundary_expansion_strategy": "D_adapt",
        "feature_extractor_architecture": None, "feature_extractor_checkpoint": None,
        "similarity_threshold": None, "methodology": "C0+D_adapt",
        "methodology_sha256": "0" * 64, "parquet_compression": "zstd",
        "inventory_sha256": "1" * 64, "schema_sha256": "2" * 64,
        "config_sha256": cfg_sha, "source": "ilsvrc2012", "hq_revision": "r1",
        "weights": "w1", "python": "3.12", "gpu": "test", "cuda": "cpu",
        "packages": {}, "master_seed": 42, "rng": "pcg64", "derived_seeds": {},
        "seed_v1": "v1", "determinism": "strict", "decoder": "pil", "peer_gt": False,
        "root": str(orig.resolve()),
        "counts": {"eligible": 1, "valid_boxes": 1, "extracted": 1, "empty": 0, "failed": 0},
    }
    sig = provenance_signature(repro)
    repro["run_id"] = f"run_prod_{sig[:12]}"
    atomic_json(orig / REPRO, repro)

    with closing(sqlite3.connect(orig / "state.sqlite")) as db:
        db.execute("CREATE TABLE signature (value TEXT)")
        db.execute("INSERT INTO signature VALUES (?)", (sig,))
        db.execute("CREATE TABLE instances (id TEXT, mask_packed BLOB)")
        db.execute("INSERT INTO instances VALUES ('s1__box_00', NULL)")
        db.commit()

    publish_construction(orig, sig, expected_counts=(1, 1))
    shutil.copytree(orig, dest)
    return orig, dest, cfg_path, sig


class PretrainingIntegrationTests(unittest.TestCase):
    def test_01_common_bucket_bank_and_vit_hiera_output_dirs_and_cli_parse(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            bank = t / "bank.json"
            bank.write_text('{"buckets":[[192,256]]}', encoding="utf-8")
            data = t / "dataset.json"
            data.write_text('{"selection_condition":"original"}', encoding="utf-8")
            rcpt = t / "receipt.json"
            rcpt.write_text("{}", encoding="utf-8")
            plan = build_common_evaluation_plan(
                repeat=1,
                run_dir=t / "runs",
                output_dir=t / "evals",
                data_path=data,
                receipt_path=rcpt,
                bucket_bank_path=bank,
            )
            self.assertEqual(plan["primary_combinations"], 60)
            probes = t / "probes.json"
            write_json(probes, {"instance_ids": ["probe"]})
            probe_plan = build_common_evaluation_plan(repeat=1, run_dir=t / "runs", output_dir=t / "evals",
                                                     data_path=data, receipt_path=rcpt, bucket_bank_path=bank,
                                                     probes_path=probes)
            self.assertEqual(len(probe_plan["diagnostics"]), 30)
            for diag in probe_plan["diagnostics"]:
                self.assertEqual(diag["status"], "planned")
                self.assertIn("--probes", diag["diagnostic_command"])
                self.assertIn("--bucket-bank", diag["diagnostic_command"])
                self.assertTrue(diag["output_json"].endswith(".json"))
            self.assertTrue(plan["common_bucket_bank_unconditional"])

            # Every single primary and feature command across ALL 30 runs (E1..E5) passes --bucket-bank.
            for cell in plan["primary_evaluations"]:
                self.assertIn("--bucket-bank", cell["command"], cell["experiment_id"])
                self.assertIn(str(bank), cell["command"])
                if cell["architecture"] in {"vit", "hiera"}:
                    out_idx = cell["command"].index("--output") + 1
                    out_arg = Path(cell["command"][out_idx])
                    self.assertNotEqual(out_arg.suffix.lower(), ".json")
                    expected_json = out_arg / cell["experiment_id"] / "trial-000" / cell["test_view"] / "evaluation.json"
                    self.assertEqual(Path(cell["output_json"]), expected_json)
            for feat in plan["feature_exports"]:
                self.assertIn("--bucket-bank", feat["command"], feat["experiment_id"])
                self.assertIn(str(bank), feat["command"])

            # Dry-parse generated commands against actual CLI parsers.
            from hiera_mae.cli import parse_args as parse_hiera_args
            from vit_supcon.cli import parse_args as parse_vit_args
            from siglip2.cli import parse_args as parse_siglip_args

            vit_cell = next(c for c in plan["primary_evaluations"] if c["experiment_id"] == "VIT-E1")
            parse_vit_args(vit_cell["command"][3:])
            hiera_cell = next(c for c in plan["primary_evaluations"] if c["experiment_id"] == "HIERA-E1")
            parse_hiera_args(hiera_cell["command"][3:])
            sig_cell = next(c for c in plan["primary_evaluations"] if c["experiment_id"] == "SIGLIP2-E1")
            parse_siglip_args(sig_cell["command"][3:])

            det = next(d for d in plan["osr_detector_pipeline"] if d["experiment_id"] == "RESNET-E5" and d["method"] == "costarr")
            parse_osr_cli(det["fit_command"][5:])
            parse_osr_cli(det["verify_command"][5:])
            parse_osr_cli(det["calibrate_command"][5:])
            parse_osr_cli(det["evaluations"]["original"]["command"][5:])

    def test_02_full_osr_lifecycle_mocked_reuse_and_provenance_fail_closed(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            bank = t / "bank.json"
            bank.write_text('{"buckets":[[192,256]]}', encoding="utf-8")
            data = t / "dataset.json"
            data.write_text('{"selection_condition":"original"}', encoding="utf-8")
            rcpt = t / "receipt.json"
            rcpt.write_text("{}", encoding="utf-8")
            out_dir = t / "evals"
            run_dir = t / "runs"

            # Prepare dummy approval map for all 11 detectors + secondary OvR on RESNET-E5.
            appr_file = t / "appr.json"
            appr_file.write_text("{}", encoding="utf-8")
            appr_sha = digest(appr_file)
            appr_map = {}
            for m in OSR_METHODS:
                appr_map[f"RESNET-E5:fit:{m}"] = {"path": str(appr_file), "sha256": appr_sha}
                appr_map[f"RESNET-E5:calibrate:{m}"] = {"path": str(appr_file), "sha256": appr_sha}
                appr_map[f"RESNET-E5:verify:{m}"] = {"path": str(appr_file), "sha256": appr_sha}
                for v in ("original", "foreground"):
                    appr_map[f"RESNET-E5:evaluate:{m}:{v}"] = {"path": str(appr_file), "sha256": appr_sha}
            appr_map["RESNET-E5:fit:secondary_ovr"] = {"path": str(appr_file), "sha256": appr_sha}
            for v in ("original", "foreground"):
                appr_map[f"RESNET-E5:evaluate:secondary_ovr:{v}"] = {"path": str(appr_file), "sha256": appr_sha}
            appr_map_path = t / "osr_apprs.json"
            write_json(appr_map_path, appr_map)

            probes_file = t / "probes.json"
            write_json(probes_file, {"instance_ids": ["s1__box_00"], "allow_oracle": True})

            cfg_path = ROOT / "configs" / "resnet50_adaptive.json"
            entry = plan_study(experiment="RESNET-E5", repeat=1)["runs"][0]
            fake_ckpt = run_dir / "resnet50" / "repeat-1" / "RESNET-E5" / "best" / "state-0.pt"
            fake_ckpt.parent.mkdir(parents=True, exist_ok=True)
            fake_ckpt.write_bytes(b"ckpt")
            ckpt_sha = digest(fake_ckpt)

            plan = build_common_evaluation_plan(
                experiment="RESNET-E5", repeat=1, run_dir=run_dir, output_dir=out_dir,
                data_path=data, receipt_path=rcpt, bucket_bank_path=bank,
                osr_approval_map_path=appr_map_path, explicit_config=cfg_path,
                probes_path=probes_file, allow_oracle_diagnostic=True,
            )
            plan["checkpoints"][0]["checkpoint_status"] = {"action": "skip", "completed_verified": True, "final_checkpoint": str(fake_ckpt), "best_sha256": ckpt_sha}
            plan["checkpoints"][0]["checkpoint_sha256"] = ckpt_sha
            for item in (*plan["primary_evaluations"], *plan["feature_exports"]):
                item["checkpoint_sha256"] = ckpt_sha

            calls: list[str] = []

            def fake_run(cmd, label):
                calls.append(label)
                if label.startswith("ovr_fit:"):
                    hp = Path(cmd[cmd.index("--head-output") + 1])
                    cp = Path(cmd[cmd.index("--calibration-output") + 1])
                    hp.parent.mkdir(parents=True, exist_ok=True)
                    hp.write_bytes(b"ovr-head")
                    cp.write_text(json.dumps({"kind": "osr_secondary_ovr_calibration", "threshold": 0.5}), encoding="utf-8")
                    return
                out_p = Path(cmd[cmd.index("--output") + 1])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                if label.startswith("features:"):
                    out_p.write_bytes(b"parquet-bytes")
                    pkg = Path(cmd[cmd.index("--classifier-parameters") + 1])
                    if not pkg.exists():
                        write_package(
                            pkg,
                            {"model_id": "resnet50", "checkpoint_sha256": ckpt_sha, "class_to_index": {"a": 0, "b": 1}, "recipe_sha256": "0" * 64},
                            {"weight": np.zeros((2, 4), dtype=np.float64), "bias": np.zeros(2, dtype=np.float64)},
                        )
                elif label.startswith("semantic:"):
                    out_p.write_text(json.dumps({
                        "feature_contract": {"model_id": "resnet50", "seed_identity": 42},
                        "scalar_representation_summary": {
                            "original": {"hit_at_1": 0.8},
                            "foreground": {"hit_at_1": 0.9},
                        },
                    }), encoding="utf-8")
                elif label.startswith("diag:"):
                    self.assertIn("--attribution", cmd)
                    self.assertIn("--overlay-dir", cmd)
                    self.assertIn("--osr-calibration", cmd)
                    out_p.write_text(json.dumps({"background_probes": {"overlay_paths": []}}), encoding="utf-8")
                elif label.startswith("eval:") and ":knn:" in label:
                    out_p.write_text(json.dumps({
                        "schema": 1, "kind": "osr_evaluation", "method": "knn",
                        "view": label.split(":")[-1], "score_protocol_sha256": "proto",
                        "threshold": 0.5,
                        "identity": {"model_id": "resnet50", "training_condition": "E5", "experiment": "RESNET-E5", "seed_identity": 42, "class_to_index": {"a": 0, "b": 1}},
                        "metrics": {
                            "closed_set_top1": 0.5, "auroc": 0.8, "auoscr": 0.4, "fpr_at_95_tpr": 0.2,
                            "tnr_at_95_tpr": 0.8, "known_acceptance": 0.95, "unknown_rejection": 0.8,
                            "unknown_false_acceptance": 0.2, "known_correct_and_accepted": 0.45,
                            "knn_sensitivity": {"primary_k": 20, "settings": {"5": {"k": 5}}},
                        },
                        "rows": [
                            {"instance_id": "k1", "source_image_id": "sk1", "label": 0, "wnid": "a", "partition": "known_test", "difficulty": "", "condition": label.split(":")[-1], "prediction": 0, "score": 0.9},
                            {"instance_id": "u1", "source_image_id": "su1", "label": -1, "wnid": "u", "partition": "unknown_test", "difficulty": "hard", "condition": label.split(":")[-1], "prediction": 0, "score": 0.1},
                        ],
                    }), encoding="utf-8")
                elif out_p.suffix == ".zip":
                    out_p.write_bytes(b"detector-zip")
                else:
                    out_p.write_text(json.dumps({"metrics": {"auroc": 0.9}}), encoding="utf-8")

            args = SimpleNamespace(bucket_bank=bank, output_dir=out_dir, repeat=1, bootstrap=0)
            with patch("evaluate_study._run_step", side_effect=fake_run):
                res1 = execute_lifecycle(args, plan, full_osr=True)
            # 6 features + 2 primary + 11 fit + 1 costarr verify + 11 cal + 22 eval
            # + 1 ovr_fit + 2 ovr_eval + 1 semantic + 1 diag = 58 steps!
            self.assertEqual(len(calls), 6 + 2 + 11 + 1 + 11 + 22 + 1 + 2 + 1 + 1)
            self.assertTrue(Path(res1["reports"]["study_report"]).is_file())
            self.assertTrue(Path(res1["reports"]["paired_comparisons"]).is_file())
            self.assertTrue(res1["plan"]["diagnostics"][0]["oracle_excluded_from_primary"])
            self.assertEqual(res1["plan"]["diagnostics"][0]["oracle_mode_id"], ORACLE_DIAGNOSTIC_ID)
            study_rep = json.loads(Path(res1["reports"]["study_report"]).read_text(encoding="utf-8"))
            self.assertTrue(study_rep["oracle_excluded_from_primary"])
            self.assertFalse(study_rep["secondary_ovr_counted_in_660"])
            self.assertIsNotNone(study_rep["paired_comparisons_sha256"])

            exp_rep = json.loads(Path(plan["checkpoints"][0]["experiment_report"]).read_text(encoding="utf-8"))
            self.assertIsNotNone(exp_rep["secondary_ovr"])
            self.assertIsNotNone(exp_rep["semantic_analysis"])
            self.assertIn("original", exp_rep["knn_sensitivity"])

            # Second run MUST reuse every single verified artifact (0 new subprocesses!).
            calls.clear()
            with patch("evaluate_study._run_step", side_effect=fake_run):
                res2 = execute_lifecycle(args, plan, full_osr=True)
            self.assertEqual(calls, [])
            self.assertTrue(all(x["status"] in {"reused_verified", "verified", "deferred_no_probes"} for x in res2["executed"]))

            # Tampering bytes OR removing sidecar MUST fail closed!
            target_pq = Path(plan["feature_exports"][0]["output_parquet"])
            target_pq.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                execute_lifecycle(args, plan, full_osr=True)

            sidecar = target_pq.with_suffix(target_pq.suffix + ".provenance.json")
            sidecar.unlink()
            with self.assertRaisesRegex(ValueError, "lacks provenance sidecar"):
                check_reusable_artifact(target_pq, {"kind": "features"})

    def test_03_feature_contract_reference_condition_override(self):
        meta = {
            "checkpoint_sha256": "a" * 64, "profile": "VIT-E5", "stage": "stage2_linear_probe",
            "seed_run": "vit_supcon:scratch:trial-0", "condition": "E5",
            "data": {"selection_condition": "original"}, "config_sha256": "b" * 64,
            "class_to_index": {"n01": 0, "n02": 1}, "recipe": {"seed": 42},
        }
        fc = feature_contract(meta, model_id="vit_base_patch16_224", normalization="cls_final_layer_norm", reference_condition="original")
        self.assertEqual(fc["training_condition"], "E5")
        self.assertEqual(fc["reference_condition"], "original")

    def test_04_resolved_recipe_binding_refuses_pilot_fallback(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs"
            entry = plan_study(experiment="RESNET-E1", repeat=1)["runs"][0]
            # Without final-model-registry.json and without explicit_config -> MUST fail closed!
            with self.assertRaisesRegex(FileNotFoundError, "refusing to silently substitute a pilot recipe"):
                load_registered_recipe(entry, run_dir)

            # With registered recipe -> returns exact recorded recipe, rejects mismatched explicit config.
            fake_cfg = Path(tmp) / "approved_resnet50.json"
            base_cfg = json.loads((ROOT / "configs" / "resnet50_adaptive.json").read_text(encoding="utf-8"))
            fake_cfg.write_text(json.dumps(base_cfg), encoding="utf-8")
            fake_ckpt = Path(tmp) / "best.pt"
            fake_ckpt.write_bytes(b"pt")
            post = {"completed_verified": True, "final_checkpoint": str(fake_ckpt), "best_sha256": digest(fake_ckpt), "stages": {}}
            _register_final_model(entry, run_dir, post, [], recipe_path=fake_cfg, recipe_sha256=json_digest(base_cfg))

            p_out, _c, sha_out, _reg = load_registered_recipe(entry, run_dir)
            self.assertEqual(p_out, fake_cfg.resolve())
            self.assertEqual(sha_out, json_digest(base_cfg))

            alt_cfg = Path(tmp) / "wrong_resnet50.json"
            alt_data = {**base_cfg, "training": {**base_cfg["training"], "weight_decay": 0.0005}}
            alt_cfg.write_text(json.dumps(alt_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees with registered production recipe"):
                load_registered_recipe(entry, run_dir, explicit_config=alt_cfg)

    def test_05_preflight_rejects_stale_or_missing_approval_files(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            data = t / "dataset.json"
            data.write_text("{}", encoding="utf-8")
            rcpt = t / "receipt.json"
            rcpt.write_text("{}", encoding="utf-8")
            bank = t / "bank.json"
            bank.write_text('{"buckets":[[192,256]]}', encoding="utf-8")
            appr_map = t / "appr_map.json"
            write_json(appr_map, {"train:RESNET-E1": {"path": str(t / "nonexistent.json"), "sha256": "0" * 64}})
            entry = plan_study(experiment="RESNET-E1", repeat=1)["runs"][0]
            args = SimpleNamespace(
                run_dir=t / "runs", data=data, receipt=rcpt, bucket_bank=bank, noise_atlas=None,
                resource_report=None, annotation_policy=None, approval_map=appr_map, config=None,
            )
            pf = preflight_selection(args, [entry], allow_dirty_repo=True)
            self.assertFalse(pf["passed"])
            self.assertTrue(any("approval file does not exist" in b for b in pf["blockers"]))

            # Stage approval schema differs cleanly for vit vs dinov3 vs siglip2 vs resnet50.
            dummy_cfg = {"resampling": "bicubic", "mean": [0.5] * 3, "std": [0.5] * 3,
                         "augmentation_policy": "reference", "known_acceptance": 0.95,
                         "sampler": {"mode": "class_balanced"}}
            exp_vit = _expected_stage_approval(
                plan_study(experiment="VIT-E1")["runs"][0], "supcon_stage1",
                cfg=dummy_cfg, commit="c" * 40, cohort_identity={"sampling": "matched_instance_exposures"},
                receipt_sha="r" * 64, resource_report_path=None, annotation_policy_path=None,
            )
            self.assertEqual(exp_vit["sampling"], "class_balanced")
            self.assertIn("input_policy", exp_vit)
            exp_dino = _expected_stage_approval(
                plan_study(experiment="DINOV3-E1")["runs"][0], "linear_probe",
                cfg=dummy_cfg, commit="c" * 40, cohort_identity={"sampling": "matched_instance_exposures"},
                receipt_sha="r" * 64, resource_report_path=None, annotation_policy_path=None,
            )
            self.assertEqual(exp_dino["stage"], "linear:gram")
            self.assertEqual(exp_dino["initialization"], "frozen_ema_teacher:gram")

    def test_relocated_acquisition_paths_preserve_original_manifest_identity(self):
        from standard_vit.study import relocated_acquisition_config
        from standard_vit.evidence import acquisition_evidence
        from unittest.mock import patch

        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            old = base / "missing-source"
            copied = base / "copied"
            config = {"download_root": str(old / "downloads"),
                      "verified_inventory": str(old / "inventory" / "verified.json")}
            from standard_vit.evidence import ACQUISITION
            for key, (name, _, _) in ACQUISITION.items():
                config[key] = str(old / "downloads" / "completed" / name)
            config["validation_xml"] = str(base / "absent-external" / "val.tgz")
            runtime = relocated_acquisition_config(config, copied)
            self.assertFalse(old.exists())
            self.assertEqual(Path(runtime["verified_inventory"]), copied / "inventory" / "verified.json")
            self.assertEqual(Path(runtime["validation_xml"]), copied / "external" / ACQUISITION["validation_xml"][0])
            small = {key: (name, 3, md5) for key, (name, _, md5) in ACQUISITION.items()}
            manifest = {}
            inventory = {"sha256": {key: "a" * 64 for key in small}}
            for key, (name, size, md5) in small.items():
                file = Path(runtime[key])
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"abc")
                manifest[name] = {"status": "complete", "expected_bytes": size, "current_bytes": size,
                                  "md5": md5, "final_path": config[key]}
            manifest_path = Path(runtime["download_root"]) / "download_manifest.json"
            write_json(manifest_path, manifest)
            with patch("standard_vit.evidence.ACQUISITION", small):
                actual, archives = acquisition_evidence(runtime, inventory, original_config=config)
                self.assertEqual(actual, manifest_path)
                self.assertEqual(set(archives), set(small))
                manifest[small["train_archive"][0]]["final_path"] = runtime["train_archive"]
                write_json(manifest_path, manifest)
                with self.assertRaisesRegex(ValueError, "Acquisition manifest"):
                    acquisition_evidence(runtime, inventory, original_config=config)

    def test_acquisition_provenance_is_lexical(self):
        from standard_vit.evidence import ACQUISITION, acquisition_evidence
        from standard_vit.study import relocated_acquisition_config

        with TemporaryDirectory() as tmp:
            target = Path(tmp).resolve()
            original = target / "unavailable"
            config = {"download_root": str(original / "downloads"),
                      "verified_inventory": str(original / "inventory/verified.json")}
            inventory = {"sha256": {}}
            manifest = {}
            references = {}
            for key, (name, _, md5) in ACQUISITION.items():
                relative = Path("external" if key == "validation_xml" else "downloads/completed") / name
                config[key] = str(original / relative)
                file = target / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"x")
                inventory["sha256"][key] = digest(file)
                references[key] = (name, 1, md5)
                manifest[name] = {"final_path": config[key], "md5": md5, "status": "complete",
                                  "current_bytes": 1, "expected_bytes": 1}
            write_json(target / "downloads/download_manifest.json", manifest)
            resolve = Path.resolve

            def guarded(path, *args, **kwargs):
                if path.is_relative_to(original):
                    raise AssertionError("Source resolution attempted")
                return resolve(path, *args, **kwargs)

            with patch.object(Path, "resolve", guarded), patch("standard_vit.evidence.ACQUISITION", references):
                runtime = relocated_acquisition_config(config, target)
                _, paths = acquisition_evidence(runtime, inventory, original_config=config)
                self.assertTrue(all(path.is_relative_to(target) for path in paths.values()))
                config["train_archive"] = str(original / "other" / paths["train_archive"].name)
                with self.assertRaisesRegex(ValueError, "does not verify"):
                    acquisition_evidence(runtime, inventory, original_config=config)

    def test_06_nvme_relocation_contract_valid_and_tamper_rejections(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            orig, dest, cfg_path, _sig = _make_minimal_relocation_fixture(base)
            reloc_path = base / "relocation_receipt.json"
            payload = publish_relocation_receipt(
                original_root=orig, destination_root=dest, production_config_path=cfg_path,
                output_path=reloc_path, deep=True,
            )
            reloc_sha = digest_file(reloc_path)
            production = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            repro = json.loads((dest / REPRO).read_text(encoding="utf-8"))
            # Original provenance MUST still record orig root (never rewritten to dest!).
            self.assertEqual(Path(repro["root"]).resolve(), orig.resolve())
            self.assertEqual(payload["original_root"], str(orig.resolve()))
            self.assertEqual(payload["destination_root"], str(dest.resolve()))

            # An available source must never be probed, even for a cross-check.
            original_resolve = Path.resolve
            original_stat = Path.stat

            def guard_source(method):
                def guarded(path, *args, **kwargs):
                    if path == orig or orig in path.parents:
                        raise AssertionError(f"Unexpected source access: {path}")
                    return method(path, *args, **kwargs)
                return guarded

            with patch.object(Path, "resolve", guard_source(original_resolve)), \
                    patch.object(Path, "stat", guard_source(original_stat)):
                ok = validate_relocation_evidence(
                    reloc_path, trusted_sha256=reloc_sha, production_config_path=cfg_path,
                    production=production, bbox_root=dest / BBOX, foreground_root=dest / FG,
                    repro_manifest=repro, integrity_report_path=dest / FG / "reports" / "DATASET_INTEGRITY_REPORT.md",
                    deep=True,
                )
            self.assertTrue(ok["verified"])

            copied_cfg = base / "copied.yaml"
            copied_cfg.write_bytes(cfg_path.read_bytes())
            cfg_path.unlink()
            cfg_path = copied_cfg
            self.assertTrue(validate_relocation_evidence(
                reloc_path, trusted_sha256=reloc_sha, production_config_path=cfg_path,
                production=production, bbox_root=dest / BBOX, foreground_root=dest / FG,
                repro_manifest=repro, integrity_report_path=dest / FG / "reports" / "DATASET_INTEGRITY_REPORT.md",
            )["verified"])

            # 1) Wrong trusted SHA-256 fails closed.
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                validate_relocation_evidence(
                    reloc_path, trusted_sha256="f" * 64, production_config_path=cfg_path,
                    production=production, bbox_root=dest / BBOX, foreground_root=dest / FG,
                    repro_manifest=repro, integrity_report_path=dest / FG / "reports" / "DATASET_INTEGRITY_REPORT.md",
                )

            # 2) Wrong destination root fails closed.
            with self.assertRaisesRegex(ValueError, "does not match verified relocation destination_bbox_root"):
                validate_relocation_evidence(
                    reloc_path, trusted_sha256=reloc_sha, production_config_path=cfg_path,
                    production=production, bbox_root=orig / BBOX, foreground_root=dest / FG,
                    repro_manifest=repro, integrity_report_path=dest / FG / "reports" / "DATASET_INTEGRITY_REPORT.md",
                )

            # 3) Altered repro["root"] pretending data was built on dest fails closed.
            fake_repro = {**repro, "root": str(dest.resolve())}
            with self.assertRaisesRegex(ValueError, "root was altered"):
                validate_relocation_evidence(
                    reloc_path, trusted_sha256=reloc_sha, production_config_path=cfg_path,
                    production=production, bbox_root=dest / BBOX, foreground_root=dest / FG,
                    repro_manifest=fake_repro, integrity_report_path=dest / FG / "reports" / "DATASET_INTEGRITY_REPORT.md",
                )

            # 4) Tampered destination file content fails closed under deep=True.
            (dest / FG / "images/train/n01/s1__box_00.png").write_bytes(b"TAMPERED")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                validate_relocation_evidence(
                    reloc_path, trusted_sha256=reloc_sha, production_config_path=cfg_path,
                    production=production, bbox_root=dest / BBOX, foreground_root=dest / FG,
                    repro_manifest=repro, integrity_report_path=dest / FG / "reports" / "DATASET_INTEGRITY_REPORT.md",
                    deep=True,
                )

            # 5) Tampered construction_complete.json fails closed even when deep=False.
            (dest / CONSTRUCTION_RECEIPT).write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing or tampered"):
                validate_relocation_evidence(
                    reloc_path, trusted_sha256=reloc_sha, production_config_path=cfg_path,
                    production=production, bbox_root=dest / BBOX, foreground_root=dest / FG,
                    repro_manifest=repro, integrity_report_path=dest / FG / "reports" / "DATASET_INTEGRITY_REPORT.md",
                    deep=False,
                )


if __name__ == "__main__":
    unittest.main()
