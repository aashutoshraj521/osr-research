"""Focused tests for Section 3 launch integration gaps in run_study.py and train_queue.py."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (str(SCRIPTS), str(SRC)):
    if p in sys.path:
        sys.path.remove(p)
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))

import run_study
from standard_vit.repro import digest, json_digest, write_json


def _load_train_queue():
    spec = importlib.util.spec_from_file_location("train_queue_under_test", SCRIPTS / "train_queue.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LaunchIntegrationTests(unittest.TestCase):
    def test_preflight_cannot_overwrite_the_bound_queue(self):
        tq = _load_train_queue()
        with tempfile.TemporaryDirectory() as td:
            queue = Path(td) / "sequential_30run_queue.json"
            write_json(queue, tq.build_queue())
            expected = digest(queue)
            report = {"schema": 2, "mode": "no_training_preflight", "passed": False}
            with self.assertRaisesRegex(ValueError, "non-preflight"):
                tq._write_preflight(queue, report)
            self.assertEqual(digest(queue), expected)
            output = queue.with_name("preflight_diagnostic_unapproved.json")
            tq._write_preflight(output, report)
            tq._write_preflight(output, report)
            self.assertEqual(json.loads(output.read_text()), report)

    def test_q8_checks_every_stage_binding_even_when_map_is_rehashed(self):
        tq = _load_train_queue()
        hashes = {arch: arch for arch in tq.APPROVED_QUEUE_ORDER}
        bindings = {"resolved_recipes": hashes, "recipe_files": hashes, "resource_reports": hashes,
                    "checkpoint_policy_sha256": "policy"}
        stages = {key: {"configuration_status": "pending_researcher_review",
                        "stage_options_sha256": key, "runtime_selection": {"stage": key}}
                  for key in tq.STAGES}
        budget = {"bindings": bindings, "stages": stages}
        approvals = {}
        for entry in tq.load_registry()["experiments"].values():
            arch = entry["architecture"]
            for stage in entry["stages"]:
                sid = stage["stage_id"]
                if sid == "cache_text":
                    continue
                row = stages[f"{arch}:{sid}"]
                approvals[run_study._approval_lookup_keys(entry, sid)[0]] = {
                    "configuration_status": row["configuration_status"],
                    "recipe_sha256": arch, "recipe_file_sha256": arch, "resource_report_sha256": arch,
                    "stage_options_sha256": row["stage_options_sha256"],
                    "runtime_selection_sha256": json_digest(row["runtime_selection"]),
                    "checkpoint_policy_sha256": "policy",
                }
        self.assertEqual(tq._verify_stage_bindings(budget, approvals), 55)
        approvals["DINOV3-E4:gram"]["resource_report_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "DINOV3-E4:gram"):
            tq._verify_stage_bindings(budget, approvals)

    def test_verify_resource_report_rejects_mismatched_recipe_hash(self):
        cfg = json.loads((ROOT / "configs" / "dinov3.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            rep = Path(td) / "dinov3_report.json"
            write_json(rep, {"approved": True, "recipe_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "disagrees with resolved dinov3 recipe"):
                run_study._verify_resource_report(rep, cfg, "dinov3", "DINOV3-E1")
            write_json(rep, {"approved": False, "recipe_sha256": json_digest(cfg)})
            with self.assertRaisesRegex(ValueError, "lacks approved=true"):
                run_study._verify_resource_report(rep, cfg, "dinov3", "DINOV3-E1")
            write_json(rep, {"approved": True, "recipe_sha256": json_digest(cfg)})
            self.assertEqual(run_study._verify_resource_report(rep, cfg, "dinov3", "DINOV3-E1"), digest(rep))

    def test_resnet50_resource_report_requires_b1024_adaptive_transitions(self):
        from resnet50.config import ADAPTIVE_DEFAULT, load_config

        cfg = load_config(ADAPTIVE_DEFAULT)
        with tempfile.TemporaryDirectory() as td:
            rep = Path(td) / "resnet50_report.json"
            write_json(
                rep,
                {
                    "approved": True,
                    "recipe_sha256": json_digest(cfg),
                    "gpu_peak_allocated_bytes": 2_000_000_000,
                    "host_peak_rss_bytes": 4_000_000_000,
                    "images_per_second": 455.9,
                    "physical_micro_batch_size": 32,
                    "max_effective_batch_size_tested": 512,
                    "covers_accumulation_transitions": True,
                },
            )
            with self.assertRaisesRegex(ValueError, "1024"):
                run_study._verify_resource_report(rep, cfg, "resnet50", "RESNET-E1")

    def test_train_queue_budget_bindings_fail_closed_on_tamper(self):
        tq = _load_train_queue()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            data = d / "dataset.json"
            cohort = d / "cohort.csv"
            receipt = d / "receipt.json"
            bank = d / "bucket_bank.json"
            atlas = d / "atlas.json"
            appr_map = d / "approval_map.json"
            ann = d / "ann.md"
            rmap = d / "recipes_map.json"
            resmap = d / "res_map.json"
            for p, content in (
                (cohort, "a,b\n"),
                (receipt, "{}"),
                (bank, "{}"),
                (atlas, "{}"),
                (appr_map, "{}"),
                (ann, "policy\n"),
                (rmap, "{}"),
                (resmap, "{}"),
            ):
                p.write_text(content, encoding="utf-8")
            write_json(data, {"cohort": "cohort.csv"})
            pf_verified = {
                "resolved_recipes": {arch: {"recipe_sha256": f"{i}" * 64} for i, arch in enumerate(tq.APPROVED_QUEUE_ORDER)},
                "resource_reports": {arch: {"sha256": f"{i + 1}" * 64} for i, arch in enumerate(tq.APPROVED_QUEUE_ORDER)},
                "siglip2_assets": {"text_cache_fingerprint": "a" * 64, "weights_sha256": "b" * 64},
            }
            valid_budget = {
                "approved": True,
                "q8_production_budget_finalized": True,
                "launch_authorized": True,
                "bindings": {
                    "dataset_sha256": digest(data),
                    "dataset_receipt_sha256": digest(receipt),
                    "cohort_sha256": digest(cohort),
                    "bucket_bank_sha256": digest(bank),
                    "noise_atlas_sha256": digest(atlas),
                    "approval_map_sha256": digest(appr_map),
                    "annotation_policy_sha256": digest(ann),
                    "resolved_recipes": {arch: f"{i}" * 64 for i, arch in enumerate(tq.APPROVED_QUEUE_ORDER)},
                    "resource_reports": {arch: f"{i + 1}" * 64 for i, arch in enumerate(tq.APPROVED_QUEUE_ORDER)},
                    "siglip2_text_cache_fingerprint": "a" * 64,
                    "siglip2_weights_sha256": "b" * 64,
                },
            }
            errs = tq._verify_budget_bindings(
                valid_budget,
                data_path=data, receipt_path=receipt, bucket_bank_path=bank,
                noise_atlas_path=atlas, approval_map_path=appr_map,
                annotation_policy_path=ann, recipes_map_path=rmap,
                resource_reports_map_path=resmap, verified_preflight=pf_verified,
            )
            self.assertEqual(errs, [])
            # Tamper cohort digest binding -> rejected
            bad = json.loads(json.dumps(valid_budget))
            bad["bindings"]["cohort_sha256"] = "f" * 64
            errs2 = tq._verify_budget_bindings(
                bad,
                data_path=data, receipt_path=receipt, bucket_bank_path=bank,
                noise_atlas_path=atlas, approval_map_path=appr_map,
                annotation_policy_path=ann, recipes_map_path=rmap,
                resource_reports_map_path=resmap, verified_preflight=pf_verified,
            )
            self.assertTrue(any("cohort_sha256" in e for e in errs2))

    def test_train_queue_build_queue_includes_required_per_arch_flags(self):
        tq = _load_train_queue()
        q = tq.build_queue(repeat=1)
        by_id = {r["experiment_id"]: r for r in q["runs"]}
        self.assertIn("--annotation-policy", by_id["VIT-E1"]["command_template"])
        self.assertIn("--annotation-policy", by_id["HIERA-E1"]["command_template"])
        self.assertIn("--class-split", by_id["SIGLIP2-E1"]["command_template"])
        self.assertIn("--class-mapping", by_id["SIGLIP2-E1"]["command_template"])
        self.assertIn("--cache-dir", by_id["SIGLIP2-E1"]["command_template"])
        self.assertIn("RESOLVED_RECIPE_RESNET50", by_id["RESNET-E1"]["command_template"])
        self.assertIn("APPROVED_RESOURCE_REPORT_DINOV3", by_id["DINOV3-E1"]["command_template"])

    def test_train_queue_launch_blocks_missing_artifacts(self):
        tq = _load_train_queue()
        with tempfile.TemporaryDirectory() as td:
            ba = Path(td) / "budget.json"
            write_json(ba, {"approved": True, "q8_production_budget_finalized": True, "launch_authorized": True})
            with self.assertRaisesRegex(PermissionError, "missing required artifact"):
                tq.main(["--launch", "--budget-approval", str(ba)])


if __name__ == "__main__":
    unittest.main()
