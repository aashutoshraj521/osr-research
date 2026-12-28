"""Focused CPU unit tests for 11-stage batch-size calibration logic & safety gates."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import importlib.util
import sys
import torch

_CAL_MOD = Path(__file__).resolve().parents[1] / "src" / "experiments" / "calibration.py"
if "experiments.calibration" not in sys.modules:
    import experiments
    if str(_CAL_MOD.parent) not in experiments.__path__:
        experiments.__path__.append(str(_CAL_MOD.parent))

from experiments.calibration import (
    FINAL_MEASUREMENT,
    PROVISIONAL_MEASUREMENT,
    STAGE_SPECS,
    candidate_batch_sizes,
    estimate_training_durations,
    load_stage_config,
    select_candidate,
    validate_final_gate,
    validate_for_production_approval,
    validate_shape_for_stage,
)


class BatchCalibrationUnitTests(unittest.TestCase):
    def test_covers_all_eleven_stages(self):
        self.assertEqual(len(STAGE_SPECS), 11)
        keys = {s["stage_key"] for s in STAGE_SPECS}
        self.assertEqual(
            keys,
            {
                "resnet50:train",
                "vit:supcon_stage1",
                "vit:linear_probe",
                "hiera:mae_pretrain",
                "hiera:finetune",
                "dinov3:ssl",
                "dinov3:gram",
                "dinov3:linear_probe",
                "convnextv2:fcmae_pretrain",
                "convnextv2:finetune",
                "siglip2:finetune",
            },
        )

    def test_resnet_candidates_divide_all_phases(self):
        _, cfg = load_stage_config("resnet50:train")
        plan = candidate_batch_sizes("resnet50:train", cfg, max_candidate=256)
        self.assertEqual(plan["baseline"], 32)
        self.assertEqual(plan["effective_targets"], [256, 512, 1024])
        for b in plan["candidates"]:
            for target in (256, 512, 1024):
                self.assertEqual(target % b, 0)
        self.assertIn(128, plan["candidates"])
        self.assertIn(256, plan["candidates"])

    def test_dinov3_koleo_and_linear_constraints(self):
        _, cfg = load_stage_config("dinov3:ssl")
        ssl = candidate_batch_sizes("dinov3:ssl", cfg)
        gram = candidate_batch_sizes("dinov3:gram", cfg)
        lin = candidate_batch_sizes("dinov3:linear_probe", cfg)
        lin_exp = candidate_batch_sizes("dinov3:linear_probe", cfg, allow_linear_accumulation=True)
        self.assertNotIn(1, ssl["candidates"])
        self.assertEqual(ssl["candidates"], [2, 4, 8, 16, 32])
        self.assertEqual(gram["candidates"], [2, 4, 8, 16, 32])
        self.assertEqual(lin["candidates"], [16])
        self.assertEqual(lin_exp["candidates"], [1, 2, 4, 8, 16])

    def test_vit_supcon_min_batch_and_objective_flag(self):
        _, cfg = load_stage_config("vit:supcon_stage1")
        plan = candidate_batch_sizes("vit:supcon_stage1", cfg)
        self.assertNotIn(1, plan["candidates"])
        self.assertEqual(plan["baseline"], 32)
        self.assertIn(32, plan["candidates"])
        rows = [
            {"micro_batch_size": 32, "accumulation": 4, "effective_batch_size": 128, "status": "ok", "finite_loss": True, "finite_grads": True, "amp_overflows": 0, "images_per_second": 100.0, "headroom_fraction_total": 0.40, "remaining_vram_bytes": 1000},
            {"micro_batch_size": 64, "accumulation": 2, "effective_batch_size": 128, "status": "ok", "finite_loss": True, "finite_grads": True, "amp_overflows": 0, "images_per_second": 125.0, "headroom_fraction_total": 0.25, "remaining_vram_bytes": 1000},
        ]
        sel = select_candidate(rows, baseline_b=32, stage_key="vit:supcon_stage1", provisional=False)
        self.assertEqual(sel["selected_micro_batch_size"], 64)
        self.assertIn("supcon_2b_x_2b_similarity_matrix_and_grouping_change_requires_objective_review", sel["review_flags"])

    def test_select_candidate_prefers_smaller_within_5pct_and_enforces_headroom(self):
        rows = [
            {"micro_batch_size": 16, "accumulation": 8, "effective_batch_size": 128, "status": "ok", "finite_loss": True, "finite_grads": True, "amp_overflows": 0, "images_per_second": 96.0, "headroom_fraction_total": 0.60, "remaining_vram_bytes": 1000},
            {"micro_batch_size": 32, "accumulation": 4, "effective_batch_size": 128, "status": "ok", "finite_loss": True, "finite_grads": True, "amp_overflows": 0, "images_per_second": 100.0, "headroom_fraction_total": 0.40, "remaining_vram_bytes": 1000},
            {"micro_batch_size": 64, "accumulation": 2, "effective_batch_size": 128, "status": "ok", "finite_loss": True, "finite_grads": True, "amp_overflows": 0, "images_per_second": 140.0, "headroom_fraction_total": 0.12, "remaining_vram_bytes": 500},
            {"micro_batch_size": 128, "accumulation": 1, "effective_batch_size": 128, "status": "oom", "oom": True},
        ]
        sel = select_candidate(rows, baseline_b=32, stage_key="hiera:finetune", provisional=False)
        self.assertEqual(sel["selected_micro_batch_size"], 16)
        self.assertTrue(sel["preferred_smaller_within_5pct"])
        self.assertAlmostEqual(sel["speedup_vs_baseline_pct"], -4.0, places=5)

    def test_select_candidate_rejects_nonfinite_and_amp_overflow(self):
        rows = [
            {"micro_batch_size": 8, "accumulation": 4, "effective_batch_size": 32, "status": "nonfinite", "finite_loss": False, "finite_grads": True, "amp_overflows": 0, "images_per_second": 50.0, "headroom_fraction_total": 0.50, "remaining_vram_bytes": 100},
            {"micro_batch_size": 16, "accumulation": 2, "effective_batch_size": 32, "status": "ok", "finite_loss": True, "finite_grads": True, "amp_overflows": 1, "images_per_second": 80.0, "headroom_fraction_total": 0.50, "remaining_vram_bytes": 100},
        ]
        sel = select_candidate(rows, baseline_b=8, stage_key="siglip2:finetune", provisional=False)
        self.assertIsNone(sel["selected_micro_batch_size"])

    def test_stride_validation(self):
        self.assertEqual(validate_shape_for_stage("hiera:mae_pretrain", (256, 384)), (256, 384))
        with self.assertRaises(ValueError):
            validate_shape_for_stage("hiera:mae_pretrain", (240, 224))
        with self.assertRaises(ValueError):
            validate_shape_for_stage("convnextv2:fcmae_pretrain", (32, 32))
        self.assertEqual(validate_shape_for_stage("vit:supcon_stage1", (240, 224)), (240, 224))

    def test_provisional_cannot_pass_production_approval(self):
        with self.assertRaisesRegex(ValueError, "Provisional"):
            validate_for_production_approval({
                "provisional": True,
                "measurement": PROVISIONAL_MEASUREMENT,
                "approved": True,
            })
        with self.assertRaisesRegex(ValueError, "approved=true"):
            validate_for_production_approval({
                "provisional": False,
                "measurement": FINAL_MEASUREMENT,
                "approved": False,
            })

    def test_final_gate_rejects_unapproved_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for name, payload in (
                ("dataset.json", {"ok": True}),
                ("receipt.json", {"status": "verified"}),
                ("manifest.json", {"approved": False}),
                ("bank.json", {"buckets": [[224, 224]]}),
                ("atlas.json", {"ok": True}),
            ):
                (d / name).write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not approved"):
                validate_final_gate(
                    dataset_json=d / "dataset.json",
                    dataset_receipt=d / "receipt.json",
                    class_manifest=d / "manifest.json",
                    bucket_bank=d / "bank.json",
                    noise_atlas=d / "atlas.json",
                )
            (d / "manifest.json").write_text(json.dumps({"approved": True}), encoding="utf-8")
            digests = validate_final_gate(
                dataset_json=d / "dataset.json",
                dataset_receipt=d / "receipt.json",
                class_manifest=d / "manifest.json",
                bucket_bank=d / "bank.json",
                noise_atlas=d / "atlas.json",
            )
            self.assertEqual(
                set(digests.keys()),
                {"dataset_json", "dataset_receipt", "class_manifest", "bucket_bank", "noise_atlas", "receipt_kind"},
            )
            self.assertEqual(digests["receipt_kind"], "dataset_receipt_verified")

    def test_duration_estimation_handles_epochs_and_steps(self):
        summaries = {
            "resnet50:train": {
                "baseline": {"budget_kind": "epochs", "budget_value": 90, "effective_batch_size": 256},
                "selection": {"selected_images_per_second": 100.0, "baseline_images_per_second": 80.0},
            },
            "dinov3:ssl": {
                "baseline": {"budget_kind": "steps", "budget_value": 1000, "effective_batch_size": 32},
                "selection": {"selected_images_per_second": 10.0, "baseline_images_per_second": 10.0},
            },
        }
        est = estimate_training_durations(summaries, known_train_count=1000, conditions_per_arch=5, provisional=True)
        self.assertAlmostEqual(est["stages"]["resnet50:train"]["selected_single_condition_hours"], 90000 / 100 / 3600, places=6)
        self.assertAlmostEqual(est["stages"]["dinov3:ssl"]["selected_single_condition_hours"], 32000 / 10 / 3600, places=6)
        self.assertEqual(est["stages"]["hiera:mae_pretrain"]["status"], "unmeasured")


if __name__ == "__main__":
    unittest.main()
