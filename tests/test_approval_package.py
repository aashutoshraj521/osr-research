"""Evidence boundaries for the read-only Q8 draft builder."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_approval_package import (
    DEFAULT_PILOT_SPECS, _pilot_evidence, _verify_dino_arm, dinov3_schedules,
    json_digest, load_dinov3_config, write_json,
)


class ApprovalEvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.identity = {"cohort": "a" * 64}
        self.key = "vit:supcon_stage1"
        self.spec = DEFAULT_PILOT_SPECS[self.key]

    def test_missing_ledger_and_stage_have_no_measured_hours(self):
        measured, stages, snapshot = _pilot_evidence(self.path, self.identity, DEFAULT_PILOT_SPECS)
        self.assertFalse(measured)
        self.assertEqual(len(stages), 11)
        self.assertTrue(all(item["status"] == "missing" for item in stages.values()))
        self.assertIsNone(snapshot["recorded_gpu_hours"])
        self.assertEqual(snapshot["ledger_status"], "missing")

    def test_corrected_arm_requires_matching_parent_and_actual_group_rates(self):
        config = load_dinov3_config(Path(__file__).resolve().parents[1] / "configs/dinov3.json")
        config["optimizer"]["warmup_steps"] = 0
        peak = dinov3_schedules(config, 0, 1)["lr"]
        diag = {"count": 32, "mean_unit_feature_std": 0.01, "effective_rank": 3.0,
                "near_zero_norm_fraction": 0.0, "collapse_warning": False}
        rates = {"update": 0, "scheduled_lr": peak, "optimizer_group_lrs": [peak, 0.0]}
        row = {"eq_epoch": 1, "optimizer_updates": 1, "samples": 32, "physical_batch_size": 16,
               "accumulation": 2, "lr_history": [rates], "grad_norms": [1.0], "val_knn_bal_acc": 0.5,
               "images_per_second": 5.0, "peak_allocated_bytes": 10, "peak_reserved_bytes": 20,
               "total_loss": 1.0, "koleo_loss": 1.0, "dino_loss": 1.0, "ibot_loss": 1.0,
               "gram_loss": 1.0, "collapse_val": diag, "collapse_ref": diag}
        run = {"condition": "original", "diverged": False, "history": [row],
               "physical_batch_size": 16, "accumulation": 2, "initial_sha256": "init",
               "parent_sha256": "ssl", "base_lr": 0.001, "lr": peak, "effective_peak_lr": peak,
               "optimizer_groups": [{"lr_multiplier": 1, "last_layer": False},
                                    {"lr_multiplier": 1, "last_layer": True}]}
        args = (run, config, "dinov3:gram", "original", 16, 1.0, 1,
                {"train_samples": 32, "validation_samples": 32}, "ssl", "init")
        _verify_dino_arm(*args)
        run["parent_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "Invalid corrected arm"):
            _verify_dino_arm(*args)
        run["parent_sha256"] = "ssl"
        rates["optimizer_group_lrs"][0] = peak * (32 / 1024) ** 0.5
        with self.assertRaisesRegex(ValueError, "applied LR mismatch"):
            _verify_dino_arm(*args)

    def test_partial_stage_cannot_supply_lr_or_loss_threshold(self):
        selection = {"selected_lr": 0.000125, "selected_lr_multiplier": 0.5,
                     "min_delta_calibration": {"calibrated_min_delta": 0.02}}
        write_json(self.path / "pilot_summary.json", {
            "dataset_identity_sha256": json_digest(self.identity),
            "unknown_test_used": False, "production_runs_modified": False,
            "stages": {self.key: selection},
        })
        write_json(self.path / "budget_ledger.json", {
            "consumed_gpu_seconds": 90,
            "entries": [{"label": self.key + ":foreground:lr_0.5x:screen", "seconds": 90}],
        })
        stage = self.path / "vit_supcon_stage1"
        stage.mkdir()
        write_json(stage / "pilot_results.json", {
            "stage_key": self.key, "spec": self.spec, "summary": selection, "runs": {},
        })
        measured, stages, snapshot = _pilot_evidence(self.path, self.identity, DEFAULT_PILOT_SPECS)
        self.assertNotIn(self.key, measured)
        self.assertEqual(stages[self.key]["status"], "partial")
        self.assertIsNone(stages[self.key]["measured_selection"])
        self.assertEqual(stages[self.key]["recorded_gpu_hours"], 0.025)
        self.assertEqual(snapshot["recorded_gpu_hours"], 0.025)
        self.assertIsNone(stages["dinov3:ssl"]["recorded_gpu_hours"])

    def test_mismatched_cohort_is_not_measured(self):
        summary = {"selected_lr": 0.000125}
        write_json(self.path / "pilot_summary.json", {
            "dataset_identity_sha256": json_digest({"cohort": "other"}),
            "unknown_test_used": False, "production_runs_modified": False,
            "stages": {self.key: summary},
        })
        stage = self.path / "vit_supcon_stage1"
        stage.mkdir()
        write_json(stage / "pilot_results.json", {
            "stage_key": self.key, "spec": self.spec, "summary": summary,
        })
        measured, stages, snapshot = _pilot_evidence(self.path, self.identity, DEFAULT_PILOT_SPECS)
        self.assertFalse(snapshot["summary_identity_matches"])
        self.assertFalse(measured)
        self.assertEqual(stages[self.key]["status"], "partial")
        self.assertIn("Cohort", stages[self.key]["gap"])
