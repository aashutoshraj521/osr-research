"""Evidence boundaries for the read-only Q8 draft builder."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_approval_package import DEFAULT_PILOT_SPECS, _pilot_evidence, json_digest, write_json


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
