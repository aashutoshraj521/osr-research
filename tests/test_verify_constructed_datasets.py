"""Tests for scripts/verify_constructed_datasets.py (§23 post-construction audit)."""

from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_MOD_PATH = REPO_ROOT / "scripts" / "verify_constructed_datasets.py"
_SPEC = importlib.util.spec_from_file_location("_verify_constructed_datasets", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
verify_constructed_datasets = _MOD.verify_constructed_datasets


class VerifyConstructedDatasetsTests(unittest.TestCase):
    def test_smoke_v12_passes_full_integrity_and_reconciliation(self):
        smoke_root = Path("D:/OSR-Datasets-v1.2/smoke-v1.2")
        cfg_path = Path("D:/osr_v12.yaml")
        if not smoke_root.is_dir() or not cfg_path.is_file():
            self.skipTest("D:/OSR-Datasets-v1.2/smoke-v1.2 or D:/osr_v12.yaml not present")

        report = verify_constructed_datasets(
            config_path=cfg_path,
            smoke=True,
            full_pixel_check=True,
        )
        self.assertTrue(report["passed"], msg=report["errors"])
        self.assertEqual(report["status"], "SMOKE_VERIFIED")
        self.assertEqual(report["stored_original_sources"], 5)
        self.assertEqual(report["bounding_boxes_processed"], 7)
        self.assertEqual(report["successful_nonempty_foreground_instances"], 7)
        self.assertEqual(report["empty_or_rejected_foreground_instances"], 0)
        self.assertEqual(report["integrity_checks"]["png_mask_errors"], 0)
        self.assertEqual(report["integrity_checks"]["centering_errors"], 0)
        self.assertEqual(report["integrity_checks"]["non_black_outside_mask_errors"], 0)
        self.assertEqual(report["multi_instance_source_histogram"], {"1": 3, "2": 2})

    def test_production_mode_fails_closed_when_incomplete(self):
        smoke_root = Path("D:/OSR-Datasets-v1.2/smoke-v1.2")
        cfg_path = Path("D:/osr_v12.yaml")
        if not smoke_root.is_dir() or not cfg_path.is_file():
            self.skipTest("D:/OSR-Datasets-v1.2/smoke-v1.2 or D:/osr_v12.yaml not present")

        # Passing smoke tree without --smoke must fail production count reconciliation (5 < 573036)
        report = verify_constructed_datasets(
            config_path=cfg_path,
            dataset_root=smoke_root,
            smoke=False,
            full_pixel_check=True,
        )
        self.assertFalse(report["passed"])
        self.assertEqual(report["status"], "INCOMPLETE_OR_FAILED")
        self.assertTrue(any("573036" in e or "672578" in e for e in report["errors"]))

    def test_detects_missing_metadata_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.yaml"
            cfg.write_text(f"destination: {tmp}\nsmoke_dir: smoke-v1.2\n", encoding="utf-8")
            report = verify_constructed_datasets(config_path=cfg, smoke=True)
            self.assertFalse(report["passed"])
            self.assertEqual(report["status"], "INCOMPLETE_OR_MISSING")
            self.assertGreaterEqual(len(report["errors"]), 1)

    def test_detects_corrupted_foreground_png(self):
        smoke_root = Path("D:/OSR-Datasets-v1.2/smoke-v1.2")
        cfg_path = Path("D:/osr_v12.yaml")
        if not smoke_root.is_dir() or not cfg_path.is_file():
            self.skipTest("D:/OSR-Datasets-v1.2/smoke-v1.2 or D:/osr_v12.yaml not present")

        with tempfile.TemporaryDirectory() as tmp:
            copy_root = Path(tmp) / "smoke-v1.2"
            shutil.copytree(smoke_root, copy_root)
            # Corrupt one PNG byte inside ImageNet-Instance-Foreground
            pngs = list((copy_root / "ImageNet-Instance-Foreground" / "images").rglob("*.png"))
            self.assertGreater(len(pngs), 0)
            pngs[0].write_bytes(b"corrupted")
            report = verify_constructed_datasets(
                config_path=cfg_path,
                dataset_root=copy_root,
                smoke=True,
                full_pixel_check=True,
            )
            self.assertFalse(report["passed"])
            self.assertGreater(report["integrity_checks"]["png_mask_errors"], 0)


if __name__ == "__main__":
    unittest.main()
