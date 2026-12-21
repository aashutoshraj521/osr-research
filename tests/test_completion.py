"""Fault injection at the durable production completion boundary."""
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from completion import (CONSTRUCTION_RECEIPT, REQUIRED_FILES, REPRO, SIGNATURE_KEYS,
                        atomic_json, digest_file, provenance_signature, publish_construction,
                        read_construction)
import build_supervisor


class CompletionTests(unittest.TestCase):
    def test_receipt_requires_compaction_and_detects_stale_or_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in REQUIRED_FILES:
                if rel == "state.sqlite":
                    continue
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture", encoding="utf8")
            for rel in ("ImageNet-BBox/images/validation/w/id.JPEG", "ImageNet-BBox/annotations/validation/id.xml",
                        "ImageNet-Instance-Foreground/images/validation/w/id__box_00.png"):
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"sample")
            repro = dict.fromkeys(SIGNATURE_KEYS, "fixture")
            repro.update(smoke=False, root=str(root), counts={"eligible": 1, "valid_boxes": 1, "extracted": 1, "failed": 0})
            signature = provenance_signature(repro)
            run_id = f"run_prod_{signature[:12]}"
            repro["run_id"] = run_id
            atomic_json(root / REPRO, repro)
            with sqlite3.connect(root / "state.sqlite") as db:
                db.execute("CREATE TABLE signature(value TEXT)")
                db.execute("INSERT INTO signature VALUES (?)", (signature,))
                db.execute("CREATE TABLE instances(mask_packed BLOB)")
                db.execute("INSERT INTO instances VALUES (?)", (b"pending",))
            db.close()
            self.assertFalse(build_supervisor._is_build_complete_on_disk(root, signature)[0])
            with self.assertRaisesRegex(ValueError, "uncompacted"):
                publish_construction(root, signature)
            with sqlite3.connect(root / "state.sqlite") as db:
                db.execute("UPDATE instances SET mask_packed=NULL")
            db.close()
            stale_part = root / "ImageNet-Instance-Foreground/images/validation/w/id__box_00.png.part"
            stale_part.write_bytes(b"uncommitted replacement")
            publish_construction(root, signature, expected_counts=(1, 1))
            self.assertFalse(stale_part.exists())
            self.assertTrue(build_supervisor._is_build_complete_on_disk(root, signature)[0])
            self.assertFalse(build_supervisor._is_build_complete_on_disk(root, "0" * 64)[0])
            report_path = root / "verification.json"
            atomic_json(report_path, {"passed": True, "smoke": False, "run_id": run_id,
                                     "status": "PRODUCTION_COMPLETE_AND_VERIFIED", "integrity_checks": {"mode": "full"},
                                     "construction_receipt_sha256": digest_file(root / CONSTRUCTION_RECEIPT),
                                     "verifier_sha256": digest_file(build_supervisor.REPO_ROOT / "scripts/verify_constructed_datasets.py")})
            self.assertTrue(build_supervisor._verification_current(root, report_path, run_id))
            png = root / "ImageNet-Instance-Foreground/images/validation/w/id__box_00.png"
            before = png.stat()
            png.write_bytes(b"tamper")
            os.utime(png, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertFalse(build_supervisor._is_build_complete_on_disk(root, signature)[0])
            png.unlink()
            self.assertFalse(build_supervisor._is_build_complete_on_disk(root, signature)[0])
            png.write_bytes(b"new sample")
            publish_construction(root, signature)
            self.assertFalse(build_supervisor._verification_current(root, report_path, run_id))
            manifest = root / "ImageNet-BBox/metadata/bounding_box_manifest.parquet"
            manifest.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                read_construction(root, signature)
            (root / CONSTRUCTION_RECEIPT).unlink()
            self.assertFalse(build_supervisor._is_build_complete_on_disk(root, signature)[0])

    def test_two_reports_cannot_certify_construction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_json(root / REPRO, {"smoke": False, "counts": {"failed": 0}})
            (root / "ImageNet-Instance-Foreground/reports/DATASET_INTEGRITY_REPORT.md").write_text("# Production — checks passed", encoding="utf8")
            self.assertFalse(build_supervisor._is_build_complete_on_disk(root, "a" * 64)[0])


if __name__ == "__main__":
    unittest.main()
