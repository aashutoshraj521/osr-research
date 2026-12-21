"""Isolated 9-scenario interruption, recovery, corruption, mismatch, and writer.lock tests for schema 1.3.0."""

from __future__ import annotations

import csv
import gc
import hashlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision import HASH, SAM_HASH, torch  # noqa: E402,F401 — import torch before numpy/pyarrow on Windows
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import yaml  # noqa: E402

import build  # noqa: E402
from instance import verify  # noqa: E402
import reports  # noqa: E402
from storage import load_final_sample, load_instance_rgb_and_mask, sha  # noqa: E402

_VERIFIER_SPEC = importlib.util.spec_from_file_location(
    "_verify_constructed_datasets_v13", REPO_ROOT / "scripts" / "verify_constructed_datasets.py"
)
assert _VERIFIER_SPEC is not None and _VERIFIER_SPEC.loader is not None
_VERIFIER_MOD = importlib.util.module_from_spec(_VERIFIER_SPEC)
_VERIFIER_SPEC.loader.exec_module(_VERIFIER_MOD)
verify_constructed_datasets = _VERIFIER_MOD.verify_constructed_datasets


class _StubModels:
    def __init__(self, *args, **kwargs):
        self.predict_calls = 0
        self.filtering_strategy = kwargs.get("filtering_strategy", "C0")
        self.net = None

    def encode(self, rgb):
        return None

    def predict(self, box):
        self.predict_calls += 1
        mask = np.zeros((16, 16), dtype=bool)
        x0, y0, x1, y1 = [int(v) for v in box]
        mask[y0:y1, x0:x1] = True
        return mask, 0.91, 0.93

    def features(self, rgb, lab, order):
        raise AssertionError("C0 or single-component fixture must bypass DINOv2")


def _write_source(img_path: Path, xml_path: Path, sid: str, wnid: str, rgb: np.ndarray, boxes: list[tuple[int, int, int, int]]):
    img_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8)).save(img_path, format="JPEG", quality=95)
    h, w = rgb.shape[:2]
    objs = "".join(
        f"<object><name>{wnid}</name><truncated>0</truncated>"
        f"<bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin><xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>"
        for x0, y0, x1, y1 in boxes
    )
    xml_path.write_text(
        f"<annotation><filename>{sid}.JPEG</filename><size><width>{w}</width><height>{h}</height><depth>3</depth></size>{objs}</annotation>",
        encoding="utf-8",
    )


def _setup_workspace(tmp: Path, *, num_sources: int = 3, boxes_per_source: int = 1):
    src_img_dir = tmp / "src_imgs"
    src_xml_dir = tmp / "src_xml"
    labels_csv = tmp / "labels.csv"
    dest = tmp / "dest"
    smoke_root = dest / "smoke-v1.3-c0"
    smoke_root.mkdir(parents=True, exist_ok=True)
    a = smoke_root / "ImageNet-BBox"
    b = smoke_root / "ImageNet-Instance-Foreground"

    wnid = "n01440764"
    sids = [f"ILSVRC2012_val_{i + 1:08d}" for i in range(num_sources)]
    boxes = [(2 + 2 * j, 3, 8 + 2 * j, 11) for j in range(boxes_per_source)]
    for i, sid in enumerate(sids):
        rgb = np.full((16, 16, 3), 120 + 20 * i, dtype=np.uint8)
        rgb[5:7, 4:6] = 0  # genuine black pixel inside foreground
        _write_source(src_img_dir / f"{sid}.JPEG", src_xml_dir / f"{sid}.xml", sid, wnid, rgb, boxes)

    with labels_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "wnid"])
        for sid in sids:
            w.writerow([sid, wnid])

    repo_dir = tmp / "repo"
    weights_dir = tmp / "weights"
    repo_dir.mkdir(exist_ok=True)
    weights_dir.mkdir(exist_ok=True)

    cfg = {
        "destination": str(dest),
        "train_images": str(tmp / "unused_tr_img"),
        "train_xml": str(tmp / "unused_tr_xml"),
        "validation_images": str(tmp / "unused_val_img"),
        "validation_xml": str(src_xml_dir),
        "devkit": str(tmp / "unused_devkit"),
        "weights": str(weights_dir),
        "repo": str(repo_dir),
        "smoke_images": str(src_img_dir),
        "smoke_labels": str(labels_csv),
        "smoke_ids": sids,
        "smoke_dir": "smoke-v1.3-c0",
        "schema_version": "1.3.0",
        "preprocessing_version": "1.3",
        "component_filtering_strategy": "C0",
        "boundary_expansion_strategy": "D_adapt",
        "schema_path": str(REPO_ROOT / "configs" / "METADATA_SCHEMA.json"),
        "parquet_compression": "zstd",
        "diagnostic_mode": False,
        "source_link_mode": "copy",
        "reproducibility": {"master_seed": 42},
    }
    cfg_path = tmp / "cfg_v13.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    prov = {
        "smoke": True,
        "run_id": "run_smoke_v13recovery01",
        "schema_version": "1.3.0",
        "preprocessing_version": "1.3",
        "component_filtering_strategy": "C0",
        "boundary_expansion_strategy": "D_adapt",
        "parquet_compression": "zstd",
        "config_sha256": sha(cfg_path),
        "schema_sha256": sha(REPO_ROOT / "configs" / "METADATA_SCHEMA.json"),
        "git": "0" * 40,
        "source": {},
        "hq_revision": "e696978d60352dc9a26b12631cd91781502c6546",
        "weights": SAM_HASH,
        "python": "3.12.10",
        "gpu": "test",
        "cuda": "12.8",
        "packages": {},
        "master_seed": 42,
        "rng": "Python MT19937, NumPy MT19937, torch CPU MT19937 / CUDA Philox",
        "derived_seeds": [],
        "seed_v1": "SHA256 compact UTF8 JSON",
        "determinism": "deterministic",
        "decoder": "Pillow EXIF transpose RGB",
        "peer_gt": "unavailable",
        "root": str(smoke_root),
    }

    db = sqlite3.connect(smoke_root / "state.sqlite")
    build._ensure_db_schema(db)
    return cfg, cfg_path, smoke_root, a, b, db, prov, sids


class V13RecoveryAndSafetyTests(unittest.TestCase):
    def test_01_interrupted_source_processing_and_sha_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, _, smoke_root, a, b, db, prov, sids = _setup_workspace(Path(d), num_sources=3)
            try:
                real_ingest = build.ingest
                calls = []

                def flaky_ingest(item, *args, **kwargs):
                    calls.append(item[0])
                    if item[0] == sids[1]:
                        raise OSError("Simulated interruption during source ingestion")
                    return real_ingest(item, *args, **kwargs)

                with patch.object(build, "ingest", side_effect=flaky_ingest):
                    with self.assertRaises(OSError):
                        build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                self.assertEqual(calls, [sids[0], sids[1]])
                # Delete copied JPEG for source 0 to also verify SHA-verified repair without re-ingest
                row0 = json.loads(db.execute("SELECT data FROM sources WHERE id=?", (sids[0],)).fetchone()[0])
                (a / row0["image"]).unlink()

                calls.clear()
                models_seen = []
                with (
                    patch.object(build, "ingest", side_effect=lambda item, *aw, **kw: (calls.append(item[0]), real_ingest(item, *aw, **kw))[1]),
                    patch.object(build, "Models", side_effect=lambda *aw, **kw: models_seen.append(1) or _StubModels()),
                ):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                self.assertNotIn(sids[0], calls)
                self.assertEqual(set(calls), {sids[1], sids[2]})
                self.assertTrue((a / row0["image"]).is_file())
                self.assertEqual(sha(a / row0["image"]), row0["sha"])
                self.assertEqual(pq.read_table(b / "annotations" / "metadata.parquet").num_rows, 3)
            finally:
                db.close()

    def test_02_interrupted_foreground_publication_part_and_missing_png(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, _, smoke_root, a, b, db, prov, sids = _setup_workspace(Path(d), num_sources=2)
            try:
                with patch.object(build, "Models", side_effect=lambda *aw, **kw: _StubModels()):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                # Simulate crash during foreground PNG replacement for instance 1:
                # re-insert stale row without PNG or corrupt/remove final PNG & leave orphan .part PNG
                iid1 = f"{sids[1]}__box_00"
                row1 = json.loads(db.execute("SELECT data FROM instances WHERE id=?", (iid1,)).fetchone()[0])
                fg_rel = Path(row1["meta"]["final_image_path"])
                fg_path = b / fg_rel
                part_path = fg_path.with_suffix(fg_path.suffix + ".part")
                part_path.write_bytes(b"partial-png-bytes")
                fg_path.unlink()

                created = []
                with patch.object(build, "Models", side_effect=lambda *aw, **kw: (created.append(_StubModels()), created[-1])[1]):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                self.assertEqual(len(created), 1)
                self.assertEqual(created[0].predict_calls, 1)
                self.assertFalse(part_path.exists())
                self.assertTrue(fg_path.is_file())
                self.assertEqual(sha(fg_path), row1["meta"]["final_image_sha256"])
            finally:
                db.close()

    def test_03_interrupted_metadata_transaction_recovers_parquet_and_compacts(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, _, smoke_root, a, b, db, prov, _ = _setup_workspace(Path(d), num_sources=2)
            try:
                with (
                    patch.object(build, "Models", side_effect=lambda *aw, **kw: _StubModels()),
                    patch.object(build, "audit", side_effect=RuntimeError("Simulated crash before metadata commit")),
                ):
                    with self.assertRaises(RuntimeError):
                        build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                # Leave an orphan .parquet.part file alongside populated state.sqlite BLOBs
                ann = b / "annotations"
                ann.mkdir(parents=True, exist_ok=True)
                pq_path = ann / "metadata.parquet"
                pq_part = pq_path.with_suffix(pq_path.suffix + ".part")
                pq_part.write_bytes(b"incomplete-parquet")
                self.assertGreater(db.execute("SELECT COUNT(*) FROM instances WHERE mask_packed IS NOT NULL").fetchone()[0], 0)

                models_seen = []
                with patch.object(build, "Models", side_effect=lambda *aw, **kw: models_seen.append(1) or _StubModels()):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                self.assertEqual(len(models_seen), 0)
                self.assertFalse(pq_part.exists())
                self.assertTrue(pq_path.is_file())
                with pq.ParquetFile(pq_path) as pf:
                    self.assertEqual(pf.metadata.num_rows, 2)
                    self.assertEqual(pf.metadata.row_group(0).column(0).compression, "ZSTD")
                self.assertEqual(db.execute("SELECT COUNT(*) FROM instances WHERE mask_packed IS NOT NULL").fetchone()[0], 0)
            finally:
                db.close()

    def test_04_verified_artifact_reuse_zero_model_instantiations(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, _, smoke_root, a, b, db, prov, _ = _setup_workspace(Path(d), num_sources=2)
            try:
                with patch.object(build, "Models", side_effect=lambda *aw, **kw: _StubModels()):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                self.assertEqual(db.execute("SELECT COUNT(*) FROM instances WHERE mask_packed IS NOT NULL").fetchone()[0], 0)
                with patch.object(build, "Models", side_effect=AssertionError("Models must not be instantiated on compacted resume")):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))
                self.assertFalse((smoke_root / "rehydrate_masks.sqlite").exists())
            finally:
                db.close()

    def test_05_resume_after_termination_matches_uninterrupted_control(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            cfg_ctrl, _, root_c, a_c, b_c, db_c, prov_c, _ = _setup_workspace(tmp / "control", num_sources=3, boxes_per_source=2)
            cfg_res, _, root_r, a_r, b_r, db_r, prov_r, sids = _setup_workspace(tmp / "resumed", num_sources=3, boxes_per_source=2)
            try:
                with patch.object(build, "Models", side_effect=lambda *aw, **kw: _StubModels()):
                    build.run(cfg_ctrl, True, root_c, a_c, b_c, db_c, dict(prov_c))

                real_extract = build.extract
                seen = []

                def abort_midway(*args, **kwargs):
                    seen.append(args[4]["instance_id"])
                    if len(seen) == 4:
                        raise SystemExit(99)
                    return real_extract(*args, **kwargs)

                with (
                    patch.object(build, "Models", side_effect=lambda *aw, **kw: _StubModels()),
                    patch.object(build, "extract", side_effect=abort_midway),
                ):
                    with self.assertRaises(SystemExit):
                        build.run(cfg_res, True, root_r, a_r, b_r, db_r, dict(prov_r))

                with patch.object(build, "Models", side_effect=lambda *aw, **kw: _StubModels()):
                    build.run(cfg_res, True, root_r, a_r, b_r, db_r, dict(prov_r))

                # Bit-identical metadata.parquet, PNGs, and splits/*.csv
                pq_c = pq.read_table(b_c / "annotations" / "metadata.parquet").to_pylist()
                pq_r = pq.read_table(b_r / "annotations" / "metadata.parquet").to_pylist()
                self.assertEqual(pq_c, pq_r)
                self.assertEqual(
                    (b_c / "annotations" / "metadata.parquet").read_bytes(),
                    (b_r / "annotations" / "metadata.parquet").read_bytes(),
                )
                pngs_c = sorted(p.relative_to(b_c) for p in (b_c / "images").rglob("*.png"))
                pngs_r = sorted(p.relative_to(b_r) for p in (b_r / "images").rglob("*.png"))
                self.assertEqual(pngs_c, pngs_r)
                for rel in pngs_c:
                    self.assertEqual((b_c / rel).read_bytes(), (b_r / rel).read_bytes())
                for split_name in ("train.csv", "validation.csv"):
                    self.assertEqual(
                        (b_c / "splits" / split_name).read_bytes(),
                        (b_r / "splits" / split_name).read_bytes(),
                    )
            finally:
                db_c.close()
                db_r.close()

    def _run_main_with_cfg(self, cfg_path: Path, cfg: dict, *, hq_rev: str = "e696978d60352dc9a26b12631cd91781502c6546", weights_sha: dict | None = None):
        weights_map = weights_sha or SAM_HASH

        def fake_git(folder, *args):
            if args == ("rev-parse", "HEAD"):
                return hq_rev
            if args == ("status", "--porcelain", "-uno"):
                return ""
            raise AssertionError(f"Unexpected git call: {args}")

        def fake_sha(path):
            p = Path(path)
            if p.name in weights_map:
                return weights_map[p.name]
            return sha(p)

        with (
            patch.object(sys, "argv", ["build.py", "--config", str(cfg_path), "--smoke"]),
            patch.object(build, "initialize"),
            patch.object(build, "git", side_effect=fake_git),
            patch.object(build, "sha", side_effect=fake_sha),
            patch.object(build.torch.cuda, "get_device_name", return_value="MockGPU"),
            patch.object(build, "Models", side_effect=lambda *aw, **kw: _StubModels()),
        ):
            build.main()

    def test_06_config_mismatch_detection_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, cfg_path, smoke_root, _, b, db, _, sids = _setup_workspace(Path(d), num_sources=2)
            db.close()
            self._run_main_with_cfg(cfg_path, cfg)
            before_db = (smoke_root / "state.sqlite").read_bytes()
            before_pq = (b / "annotations" / "metadata.parquet").read_bytes()

            # Mutate smoke_ids in config and verify build.main() fails closed before altering state
            bad_cfg = {**cfg, "smoke_ids": [sids[0]]}
            bad_cfg_path = cfg_path.with_name("bad_cfg.yaml")
            bad_cfg_path.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Run signature changed"):
                self._run_main_with_cfg(bad_cfg_path, bad_cfg)

            self.assertEqual((smoke_root / "state.sqlite").read_bytes(), before_db)
            self.assertEqual((b / "annotations" / "metadata.parquet").read_bytes(), before_pq)

    def test_07_checkpoint_and_hq_revision_mismatch_detection(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, cfg_path, smoke_root, _, _, db, _, _ = _setup_workspace(Path(d), num_sources=1)
            db.close()
            self._run_main_with_cfg(cfg_path, cfg)
            before_db = (smoke_root / "state.sqlite").read_bytes()

            # 1) HQ-SAM 2 commit mismatch
            with self.assertRaisesRegex(ValueError, "HQ source mismatch"):
                self._run_main_with_cfg(cfg_path, cfg, hq_rev="f" * 40)
            self.assertEqual((smoke_root / "state.sqlite").read_bytes(), before_db)

            # 2) Weight SHA-256 mismatch (SAM-only under C0)
            bad_weights = {k: ("0" * 64 if "sam2.1" in k else v) for k, v in SAM_HASH.items()}
            with self.assertRaisesRegex(ValueError, "sam2.1_hq_hiera_large.pt"):
                self._run_main_with_cfg(cfg_path, cfg, weights_sha=bad_weights)
            self.assertEqual((smoke_root / "state.sqlite").read_bytes(), before_db)

    def test_08_corrupted_artifact_detection_and_png_reextraction(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, cfg_path, smoke_root, a, b, db, prov, sids = _setup_workspace(Path(d), num_sources=2)
            # Adjust source 0 XML to 5x7 box (35 bits -> non-byte-aligned trailing padding bits)
            xml0 = Path(cfg["validation_xml"]) / f"{sids[0]}.xml"
            xml0.write_text(
                f"<annotation><filename>{sids[0]}.JPEG</filename><size><width>16</width><height>16</height></size>"
                f"<object><name>n01440764</name><truncated>0</truncated>"
                f"<bndbox><xmin>2</xmin><ymin>3</ymin><xmax>7</xmax><ymax>10</ymax></bndbox></object></annotation>",
                encoding="utf-8",
            )
            try:
                with patch.object(build, "Models", side_effect=lambda *aw, **kw: _StubModels()):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                pq_path = b / "annotations" / "metadata.parquet"
                tbl = pq.read_table(pq_path)
                row0 = tbl.to_pylist()[0]
                self.assertEqual((row0["crop_h"], row0["crop_w"]), (7, 5))
                png_path = b / row0["final_image_path"]
                orig_png = png_path.read_bytes()

                # 1) Corrupt PNG -> verify(), load_final_sample(), and verifier fail closed
                png_path.write_bytes(b"not-a-png")
                with self.assertRaises(IOError):
                    verify(b, {"files": {row0["final_image_path"]: row0["final_image_sha256"]}, "meta": row0}, row0["mask_packed"])
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_final_sample(b, record=row0, verify_hashes=True)
                rep_png = verify_constructed_datasets(config_path=cfg_path, dataset_root=smoke_root, smoke=True, full_pixel_check=True)
                self.assertFalse(rep_png["passed"])

                # build.run() detects corrupted PNG on resume and repairs it via re-extraction
                with patch.object(build, "Models", side_effect=lambda *aw, **kw: _StubModels()):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))
                self.assertEqual(png_path.read_bytes(), orig_png)

                # 2) Corrupt mask_packed trailing padding bit + SHA -> loader & verifier reject
                bad_mask = bytearray(row0["mask_packed"])
                bad_mask[-1] ^= 0x01
                bad_row = {**row0, "mask_packed": bytes(bad_mask), "mask_packed_sha256": hashlib.sha256(bytes(bad_mask)).hexdigest()}
                with self.assertRaisesRegex(ValueError, "padding"):
                    load_instance_rgb_and_mask(b, bad_row, verify_hashes=True)

                # 3) Corrupt source JPEG in ImageNet-BBox -> build.run() fails closed & verifier fails closed
                src0_row = json.loads(db.execute("SELECT data FROM sources WHERE id=?", (sids[0],)).fetchone()[0])
                jpg_path = a / src0_row["image"]
                orig_jpg = jpg_path.read_bytes()
                jpg_path.write_bytes(b"corrupt-jpeg")
                rep_jpg = verify_constructed_datasets(config_path=cfg_path, dataset_root=smoke_root, smoke=True, full_pixel_check=True)
                self.assertFalse(rep_jpg["passed"])
                jpg_path.write_bytes(orig_jpg)

                # 4) Corrupt metadata.parquet -> MaskRehydrator(ignore_corrupt=False) & verifier fail closed
                del tbl
                gc.collect()
                pq_path.write_bytes(b"PAR1corrupt")
                with self.assertRaises(pa.ArrowInvalid):
                    with reports.MaskRehydrator(pq_path, smoke_root / "bad_rehydrate.sqlite", ignore_corrupt=False) as reh:
                        reh.prepare()
                with self.assertRaises(pa.ArrowInvalid):
                    verify_constructed_datasets(config_path=cfg_path, dataset_root=smoke_root, smoke=True, full_pixel_check=True)
            finally:
                db.close()
                gc.collect()

    def test_09_recovery_near_final_metadata_publication_zero_model_calls(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, cfg_path, smoke_root, a, b, db, prov, _ = _setup_workspace(Path(d), num_sources=2)
            try:
                orig_write = reports.write

                def fail_at_manifest(path, data):
                    if Path(path).name == "REPRODUCIBILITY_MANIFEST.json":
                        raise InterruptedError("Simulated crash near final metadata publication")
                    return orig_write(path, data)

                with (
                    patch.object(build, "Models", side_effect=lambda *aw, **kw: _StubModels()),
                    patch.object(reports, "write", side_effect=fail_at_manifest),
                ):
                    with self.assertRaises(InterruptedError):
                        build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                # Ensure SQLite was NOT compacted yet and passed.json was NOT written
                self.assertFalse((smoke_root / "passed.json").exists())
                self.assertGreater(db.execute("SELECT COUNT(*) FROM instances WHERE mask_packed IS NOT NULL").fetchone()[0], 0)

                models_seen = []
                with patch.object(build, "Models", side_effect=lambda *aw, **kw: models_seen.append(1) or _StubModels()):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                self.assertEqual(len(models_seen), 0)
                self.assertTrue((smoke_root / "passed.json").is_file())
                proof_data = json.loads((smoke_root / "passed.json").read_text(encoding="utf-8"))
                self.assertEqual(proof_data["component_filtering_strategy"], "C0")
                self.assertEqual(proof_data["preprocessing_version"], "1.3")
                self.assertEqual(proof_data["weights"], SAM_HASH)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM instances WHERE mask_packed IS NOT NULL").fetchone()[0], 0)
                rep = verify_constructed_datasets(config_path=cfg_path, dataset_root=smoke_root, smoke=True, full_pixel_check=True)
                self.assertTrue(rep["passed"], msg=rep["errors"])
                self.assertEqual(rep["component_filtering_strategies"], ["C0"])
                self.assertEqual(rep["preprocessing_versions"], ["1.3"])
            finally:
                db.close()

    def test_10_single_writer_lock_cross_process_enforcement(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, _, smoke_root, a, b, db, prov, _ = _setup_workspace(Path(d), num_sources=1)
            db.close()
            lock_path = smoke_root / "writer.lock"
            before_db = (smoke_root / "state.sqlite").read_bytes()

            ready_file = Path(d) / "lock_ready.txt"
            stop_file = Path(d) / "lock_stop.txt"
            holder_code = (
                "import sys, time\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, 'src')\n"
                "import build\n"
                "lock, ready, stop = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])\n"
                "with build._acquire_writer_lock(lock):\n"
                "    ready.write_text('held')\n"
                "    while not stop.exists():\n"
                "        time.sleep(0.02)\n"
            )
            env = dict(os.environ, PYTHONPATH=str(SRC_DIR))
            proc = subprocess.Popen(
                [sys.executable, "-B", "-c", holder_code, str(lock_path), str(ready_file), str(stop_file)],
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                import time
                deadline = time.monotonic() + 15.0
                while not ready_file.exists():
                    if proc.poll() is not None:
                        out, err = proc.communicate()
                        self.fail(f"Lock holder exited prematurely: {out} {err}")
                    if time.monotonic() > deadline:
                        self.fail("Timed out waiting for child process to acquire writer.lock")
                    time.sleep(0.02)

                db2 = sqlite3.connect(smoke_root / "state.sqlite")
                try:
                    with self.assertRaisesRegex(PermissionError, "Another writer holds"):
                        build.run(cfg, True, smoke_root, a, b, db2, dict(prov))
                finally:
                    db2.close()
                self.assertEqual((smoke_root / "state.sqlite").read_bytes(), before_db)
            finally:
                stop_file.write_text("stop", encoding="utf-8")
                proc.wait(timeout=10)
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
