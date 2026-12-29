"""Comprehensive tests for geometry analysis, bucketing, leakage guards, sampler, and compatibility."""

from __future__ import annotations

from importlib.util import find_spec
import inspect
import io
import json
from pathlib import Path
import sqlite3
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

import torch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.io import savemat
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ablation import fit as ablation_fit  # noqa: E402
from experiments.bucketing import (  # noqa: E402
    assign_buckets,
    evaluate_bucketing,
    explore_buckets,
    fit_dimensions,
    fit_method_a_square,
    fit_method_b_kmeans,
    fit_method_c_direct_opt,
    freeze_buckets,
    padding_stats_single,
    verify_prototype_fixture_parity,
)
from experiments.compatibility import (  # noqa: E402
    format_compatibility_markdown,
    inspect_architecture_compatibility,
)
from experiments.geometry import (  # noqa: E402
    compute_geometry_statistics,
    evaluate_classwise_mean_dimensions,
    load_audit_geometry,
    load_foreground_parquet_geometry,
    square_padding_fractions,
    summarize_array,
    write_parquet_atomic,
)
from experiments.sampler import (  # noqa: E402
    BucketBatchSampler,
    derive_sampler_seed,
    verify_matched_bucket_assignments,
)
from storage import pack_mask  # noqa: E402


class GeometryTests(unittest.TestCase):
    def test_summarize_and_padding_edge_cases(self):
        with self.assertRaises(ValueError):
            summarize_array([])
        with self.assertRaises(ValueError):
            summarize_array([1.0, float("nan")])
        single = summarize_array([42.0])
        self.assertEqual(single["count"], 1)
        self.assertEqual(single["mean"], 42.0)
        self.assertEqual(single["std"], 0.0)
        self.assertEqual(single["p99"], 42.0)

        pf_native = square_padding_fractions(np.array([100, 200]), np.array([200, 200]))
        self.assertAlmostEqual(float(pf_native[0]), 0.5)
        self.assertAlmostEqual(float(pf_native[1]), 0.0)
        with self.assertRaises(ValueError):
            square_padding_fractions(np.array([0]), np.array([10]))

    def test_foreground_parquet_tight_rectangle_and_occupancy(self):
        with TemporaryDirectory() as tmp:
            parquet_path = Path(tmp) / "metadata.parquet"
            # Case 1: tight rect 10x20 centred in 20x20 canvas (pad_top=5, pad_bottom=5, pad_left=0, pad_right=0)
            m1 = np.zeros((20, 20), dtype=bool)
            m1[5:15, 0:20] = False
            m1[5, 0] = True
            m1[14, 19] = True
            m1[6:14, 2:18] = True
            fg1 = int(m1.sum())
            p1 = pack_mask(m1)

            # Case 2: tight rect 30x12 centred in 30x30 canvas (pad_left=9, pad_right=9)
            m2 = np.zeros((30, 30), dtype=bool)
            m2[0, 9] = True
            m2[29, 20] = True
            m2[2:28, 10:20] = True
            fg2 = int(m2.sum())
            p2 = pack_mask(m2)

            rows = [
                {
                    "instance_id": "img1__box_00",
                    "source_image_id": "img1",
                    "source_split": "train",
                    "wnid": "n00000001",
                    "class_name": "class_one",
                    "box_idx": 0,
                    "orig_width": 40,
                    "orig_height": 30,
                    "corrected_bbox_xyxy": [5, 5, 30, 20],
                    "crop_bbox_xyxy": [6, 6, 26, 16],
                    "crop_w": 20,
                    "crop_h": 10,
                    "canvas_size": 20,
                    "pad_top": 5,
                    "pad_bottom": 5,
                    "pad_left": 0,
                    "pad_right": 0,
                    "background_pixel_count": 400 - fg1,
                    "disposition": "PASS",
                    "active_membership": True,
                    **p1,
                },
                {
                    "instance_id": "img2__box_00",
                    "source_image_id": "img2",
                    "source_split": "train",
                    "wnid": "n00000002",
                    "class_name": "class_two",
                    "box_idx": 0,
                    "orig_width": 40,
                    "orig_height": 40,
                    "corrected_bbox_xyxy": [10, 0, 26, 35],
                    "crop_bbox_xyxy": [12, 2, 24, 32],
                    "crop_w": 12,
                    "crop_h": 30,
                    "canvas_size": 30,
                    "pad_top": 0,
                    "pad_bottom": 0,
                    "pad_left": 9,
                    "pad_right": 9,
                    "background_pixel_count": 900 - fg2,
                    "disposition": "FLAGGED_FOR_REVIEW",
                    "active_membership": True,
                    **p2,
                },
                {
                    "instance_id": "img3__box_00",
                    "source_image_id": "img3",
                    "source_split": "train",
                    "wnid": "n00000002",
                    "class_name": "class_two",
                    "box_idx": 0,
                    "orig_width": 20,
                    "orig_height": 20,
                    "corrected_bbox_xyxy": [0, 0, 10, 10],
                    "crop_bbox_xyxy": None,
                    "crop_w": None,
                    "crop_h": None,
                    "canvas_size": None,
                    "pad_top": None,
                    "pad_bottom": None,
                    "pad_left": None,
                    "pad_right": None,
                    "background_pixel_count": 0,
                    "disposition": "REJECTED_EMPTY_MASK",
                    "active_membership": False,
                    "mask_packed": None,
                    "mask_height": None,
                    "mask_width": None,
                    "mask_encoding_version": "packbits_v1",
                    "mask_bit_order": "big",
                    "foreground_pixel_count": 0,
                    "mask_packed_sha256": None,
                },
            ]
            pq.write_table(pa.Table.from_pylist(rows), parquet_path)
            atomic_copy = Path(tmp) / "atomic_metadata.parquet"
            write_parquet_atomic(pa.Table.from_pylist(rows), atomic_copy)
            self.assertEqual(pq.read_table(atomic_copy).num_rows, 3)

            tbl, summary = load_foreground_parquet_geometry(parquet_path, verify_masks=True)
            self.assertEqual(summary["total_rows_in_parquet"], 3)
            self.assertEqual(summary["retained_foreground_rows"], 2)
            self.assertEqual(summary["skipped_disposition_or_inactive"], 1)
            self.assertEqual(summary["masks_verified"], 2)

            recs = tbl.to_pylist()
            self.assertEqual((recs[0]["height"], recs[0]["width"]), (10, 20))
            self.assertEqual(recs[0]["tight_rect_area"], 200)
            self.assertEqual(recs[0]["square_canvas_area"], 400)
            self.assertEqual(recs[0]["external_square_padding_px"], 200)
            self.assertEqual(recs[0]["internal_non_object_bg_px"], 200 - fg1)
            self.assertAlmostEqual(recs[0]["foreground_occupancy_tight_rect"], fg1 / 200)
            self.assertAlmostEqual(recs[0]["foreground_occupancy_square_canvas"], fg1 / 400)

            stats = compute_geometry_statistics(tbl, class_names={"n00000001": "c1", "n00000002": "c2"})
            self.assertTrue(stats["has_foreground_metrics"])
            self.assertTrue(stats["has_source_comparison"])
            self.assertEqual(stats["num_classes"], 2)
            self.assertEqual(stats["total_samples"], 2)

            # Tamper with mask padding leakage -> verify_masks must catch it!
            m_bad = m1.copy()
            m_bad[0, 0] = True
            p_bad = pack_mask(m_bad)
            rows[0].update(**p_bad, background_pixel_count=400 - int(m_bad.sum()))
            pq.write_table(pa.Table.from_pylist(rows), parquet_path)
            atomic_copy = Path(tmp) / "atomic_metadata.parquet"
            write_parquet_atomic(pa.Table.from_pylist(rows), atomic_copy)
            self.assertEqual(pq.read_table(atomic_copy).num_rows, 3)
            with self.assertRaisesRegex(ValueError, "padding"):
                load_foreground_parquet_geometry(parquet_path, verify_masks=True)

    def test_smoke_v1_2_real_tight_foreground_proof(self):
        smoke_parquet = Path("C:/OSR-Training/acquisition/smoke-v1.2/ImageNet-Instance-Foreground/annotations/metadata.parquet")
        if not smoke_parquet.is_file():
            self.skipTest("External smoke-v1.2 metadata.parquet not present")
        tbl, summary = load_foreground_parquet_geometry(smoke_parquet, verify_masks=True)
        self.assertEqual(summary["retained_foreground_rows"], 7)
        self.assertEqual(summary["masks_verified"], 7)
        stats = compute_geometry_statistics(tbl)
        self.assertEqual(stats["num_classes"], 4)
        self.assertGreater(stats["overall"]["native_square_padding_fraction"]["mean"], 0.4)
        self.assertGreater(stats["overall"]["foreground_occupancy_tight_rect"]["mean"],
                           stats["overall"]["foreground_occupancy_square_canvas"]["mean"])

    def test_foreground_parquet_v13_native_tight_rect_and_tamper(self):
        with TemporaryDirectory() as tmp:
            parquet_path = Path(tmp) / "metadata_v13.parquet"
            # Case 1: tight rect 10x20 (stored directly as 10x20, null square fields)
            m1 = np.zeros((10, 20), dtype=bool)
            m1[0, 0] = m1[9, 19] = True
            m1[2:8, 3:17] = True
            fg1 = int(m1.sum())
            p1 = pack_mask(m1)

            # Case 2: tight rect 30x12 (stored directly as 30x12, null square fields)
            m2 = np.zeros((30, 12), dtype=bool)
            m2[0, 1] = m2[29, 10] = True
            m2[2:28, 0] = True
            m2[10, 11] = True
            fg2 = int(m2.sum())
            p2 = pack_mask(m2)

            rows = [
                {
                    "instance_id": "v13_1__box_00", "source_image_id": "v13_1", "source_split": "train",
                    "wnid": "n00000001", "class_name": "class_one", "box_idx": 0,
                    "orig_width": 40, "orig_height": 30,
                    "corrected_bbox_xyxy": [5, 5, 30, 20], "crop_bbox_xyxy": [6, 6, 26, 16],
                    "crop_w": 20, "crop_h": 10, "stored_width": 20, "stored_height": 10,
                    "storage_layout": "native_tight_rect_v1",
                    "canvas_size": None, "pad_top": None, "pad_bottom": None, "pad_left": None, "pad_right": None,
                    "background_pixel_count": 200 - fg1, "disposition": "PASS", "active_membership": True,
                    **p1,
                },
                {
                    "instance_id": "v13_2__box_00", "source_image_id": "v13_2", "source_split": "train",
                    "wnid": "n00000002", "class_name": "class_two", "box_idx": 0,
                    "orig_width": 40, "orig_height": 40,
                    "corrected_bbox_xyxy": [10, 0, 26, 35], "crop_bbox_xyxy": [12, 2, 24, 32],
                    "crop_w": 12, "crop_h": 30, "stored_width": 12, "stored_height": 30,
                    "storage_layout": "native_tight_rect_v1",
                    "canvas_size": None, "pad_top": None, "pad_bottom": None, "pad_left": None, "pad_right": None,
                    "background_pixel_count": 360 - fg2, "disposition": "FLAGGED_FOR_REVIEW", "active_membership": True,
                    **p2,
                },
                {
                    "instance_id": "v13_3__box_00", "source_image_id": "v13_3", "source_split": "train",
                    "wnid": "n00000002", "class_name": "class_two", "box_idx": 0,
                    "orig_width": 20, "orig_height": 20,
                    "corrected_bbox_xyxy": [0, 0, 10, 10], "crop_bbox_xyxy": None,
                    "crop_w": None, "crop_h": None, "stored_width": None, "stored_height": None,
                    "storage_layout": "native_tight_rect_v1",
                    "canvas_size": None, "pad_top": None, "pad_bottom": None, "pad_left": None, "pad_right": None,
                    "background_pixel_count": 0, "disposition": "REJECTED", "active_membership": False,
                    "mask_packed": None, "mask_height": None, "mask_width": None,
                    "mask_encoding_version": "packbits_v1", "mask_bit_order": "big",
                    "foreground_pixel_count": 0, "mask_packed_sha256": None,
                },
            ]
            pq.write_table(pa.Table.from_pylist(rows), parquet_path)
            tbl, summary = load_foreground_parquet_geometry(parquet_path, verify_masks=True)
            self.assertEqual(summary["retained_foreground_rows"], 2)
            self.assertEqual(summary["masks_verified"], 2)
            recs = tbl.to_pylist()
            self.assertEqual((recs[0]["height"], recs[0]["width"]), (10, 20))
            self.assertEqual(recs[0]["tight_rect_area"], 200)
            self.assertEqual(recs[0]["square_canvas_area"], 400)
            self.assertEqual(recs[0]["external_square_padding_px"], 200)
            self.assertAlmostEqual(recs[0]["foreground_occupancy_tight_rect"], fg1 / 200)

            # Tamper tight bounds (drop bottom edge) -> verify_masks must catch it
            m_nontight = m1.copy()
            m_nontight[9, :] = False
            p_nt = pack_mask(m_nontight)
            bad_rows = [dict(rows[0], **p_nt, background_pixel_count=200 - int(m_nontight.sum())), *rows[1:]]
            pq.write_table(pa.Table.from_pylist(bad_rows), parquet_path)
            with self.assertRaises(ValueError):
                load_foreground_parquet_geometry(parquet_path, verify_masks=True)

            # Fake non-null canvas_size under native_tight_rect_v1 must fail
            bad_sq = [dict(rows[0], canvas_size=20), *rows[1:]]
            pq.write_table(pa.Table.from_pylist(bad_sq), parquet_path)
            with self.assertRaises(ValueError):
                load_foreground_parquet_geometry(parquet_path, verify_masks=True)

        smoke_v13 = Path("C:/OSR-Training/acquisition/smoke-v1.3/ImageNet-Instance-Foreground/annotations/metadata.parquet")
        if smoke_v13.is_file():
            tbl13, sum13 = load_foreground_parquet_geometry(smoke_v13, verify_masks=True)
            self.assertEqual(sum13["retained_foreground_rows"], 7)
            self.assertEqual(sum13["masks_verified"], 7)
            stats13 = compute_geometry_statistics(tbl13)
            self.assertEqual(stats13["num_classes"], 4)


    def test_classwise_mean_dimension_dispersion_and_leakage_policy(self):
        # Class A: uniform aspect ~1:2 (160x320), Class B: bimodal extreme (112x448 & 448x112)
        heights = [160, 162, 158, 160, 112, 112, 448, 448]
        widths = [320, 324, 316, 320, 448, 448, 112, 112]
        wnids = ["n00000001"] * 4 + ["n00000002"] * 4
        res = evaluate_classwise_mean_dimensions(
            heights, widths, wnids, target_area=50176, alignment=16, min_side=64, max_side=512, area_tolerance=0.05
        )
        self.assertTrue(res["leakage_and_bias_policy"]["class_labels_forbidden_at_inference_and_eval"])
        by_cls = {r["wnid"]: r for r in res["per_class"]}
        self.assertLess(by_cls["n00000001"]["cv_aspect_ratio"], 0.05)
        self.assertGreater(by_cls["n00000002"]["cv_aspect_ratio"], 0.7)
        self.assertEqual(by_cls["n00000001"]["oracle_failure_fraction_gt35pct"], 0.0)
        self.assertGreater(by_cls["n00000002"]["oracle_failure_fraction_gt35pct"], 0.5)

    def test_audit_loader_exif_transposition_and_exclusions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            devkit = root / "devkit"
            audit = root / "audit"
            devkit.mkdir()
            audit.mkdir()

            # Build minimal 1,000-class devkit meta.mat & 50,000 val labels
            synset_dtype = np.dtype([("ILSVRC2012_ID", "O"), ("WNID", "O"), ("words", "O"), ("num_children", "O")])
            records = np.array(
                [(i, f"n{i:08d}", f"class_{i}", 0) for i in range(1, 1001)],
                dtype=synset_dtype,
            )
            savemat(devkit / "meta.mat", {"synsets": records})
            (devkit / "ILSVRC2012_validation_ground_truth.txt").write_text(
                "\n".join(["1"] * 50000) + "\n", encoding="utf-8"
            )

            # Train SQLite: normal, orientation=6 (>=5 transpose), orientation=0 (EXIF ambiguous), xml mismatch
            tr_db = audit / "train-test.sqlite"
            con = sqlite3.connect(tr_db)
            con.execute("CREATE TABLE images (stem TEXT PRIMARY KEY, wnid TEXT, width INTEGER, height INTEGER, orientation INTEGER)")
            con.executemany(
                "INSERT INTO images VALUES (?, ?, ?, ?, ?)",
                [
                    ("n00000001_1", "n00000001", 400, 300, 1),
                    ("n00000002_1", "n00000002", 400, 200, 6),  # transposed -> width=200, height=400
                    ("n00000003_1", "n00000003", 300, 300, 0),  # EXIF ambiguous -> rejected
                    ("n00000004_1", "n00000004", 300, 300, 1),  # XML filename mismatch -> rejected
                ],
            )
            con.commit()
            con.close()

            va_db = audit / "validation-test.sqlite"
            con = sqlite3.connect(va_db)
            con.execute("CREATE TABLE images (stem TEXT PRIMARY KEY, wnid TEXT, width INTEGER, height INTEGER, orientation INTEGER)")
            con.execute("INSERT INTO images VALUES ('ILSVRC2012_val_00000001', 'n00000001', 500, 250, 1)")
            con.commit()
            con.close()

            def add_xml(tar: tarfile.TarFile, arc_name: str, xml_str: str) -> None:
                raw = xml_str.encode("utf-8")
                ti = tarfile.TarInfo(arc_name)
                ti.size = len(raw)
                tar.addfile(ti, io.BytesIO(raw))

            train_xml = root / "train_xml.tar.gz"
            with tarfile.open(train_xml, "w:gz") as tar:
                add_xml(
                    tar, "n00000001/n00000001_1.xml",
                    "<annotation><filename>n00000001_1</filename><size><width>400</width><height>300</height></size>"
                    "<object><name>n00000001</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>210</xmax><ymax>120</ymax></bndbox></object>"
                    "<object><name>n00000999</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>50</xmax><ymax>50</ymax></bndbox></object></annotation>",
                )
                add_xml(
                    tar, "n00000002/n00000002_1.xml",
                    "<annotation><filename>n00000002_1</filename><size><width>400</width><height>200</height></size>"
                    "<object><name>n00000002</name><bndbox><xmin>0</xmin><ymin>10</ymin><xmax>100</xmax><ymax>60</ymax></bndbox></object></annotation>",
                )
                add_xml(
                    tar, "n00000003/n00000003_1.xml",
                    "<annotation><filename>n00000003_1</filename><size><width>300</width><height>300</height></size>"
                    "<object><name>n00000003</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>100</xmax><ymax>100</ymax></bndbox></object></annotation>",
                )
                add_xml(
                    tar, "n00000004/n00000004_1.xml",
                    "<annotation><filename>wrong_stem</filename><size><width>300</width><height>300</height></size>"
                    "<object><name>n00000004</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>100</xmax><ymax>100</ymax></bndbox></object></annotation>",
                )

            val_xml = root / "val_xml.tgz"
            with tarfile.open(val_xml, "w:gz") as tar:
                add_xml(
                    tar, "val/ILSVRC2012_val_00000001.xml",
                    "<annotation><filename>ILSVRC2012_val_00000001</filename><size><width>500</width><height>250</height></size>"
                    "<object><name>n00000001</name><bndbox><xmin>50</xmin><ymin>25</ymin><xmax>350</xmax><ymax>225</ymax></bndbox></object></annotation>",
                )

            res = load_audit_geometry(
                audit_dir=audit, devkit_dir=devkit, train_xml=train_xml, val_xml=val_xml,
                split="both", verify_expected_counts=False,
            )
            tr_sources = res["splits"]["train"]["sources"].to_pylist()
            tr_boxes = res["splits"]["train"]["boxes"].to_pylist()
            self.assertEqual(len(tr_sources), 2)
            self.assertEqual(len(tr_boxes), 2)
            by_sid = {r["source_image_id"]: r for r in tr_sources}
            self.assertEqual((by_sid["n00000002_1"]["height"], by_sid["n00000002_1"]["width"]), (400, 200))
            box_by_sid = {r["source_image_id"]: r for r in tr_boxes}
            # For orient=6, [x1, y1, x2, y2]=[0, 10, 100, 60] in 400x200 -> y_flip [0, 140, 100, 190] -> swapped [140, 0, 190, 100] -> width=50, height=100!
            self.assertEqual((box_by_sid["n00000002_1"]["height"], box_by_sid["n00000002_1"]["width"]), (100, 50))
            self.assertEqual(res["splits"]["validation"]["boxes"].num_rows, 1)


class BucketingTests(unittest.TestCase):
    def test_formula_parity_with_ablation_fit(self):
        for h, w in [(1, 1), (1, 1000), (2, 4), (375, 500), (148, 324), (474, 465)]:
            for tgt_h, tgt_w in [(224, 224), (160, 320), (320, 160), (5, 5)]:
                nw, nh = ablation_fit((w, h), (tgt_w, tgt_h))
                gh, gw = fit_dimensions(h, w, tgt_h, tgt_w)
                self.assertEqual((gh, gw), (nh, nw))
                pad_px, pad_frac = padding_stats_single(h, w, tgt_h, tgt_w)
                self.assertEqual(pad_px, tgt_h * tgt_w - gh * gw)
                self.assertAlmostEqual(pad_frac, 1.0 - (gh * gw) / (tgt_h * tgt_w))

    def test_mean_vs_aggregate_divergence_on_unequal_areas(self):
        # (4,4) -> (4,4) pad 0/16; (2,8) -> (4,8) pad (32 - 2*8)/32 = 16/32 = 0.5
        # mean = 0.25, aggregate = 16 / (16 + 32) = 1/3
        model = {"method": "custom", "assignment_rule": "min_padding", "buckets": [[4, 4], [4, 8]]}
        ev = evaluate_bucketing([4, 2], [4, 8], model, batch_size=2, patch_sizes=(2,))
        self.assertAlmostEqual(ev["mean_padding_fraction"], 0.25)
        self.assertAlmostEqual(ev["aggregate_padding_fraction"], 1.0 / 3.0)
        self.assertAlmostEqual(ev["mean_vs_aggregate_diff"], 1.0 / 12.0)

    def test_prototype_fixture_parity(self):
        fixture_path = REPO_ROOT / "tests" / "fixtures" / "bucket_fixture.json"
        if not fixture_path.is_file():
            self.skipTest("Local bucket_fixture.json not present")
        parity = verify_prototype_fixture_parity(str(fixture_path))
        for comp in parity["fixture_comparisons"]:
            with self.subTest(method=comp["method"]):
                self.assertLess(comp["mean_diff"], 1e-12)
                self.assertLess(comp["aggregate_diff"], 1e-12)
                self.assertTrue(comp["pixels_match"])
                self.assertTrue(comp["external_match"])
                self.assertTrue(comp["footprint_match"])
                self.assertTrue(comp["foreground_match"])
                self.assertTrue(comp["tokens_match"])
                self.assertTrue(comp["buckets_match"])
                self.assertTrue(comp["partial_match"])
                self.assertLess(comp["utilization_diff"], 1e-12)

    def test_method_c_scalability_120k_and_convergence(self):
        rng = np.random.default_rng(42)
        n = 120_000
        # Mix landscape, portrait, and extreme aspect samples
        log_ar = rng.normal(0.15, 0.75, size=n)
        scale = rng.uniform(120, 500, size=n)
        h = np.maximum(8, np.rint(scale / np.exp(0.5 * log_ar))).astype(np.int64)
        w = np.maximum(8, np.rint(scale * np.exp(0.5 * log_ar))).astype(np.int64)

        m_a = fit_method_a_square(h, w, target_area=50176, alignment=16, min_side=64, max_side=512, area_tolerance=0.05)
        m_b = fit_method_b_kmeans(h, w, 8, target_area=50176, alignment=16, min_side=64, max_side=512, area_tolerance=0.05, min_population=50)
        m_c = fit_method_c_direct_opt(h, w, 8, target_area=50176, alignment=16, min_side=64, max_side=512, area_tolerance=0.05, min_population=50)

        self.assertFalse(m_c["fit_metadata"]["global_optimality_claimed"])
        self.assertTrue(m_c["fit_metadata"]["used_histogram_approximation"])
        self.assertLess(m_c["fit_metadata"]["fit_runtime_seconds"], 5.0)
        self.assertLess(m_b["fit_metadata"]["fit_runtime_seconds"], 5.0)

        ev_a = evaluate_bucketing(h, w, m_a)
        ev_b = evaluate_bucketing(h, w, m_b)
        ev_c = evaluate_bucketing(h, w, m_c)

        self.assertLess(ev_c["mean_padding_fraction"], ev_a["mean_padding_fraction"])
        self.assertLessEqual(ev_c["mean_padding_fraction"], ev_b["mean_padding_fraction"] + 1e-4)
        self.assertLess(m_c["fit_metadata"]["histogram_approximation_abs_diff"], 0.005)

    def test_strict_osr_leakage_guard_and_wnid_free_inference(self):
        # assign_buckets must not accept wnids or labels
        sig = inspect.signature(assign_buckets)
        self.assertNotIn("wnids", sig.parameters)
        self.assertNotIn("labels", sig.parameters)

        h = np.array([100, 200, 150, 300, 120, 240], dtype=np.int64)
        w = np.array([200, 100, 300, 150, 120, 240], dtype=np.int64)
        wnids = ["n00000001", "n00000001", "n00000002", "n00000002", "n00000001", "n00000002"]
        known = {"n00000001", "n00000002"}
        unknown = {"n00000003"}

        # Must reject unapproved partition
        with self.assertRaisesRegex(ValueError, "partition_approved"):
            freeze_buckets(h, w, wnids, k=2, split="train", known_wnids=known, unknown_wnids=unknown, partition_approved=False)

        # Must reject validation / test splits
        with self.assertRaisesRegex(ValueError, "train"):
            freeze_buckets(h, w, wnids, k=2, split="validation", known_wnids=known, unknown_wnids=unknown, partition_approved=True)
        with self.assertRaisesRegex(ValueError, "Non-train"):
            freeze_buckets(
                h, w, wnids, k=2, split="train", known_wnids=known, unknown_wnids=unknown,
                partition_approved=True, sample_splits=["train"] * 5 + ["validation"],
            )

        # Must reject unpartitioned 1,000-class (empty unknown_wnids) and overlapping wnids
        with self.assertRaisesRegex(ValueError, "unpartitioned"):
            freeze_buckets(h, w, wnids, k=2, split="train", known_wnids=known, unknown_wnids=[], partition_approved=True)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            freeze_buckets(h, w, wnids, k=2, split="train", known_wnids=known, unknown_wnids={"n00000002"}, partition_approved=True)

        # Must reject unknown class leaked into train fit
        with self.assertRaisesRegex(ValueError, "leakage"):
            freeze_buckets(
                h, w, ["n00000001", "n00000003", *wnids[2:]],
                k=2, split="train", known_wnids=known, unknown_wnids=unknown, partition_approved=True,
            )

        # Valid freeze succeeds and stamps governance
        frozen = freeze_buckets(
            h, w, wnids, method="direct", k=2, split="train", known_wnids=known, unknown_wnids=unknown,
            partition_approved=True, target_area=50176, alignment=16, min_side=64, max_side=512, area_tolerance=0.05,
        )
        self.assertTrue(frozen["governance"]["frozen"])
        self.assertTrue(frozen["governance"]["partition_approved"])
        self.assertFalse(frozen["governance"]["exploratory_only"])

        # Explore buckets stamps exploratory_only=True, frozen=False, and still blocks validation
        with self.assertRaisesRegex(ValueError, "train"):
            explore_buckets(h, w, split="validation", exploratory=True)
        exp = explore_buckets(h, w, method="direct", k=2, exploratory=True)
        self.assertFalse(exp["governance"]["frozen"])
        self.assertFalse(exp["governance"]["partition_approved"])
        self.assertTrue(exp["governance"]["exploratory_only"])

        # Inference routes unseen aspect ratios purely via (heights, widths)
        out = assign_buckets([50, 400], [300, 80], frozen)
        self.assertEqual(len(out["assigned_buckets"]), 2)


class SamplerTests(unittest.TestCase):
    def test_seed_v1_reproducibility_class_mixing_and_minority_preservation(self):
        # Construct cohort with 10 samples in bucket (160, 320), 3 in (320, 160), and 1 rare extreme outlier in (64, 512)
        assignments = [(160, 320)] * 10 + [(320, 160)] * 3 + [(64, 512)]
        wnids = ["c0", "c1", "c2", "c3", "c4"] * 2 + ["c0", "c1", "c2"] + ["rare_c99"]

        # Reject silent dropping unless explicitly opted in
        with self.assertRaisesRegex(ValueError, "silently drops"):
            BucketBatchSampler(assignments, batch_size=4, drop_last=True)

        s_ep0_a = BucketBatchSampler(assignments, batch_size=4, training=True, epoch=0, run_id="run1")
        s_ep0_b = BucketBatchSampler(assignments, batch_size=4, training=True, epoch=0, run_id="run1")
        s_ep1 = BucketBatchSampler(assignments, batch_size=4, training=True, epoch=1, run_id="run1")

        plan_0a = list(s_ep0_a.iter_batches_with_buckets())
        plan_0b = list(s_ep0_b.iter_batches_with_buckets())
        plan_1 = list(s_ep1.iter_batches_with_buckets())

        self.assertEqual(plan_0a, plan_0b)
        self.assertNotEqual(plan_0a, plan_1)
        self.assertEqual(derive_sampler_seed(epoch=0, run_id="run1"), derive_sampler_seed(epoch=0, run_id="run1"))
        self.assertNotEqual(derive_sampler_seed(epoch=0, run_id="run1"), derive_sampler_seed(epoch=1, run_id="run1"))

        # Check all 14 samples (including rare_c99 at index 13) are emitted once and every batch shares 1 bucket shape
        flat_0a = [idx for _, b in plan_0a for idx in b]
        self.assertEqual(sorted(flat_0a), list(range(len(assignments))))
        for hw, b in plan_0a:
            self.assertTrue(all(assignments[idx] == hw for idx in b))

        mixing = s_ep0_a.audit_class_mixing(wnids)
        self.assertEqual(mixing["mixed_class_batches"], mixing["multi_sample_batches"])

        report = s_ep0_a.utilization_report()
        self.assertEqual(report["dropped_samples"], 0)
        self.assertEqual(report["total_batches"], 5)  # 3 + 1 + 1
        self.assertEqual(report["partial_batches"], 3)
        self.assertAlmostEqual(report["batch_utilization"], 14 / 20)

        # Deterministic eval mode independent of epoch
        ev0 = list(BucketBatchSampler(assignments, batch_size=4, training=False, epoch=0))
        ev9 = list(BucketBatchSampler(assignments, batch_size=4, training=False, epoch=99))
        self.assertEqual(ev0, ev9)

        # PyTorch DataLoader integration
        class ToyDS(Dataset):
            def __len__(self):
                return len(assignments)

            def __getitem__(self, idx):
                return idx, assignments[idx][0], assignments[idx][1]

        dl = DataLoader(ToyDS(), batch_sampler=s_ep0_a)
        loaded_indices = [int(i) for batch in dl for i in batch[0]]
        self.assertEqual(sorted(loaded_indices), list(range(len(assignments))))

    def test_matched_e3_e4_e5_bucket_verification(self):
        ids = ["a__box_00", "b__box_00", "c__box_00"]
        assign_ok = [(160, 320), (224, 224), (320, 160)]
        res = verify_matched_bucket_assignments(
            {"E3": assign_ok, "E4": list(assign_ok), "E5": list(assign_ok)},
            {"E3": ids, "E4": ids, "E5": ids},
        )
        self.assertTrue(res["matched"])

        # Reordered IDs with matching assignments still pass
        res_reordered = verify_matched_bucket_assignments(
            {"E3": assign_ok, "E4": [assign_ok[2], assign_ok[0], assign_ok[1]], "E5": assign_ok},
            {"E3": ids, "E4": [ids[2], ids[0], ids[1]], "E5": ids},
        )
        self.assertTrue(res_reordered["matched"])

        # Mismatched E5 bucket must raise
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_matched_bucket_assignments(
                {"E3": assign_ok, "E4": assign_ok, "E5": [(224, 224), (224, 224), (320, 160)]},
                {"E3": ids, "E4": ids, "E5": ids},
            )


class CompatibilityTests(unittest.TestCase):
    def test_compatibility_matrix_and_runtime_assertions(self):
        matrix = inspect_architecture_compatibility(REPO_ROOT, verify_files=True, verify_external_libs=True)
        self.assertEqual(matrix["num_architectures"], 6)
        self.assertTrue(matrix["all_repo_references_verified"])
        self.assertEqual(
            set(matrix["rectangular_ready_as_implemented"]),
            {"dinov3_vitb16", "convnextv2_base_fcmae", "resnet50_v1_5"},
        )
        self.assertEqual(
            set(matrix["fixed_224_as_implemented"]),
            {"standard_vit_b16", "hiera_base_224", "siglip2_base_patch16_224"},
        )
        md = format_compatibility_markdown(matrix)
        self.assertIn("Standard Vision Transformer", md)
        self.assertIn("ConvNeXt V2-Base", md)

        # Read-only runtime verification against actual model factories without mutating any models
        from convnextv2.fcmae import FCMAE, patch_grid as cnx_patch_grid
        from models import build_dinov3, build_hiera_base_224, build_resnet50
        from models.classification import build_classifier
        from timm.models.convnext import ConvNeXt

        # 1. Standard ViT rejects rectangular input by default
        vit = build_classifier("vit_base_patch16_224", 3).eval()
        with self.assertRaises(AssertionError):
            vit(torch.randn(1, 3, 192, 256))

        # 2. Hiera rejects rectangular input explicitly
        hiera = build_hiera_base_224(3).eval()
        with self.assertRaisesRegex(ValueError, "224"):
            hiera(torch.randn(1, 3, 192, 256))

        # 3. DINOv3 natively handles rectangular 16-divisible tensors and rejects non-divisible
        dino = build_dinov3("dinov3_vitb16").eval()
        feats = dino.forward_features(torch.randn(1, 3, 32, 48))
        self.assertEqual(feats.grid, (2, 3))
        with self.assertRaisesRegex(ValueError, "multiples of 16"):
            dino.forward_features(torch.randn(1, 3, 40, 48))

        # 4. ConvNeXt + FCMAE handles rectangular 32-divisible tensors and rejects non-32-divisible
        tiny_cnx = ConvNeXt(depths=(1, 1, 1, 1), dims=(8, 16, 24, 32), use_grn=True, ls_init_value=None, num_classes=3).eval()
        from models.convnextv2 import ConvNeXtV2Classifier

        cnx_clf = ConvNeXtV2Classifier(tiny_cnx).eval()
        fcmae = FCMAE(cnx_clf.encoder, decoder_dim=8).eval()
        pred, hidden = fcmae(torch.randn(1, 3, 64, 96))
        self.assertEqual(pred.shape[:2], (1, 6))
        self.assertEqual(hidden.shape, (1, 2, 3))
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            cnx_patch_grid(48, 64)

        # 5. ResNet-50 handles rectangular >=33x33 and config rejects <=32
        rn = build_resnet50(3).eval()
        self.assertEqual(rn(torch.randn(1, 3, 64, 96)).shape, (1, 3))

        # 6. SigLIP 2 rejects rectangular inputs at classifier wrapper level
        if find_spec("transformers") is not None:
            from transformers import SiglipConfig, SiglipVisionModel
            from models.siglip2 import Siglip2Classifier

            sc = SiglipConfig(
                vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=4, image_size=224, patch_size=16),
                text_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=4, vocab_size=8, max_position_embeddings=8),
            )
            vision = SiglipVisionModel(sc.vision_config).vision_model
            txt = torch.eye(2, 16)
            sig = Siglip2Classifier(vision, txt, torch.tensor([0.0]), torch.tensor([0.0])).eval()
            self.assertEqual(sig(torch.randn(1, 3, 224, 224)).shape, (1, 2))
            with self.assertRaisesRegex(ValueError, "fixed 224 x 224"):
                sig(torch.randn(1, 3, 192, 256))


if __name__ == "__main__":
    unittest.main()
