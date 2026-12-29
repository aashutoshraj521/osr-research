"""Tests for scripts/verify_constructed_datasets.py (§23 post-construction audit)."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
import yaml
from unittest.mock import patch
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from storage import load_schema, pack_mask, sha  # noqa: E402 (imports vision/torch before numpy/pyarrow)
from vision import ARCH, DINO, HASH, SAM  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

_MOD_PATH = REPO_ROOT / "scripts" / "verify_constructed_datasets.py"
_SPEC = importlib.util.spec_from_file_location("_verify_constructed_datasets", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
verify_constructed_datasets = _MOD.verify_constructed_datasets


def _build_synthetic_v13_dataset(
    root: Path,
    *,
    all_empty: bool = False,
    schema_version: str = "1.3.0",
    filtering_strategy: str = "C0",
    preprocessing_version: str | None = None,
) -> Path:
    pv = ("1.3" if filtering_strategy == "C0" else "1.2") if preprocessing_version is None else str(preprocessing_version)
    bbox = root / "ImageNet-BBox"
    fg = root / "ImageNet-Instance-Foreground"
    for d in (
        bbox / "metadata",
        bbox / "images" / "validation" / "n01440764",
        bbox / "annotations" / "validation",
        fg / "annotations",
        fg / "reports",
        fg / "splits",
        fg / "images" / "validation" / "n01440764",
        fg / "components/metadata",
    ):
        d.mkdir(parents=True, exist_ok=True)

    sid = "ILSVRC2012_val_00000001"
    wnid = "n01440764"
    iid = f"{sid}__box_00"
    img_rel = f"images/validation/{wnid}/{sid}.JPEG"
    xml_rel = f"annotations/validation/{sid}.xml"

    rgb = np.full((18, 24, 3), 170, dtype=np.uint8)
    rgb[7:10, 9:13] = 0
    img_path = bbox / img_rel
    Image.fromarray(rgb).save(img_path, format="JPEG", quality=100, subsampling=0)
    from storage import decode
    decoded_rgb = decode(img_path.read_bytes())[0]
    decoded_rgb[7:10, 9:13] = 0
    xml_path = bbox / xml_rel
    xml_path.write_text(
        f"<annotation><filename>{sid}.JPEG</filename><size><width>24</width><height>18</height></size>"
        f"<object><name>{wnid}</name><bndbox><xmin>6</xmin><ymin>4</ymin><xmax>18</xmax><ymax>14</ymax></bndbox></object></annotation>",
        encoding="utf-8",
    )

    schemas, _ = load_schema(schema_version=schema_version)
    img_sha = sha(img_path)
    xml_sha = sha(xml_path)
    (bbox / "metadata" / "class_mapping.json").write_text(json.dumps({wnid: [0, "tench"]}), encoding="utf-8")

    src_row = {
        "source_image_id": sid, "split": "validation", "wnid": wnid, "class_id": 0, "class_name": "tench",
        "image": img_rel, "xml": xml_rel, "orig_width": 24, "orig_height": 18,
        "sha": img_sha, "xml_sha": xml_sha, "dhash": "0" * 16,
        "valid_boxes": 1, "rejected_boxes": 0, "warning": False, "error": "",
        "original": img_rel, "annotation": xml_rel, "corrected": False,
    }
    box_row = {
        "instance_id": iid, "source_image_id": sid, "split": "validation", "wnid": wnid,
        "idx": 0, "ordinal": 0, "raw": [6, 4, 18, 14], "xy": [6, 4, 18, 14],
        "corrected": False, "truncated": False,
    }
    pq.write_table(pa.Table.from_pylist([src_row], schema=schemas["bbox_source_manifest"]),
                   bbox / "metadata" / "source_manifest.parquet")
    pq.write_table(pa.Table.from_pylist([box_row], schema=schemas["bbox_bounding_box_manifest"]),
                   bbox / "metadata" / "bounding_box_manifest.parquet")

    defaults = {}
    for field in schemas["metadata"]:
        if not field.nullable:
            t = str(field.type)
            defaults[field.name] = (
                "" if t == "string" else 0 if t in ("int32", "int64") else 0.0 if t == "float"
                else False if t == "bool" else b"" if t == "binary" else []
            )

    method_fields = {
        "component_filtering_strategy": filtering_strategy,
        "boundary_expansion_strategy": "D_adapt",
        "feature_extractor_architecture": "none" if filtering_strategy == "C0" else ARCH,
        "feature_extractor_checkpoint": "none" if filtering_strategy == "C0" else f"{DINO}:{HASH[DINO]}",
        "similarity_threshold": None if filtering_strategy == "C0" else 0.3,
        "component_similarity_scores": {},
        "component_rejection_reasons": {},
        "rejected_component_ids": [],
        "original_bbox_xyxy": [6, 4, 18, 14], "corrected_bbox_xyxy": [6, 4, 18, 14],
        "xml_ordinal": 0, "num_target_boxes_in_image": 1,
        "segmentation_model": "hq_sam2", "segmentation_checkpoint": SAM,
        "segmentation_checkpoint_sha256": HASH[SAM],
    }

    if all_empty:
        fg_row = {
            **defaults,
            **method_fields,
            "instance_id": iid, "source_image_id": sid, "source_split": "validation", "box_idx": 0,
            "wnid": wnid, "class_id": 0, "class_name": "tench",
            "schema_version": schema_version, "preprocessing_version": pv,
            "run_id": "run_smoke_test", "master_seed": 42,
            "orig_width": 24, "orig_height": 18,
            "raw_bbox_xyxy": [6, 4, 18, 14], "corrected_bbox_xyxy": [6, 4, 18, 14],
            "bbox_image_path": img_rel, "bbox_annotation_path": xml_rel,
            "source_image_sha256": img_sha, "source_xml_sha256": xml_sha,
            "mask_encoding_version": "packbits_v1", "mask_bit_order": "big",
            "foreground_pixel_count": 0, "background_pixel_count": 0,
            "qc_status": "REJECTED", "disposition": "REJECTED",
            "active_membership": False, "extraction_failure_reason": "EMPTY_MASK",
        }
        component_rows = []
        if schema_version == "1.3.0":
            fg_row["storage_layout"] = "native_tight_rect_v1"
        centring_rows = []
        rect_rows = []
        split_rows = []
    else:
        y0, y1, x0, x1 = 4, 14, 6, 18
        ch, cw = y1 - y0, x1 - x0
        crop_mask = np.zeros((ch, cw), dtype=bool)
        crop_mask[0, 0] = crop_mask[-1, -1] = True
        crop_mask[1:9, 2:10] = True
        fg_rgb = np.where(crop_mask[..., None], decoded_rgb[y0:y1, x0:x1], np.uint8(0))
        fg_rel = f"images/validation/{wnid}/{iid}.png"
        fg_path = fg / fg_rel
        if schema_version == "1.3.0":
            stored_rgb = fg_rgb
            stored_mask = crop_mask
            geom_fields = {
                "storage_layout": "native_tight_rect_v1",
                "stored_height": ch, "stored_width": cw,
                "canvas_size": None, "pad_top": None, "pad_bottom": None,
                "pad_left": None, "pad_right": None, "dx": None, "dy": None,
            }
            fg_px = int(crop_mask.sum())
            bg_px = ch * cw - fg_px
            centring_rows = [[iid, f"{ch}x{cw}", str(fg_px), "true"]]
            rect_rows = [[iid, str(cw), str(ch), str(cw), str(ch), str(fg_px), "true"]]
        else:
            s = max(ch, cw)
            pt, pl = (s - ch) // 2, (s - cw) // 2
            pb, pr = s - ch - pt, s - cw - pl
            stored_rgb = np.zeros((s, s, 3), dtype=np.uint8)
            stored_mask = np.zeros((s, s), dtype=bool)
            stored_rgb[pt : pt + ch, pl : pl + cw] = fg_rgb
            stored_mask[pt : pt + ch, pl : pl + cw] = crop_mask
            geom_fields = {
                "canvas_size": s, "pad_top": pt, "pad_bottom": pb,
                "pad_left": pl, "pad_right": pr, "dx": pl - x0, "dy": pt - y0,
            }
            fg_px = int(stored_mask.sum())
            bg_px = s * s - fg_px
            centring_rows = [[iid, str(s), str(fg_px), "true"]]
            rect_rows = []
        Image.fromarray(stored_rgb).save(fg_path, format="PNG")
        packed = pack_mask(stored_mask)
        fg_row = {
            **defaults,
            **method_fields,
            **packed,
            **geom_fields,
            "instance_id": iid, "source_image_id": sid, "source_split": "validation", "box_idx": 0,
            "wnid": wnid, "class_id": 0, "class_name": "tench",
            "schema_version": schema_version, "preprocessing_version": pv,
            "run_id": "run_smoke_test", "master_seed": 42,
            "orig_width": 24, "orig_height": 18,
            "raw_bbox_xyxy": [6, 4, 18, 14], "corrected_bbox_xyxy": [6, 4, 18, 14],
            "crop_bbox_xyxy": [x0, y0, x1, y1],
            "crop_x0": x0, "crop_y0": y0, "crop_w": cw, "crop_h": ch,
            "raw_mask_area_px": fg_px, "component_filtered_mask_area_px": fg_px,
            "expanded_mask_area_px": fg_px, "background_pixel_count": bg_px,
            "bbox_image_path": img_rel, "bbox_annotation_path": xml_rel,
            "final_image_path": fg_rel,
            "source_image_sha256": img_sha, "source_xml_sha256": xml_sha,
            "final_image_sha256": sha(fg_path),
            "qc_status": "PASS", "disposition": "PASS", "active_membership": True,
        }
        ids = [f"{iid}__comp_{i:03d}" for i in range(1, 4)]
        fg_row.update(connected_component_count=3, reference_component_id=ids[0],
                      secondary_component_ids=ids[1:], accepted_component_ids=ids,
                      largest_component_area_px=64, largest_component_fraction=64 / fg_px)
        component_rows = [[iid, cid, area, True, "", "PASS_C0_RAW_MASK_ALL_COMPONENTS"]
                          for cid, area in zip(ids, (64, 1, 1))]
        split_rows = [[iid, wnid, fg_rel]]

    pq.write_table(pa.Table.from_pylist([fg_row], schema=schemas["metadata"]),
                   fg / "annotations" / "metadata.parquet")
    repro_payload = {
        "schema_version": schema_version,
        "preprocessing_version": pv,
        "component_filtering_strategy": filtering_strategy,
        "boundary_expansion_strategy": "D_adapt",
        "run_id": "run_smoke_test",
    }
    if schema_version == "1.3.0":
        repro_payload["storage_layout"] = "native_tight_rect_v1"
    (fg / "reports" / "REPRODUCIBILITY_MANIFEST.json").write_text(
        json.dumps(repro_payload),
        encoding="utf-8",
    )
    with (fg / "reports" / "CENTRING_VERIFICATION.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "size", "pixels", "exact_alignment"])
        w.writerows(centring_rows)
    if schema_version == "1.3.0":
        with (fg / "reports" / "RECTANGULAR_CROP_VERIFICATION.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "crop_w", "crop_h", "stored_width", "stored_height", "pixels", "tight_bounds_exact"])
            w.writerows(rect_rows)
    for split_name, rows in (("train", []), ("validation", split_rows)):
        with (fg / "splits" / f"{split_name}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["instance_id", "wnid", "image"])
            w.writerows(rows)
    for name, hdr in (("FAILED_INSTANCES.csv", ["id", "reason"]), ("EXCLUDED_IMAGES.csv", ["id", "reason"])):
        with (fg / "reports" / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(hdr)
            if name == "FAILED_INSTANCES.csv" and all_empty:
                writer.writerow([iid, "EMPTY_MASK"])
    with (fg / "components/metadata/components.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["instance", "id", "area", "keep", "score", "reason"])
        writer.writerows(component_rows)
    with (fg / "reports/SOURCE_DATASET_STATISTICS.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "wnid", "valid_boxes", "invalid_or_mismatch", "exclusion"])
        writer.writerow([sid, "validation", wnid, 1, 0, ""])

    cfg_path = root / "cfg_v13.yaml"
    cfg_path.write_text(
        f"destination: {root.parent}\nsmoke_dir: {root.name}\nschema_version: {schema_version}\n"
        f"preprocessing_version: '{pv}'\ncomponent_filtering_strategy: {filtering_strategy}\n",
        encoding="utf-8",
    )
    return cfg_path


class VerifyConstructedDatasetsTests(unittest.TestCase):
    def _smoke_config(self, smoke_root, schema_version):
        if not smoke_root.is_dir():
            self.skipTest(f"Historical smoke dataset unavailable: {smoke_root}")
        cfg = yaml.safe_load((REPO_ROOT / "configs/production.yaml").read_text(encoding="utf8"))
        cfg.update(destination=str(smoke_root.parent), smoke_dir=smoke_root.name,
                   schema_version=schema_version, preprocessing_version="1.2",
                   component_filtering_strategy="C2")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "smoke.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf8")
        return path

    def test_smoke_v12_passes_full_integrity_and_reconciliation(self):
        smoke_root = Path("C:/OSR-Training/acquisition/smoke-v1.2")
        cfg_path = self._smoke_config(smoke_root, "1.2.0")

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
        smoke_root = Path("C:/OSR-Training/acquisition/smoke-v1.2")
        cfg_path = self._smoke_config(smoke_root, "1.2.0")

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
        smoke_root = Path("C:/OSR-Training/acquisition/smoke-v1.2")
        cfg_path = self._smoke_config(smoke_root, "1.2.0")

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

    def test_smoke_v13_passes_if_present(self):
        smoke_root = Path("C:/OSR-Training/acquisition/smoke-v1.3")
        cfg_path = self._smoke_config(smoke_root, "1.3.0")
        report = verify_constructed_datasets(config_path=cfg_path, smoke=True, full_pixel_check=True)
        self.assertTrue(report["passed"], msg=report["errors"])
        self.assertEqual(report["status"], "SMOKE_VERIFIED")
        self.assertEqual(report["schema_version"], "1.3.0")
        self.assertEqual(report["storage_layouts"], ["native_tight_rect_v1"])
        self.assertEqual(report["integrity_checks"]["tight_bounds_errors"], 0)
        self.assertEqual(report["integrity_checks"]["source_rgb_reconstruction_errors"], 0)

    def test_smoke_v13_c0_passes_if_present(self):
        smoke_root = Path("C:/OSR-Training/v1.3-c0/smoke-v1.3-c0")
        cfg_path = REPO_ROOT / "configs/production.yaml"
        if not smoke_root.is_dir() or not cfg_path.is_file():
            self.skipTest("C:/OSR-Training/v1.3-c0/smoke-v1.3-c0 not present")
        report = verify_constructed_datasets(config_path=cfg_path, smoke=True, full_pixel_check=True)
        self.assertTrue(report["passed"], msg=report["errors"])
        self.assertEqual(report["status"], "SMOKE_VERIFIED")
        self.assertEqual(report["schema_version"], "1.3.0")
        self.assertEqual(report["preprocessing_versions"], ["1.3"])
        self.assertEqual(report["component_filtering_strategies"], ["C0"])
        self.assertEqual(report["storage_layouts"], ["native_tight_rect_v1"])
        self.assertEqual(report["integrity_checks"]["c0_invariant_errors"], 0)
        self.assertEqual(report["integrity_checks"]["tight_bounds_errors"], 0)
        self.assertEqual(report["integrity_checks"]["source_rgb_reconstruction_errors"], 0)

    def test_v13_synthetic_invariants_all_empty_and_tamper_detection(self):
        # 1) Valid synthetic v1.3.0 C0 tight-rect dataset passes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "smoke-v1.3-c0"
            cfg_path = _build_synthetic_v13_dataset(root, all_empty=False, filtering_strategy="C0")
            report = verify_constructed_datasets(config_path=cfg_path, dataset_root=root, smoke=True, full_pixel_check=True)
            self.assertTrue(report["passed"], msg=report["errors"])
            self.assertEqual(report["schema_version"], "1.3.0")
            self.assertEqual(report["preprocessing_versions"], ["1.3"])
            self.assertEqual(report["component_filtering_strategies"], ["C0"])
            self.assertEqual(report["integrity_checks"]["c0_invariant_errors"], 0)
            self.assertEqual(report["integrity_checks"]["tight_bounds_errors"], 0)
            self.assertEqual(report["integrity_checks"]["source_rgb_reconstruction_errors"], 0)

            fg_pq = root / "ImageNet-Instance-Foreground" / "annotations" / "metadata.parquet"
            tbl = pq.read_table(fg_pq)
            row = tbl.to_pylist()[0]

            # Corrupt C0 invariants (fake DINOv2 values, non-empty rejected_component_ids, threshold, SIMILARITY_UNCERTAIN, filtered!=raw)
            for bad_patch in (
                {"feature_extractor_architecture": ARCH},
                {"feature_extractor_checkpoint": f"{DINO}:{HASH[DINO]}"},
                {"similarity_threshold": 0.3},
                {"rejected_component_ids": ["ILSVRC2012_val_00000001__box_00__comp_002"]},
                {"qc_flags": ["SIMILARITY_UNCERTAIN"]},
                {"component_filtered_mask_area_px": int(row["raw_mask_area_px"]) - 1},
                {"component_filtering_strategy": "C2"},
                {"expanded_mask_area_px": 1},
                {"boundary_expansion_radius_px": 99},
                {"additional_retained_px": -1},
                {"accepted_component_ids": []},
            ):
                bad_c0_row = {**row, **bad_patch}
                pq.write_table(pa.Table.from_pylist([bad_c0_row], schema=tbl.schema), fg_pq)
                c0_rep = verify_constructed_datasets(config_path=cfg_path, dataset_root=root, smoke=True, full_pixel_check=True)
                self.assertFalse(c0_rep["passed"])
                self.assertGreater(c0_rep["integrity_checks"]["c0_invariant_errors"], 0)

            # Corrupt mask_packed trailing padding bit -> fails
            bad_mask = bytearray(row["mask_packed"])
            bad_mask[-1] ^= 0x01
            bad_row = {**row, "mask_packed": bytes(bad_mask),
                       "mask_packed_sha256": hashlib.sha256(bytes(bad_mask)).hexdigest()}
            pq.write_table(pa.Table.from_pylist([bad_row], schema=tbl.schema), fg_pq)
            bad_report = verify_constructed_datasets(config_path=cfg_path, dataset_root=root, smoke=True, full_pixel_check=True)
            self.assertFalse(bad_report["passed"])
            self.assertGreater(bad_report["integrity_checks"]["png_mask_errors"], 0)

            # Non-null canvas_size in v1.3.0 -> fails
            bad_sq = {**row, "canvas_size": 12}
            pq.write_table(pa.Table.from_pylist([bad_sq], schema=tbl.schema), fg_pq)
            sq_report = verify_constructed_datasets(config_path=cfg_path, dataset_root=root, smoke=True, full_pixel_check=True)
            self.assertFalse(sq_report["passed"])
            self.assertTrue(any("1.3.0" in e for e in sq_report["errors"]))

            for bad_patch in ({"class_id": 999999}, {"class_name": "wrong"}, {"box_idx": 99},
                              {"xml_ordinal": 99}, {"corrected_bbox_xyxy": [0, 0, 1, 1]},
                              {"original_bbox_xyxy": [0, 0, 1, 1]}):
                pq.write_table(pa.Table.from_pylist([{**row, **bad_patch}], schema=tbl.schema), fg_pq)
                result = verify_constructed_datasets(config_path=cfg_path, dataset_root=root, smoke=True, full_pixel_check=True)
                self.assertFalse(result["passed"])
                self.assertGreater(result["integrity_checks"]["annotation_identity_errors"], 0)

        # 2) Historical schema 1.3.0 C2 ("1.2") AND schema 1.2.0 C2 ("1.2") backward compatibility
        for sv_hist, name_hist in (("1.3.0", "smoke-v1.3"), ("1.2.0", "smoke-v1.2")):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / name_hist
                cfg_path = _build_synthetic_v13_dataset(
                    root,
                    all_empty=False,
                    schema_version=sv_hist,
                    filtering_strategy="C2",
                    preprocessing_version="1.2",
                )
                rep_hist = verify_constructed_datasets(config_path=cfg_path, dataset_root=root, smoke=True, full_pixel_check=True)
                self.assertTrue(rep_hist["passed"], msg=rep_hist["errors"])
                self.assertEqual(rep_hist["schema_version"], sv_hist)
                self.assertEqual(rep_hist["preprocessing_versions"], ["1.2"])
                self.assertEqual(rep_hist["component_filtering_strategies"], ["C2"])

        # 3) All-failed-instances source preservation (0 PNGs, 0 split rows, source + box retained)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "smoke-empty"
            cfg_path = _build_synthetic_v13_dataset(root, all_empty=True, filtering_strategy="C0")
            report = verify_constructed_datasets(config_path=cfg_path, dataset_root=root, smoke=True, full_pixel_check=True)
            self.assertTrue(report["passed"], msg=report["errors"])
            self.assertEqual(report["stored_original_sources"], 1)
            self.assertEqual(report["empty_or_rejected_foreground_instances"], 1)

            # Adding rejected instance to splits/validation.csv must fail closed
            with (root / "ImageNet-Instance-Foreground" / "splits" / "validation.csv").open("a", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(["ILSVRC2012_val_00000001__box_00", "n01440764", "fake.png"])
            bad_split = verify_constructed_datasets(config_path=cfg_path, dataset_root=root, smoke=True, full_pixel_check=True)
            self.assertFalse(bad_split["passed"])
            self.assertTrue(any("Split reconciliation" in e for e in bad_split["errors"]))

    def test_production_empty_accounting_and_method_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            cfg = _build_synthetic_v13_dataset(root, all_empty=True)
            cfg.write_text(cfg.read_text() + "devkit: test\n", encoding="utf8")
            analysis = Path(tmp) / "analysis"
            analysis.mkdir()
            sid = "ILSVRC2012_val_00000001"
            iid = sid + "__box_00"
            for kind, column, value in (("sources", "source_image_id", sid), ("boxes", "instance_id", iid)):
                table = pa.table({column: [value]})
                pq.write_table(table, analysis / f"val_eligible_{kind}.parquet")
                pq.write_table(table.slice(0, 0), analysis / f"train_eligible_{kind}.parquet")
            with patch.multiple(_MOD, EXPECTED_TRAIN_SOURCES=0, EXPECTED_TRAIN_BOXES=0,
                                EXPECTED_VAL_SOURCES=1, EXPECTED_VAL_BOXES=1,
                                EXPECTED_TOTAL_SOURCES=1, EXPECTED_TOTAL_BOXES=1), \
                    patch.object(_MOD, "official_class_mapping", return_value=({"n01440764": [0, "tench"]}, ["n01440764"])), \
                    patch.object(_MOD, "_production_provenance", return_value=(None, None)):
                report = verify_constructed_datasets(config_path=cfg, dataset_root=root, smoke=False, full_pixel_check=True, analysis_dir=analysis)
                self.assertTrue(report["passed"], report["errors"])
                self.assertEqual(report["empty_or_rejected_foreground_instances"], 1)
                self.assertEqual(report["failed_instances"], 0)
                failed_csv = root / "ImageNet-Instance-Foreground/reports/FAILED_INSTANCES.csv"
                failed_csv.write_text("id,reason\n", encoding="utf8")
                report = verify_constructed_datasets(config_path=cfg, dataset_root=root, smoke=False, full_pixel_check=True, analysis_dir=analysis)
                self.assertFalse(report["passed"])
                self.assertTrue(any("Failed/rejected" in error for error in report["errors"]))

                # Production config must reject historical C2 despite valid native artifacts.
                legacy = Path(tmp) / "legacy"
                legacy_cfg = _build_synthetic_v13_dataset(legacy, filtering_strategy="C2")
                legacy_cfg.write_text(cfg.read_text(), encoding="utf8")
                report = verify_constructed_datasets(config_path=legacy_cfg, dataset_root=legacy, smoke=False, full_pixel_check=True, analysis_dir=analysis)
                self.assertFalse(report["passed"])
                self.assertTrue(any("methodology" in error.lower() for error in report["errors"]))

    def test_mixed_success_and_empty_production_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            cfg = _build_synthetic_v13_dataset(root)
            cfg.write_text(cfg.read_text() + "devkit: test\n", encoding="utf8")
            bbox = root / "ImageNet-BBox"
            fg = root / "ImageNet-Instance-Foreground"
            sid, wnid = "ILSVRC2012_val_00000001", "n01440764"
            xml = bbox / f"annotations/validation/{sid}.xml"
            obj = f"<object><name>{wnid}</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>3</xmax><ymax>3</ymax></bndbox></object>"
            xml.write_text(xml.read_text().replace("</annotation>", obj + "</annotation>"), encoding="utf8")
            xml_sha = sha(xml)
            source_path = bbox / "metadata/source_manifest.parquet"
            source_table = pq.read_table(source_path)
            source_row = source_table.to_pylist()[0]
            pq.write_table(pa.Table.from_pylist([{**source_row, "xml_sha": xml_sha}], schema=source_table.schema), source_path)
            box_path = bbox / "metadata/bounding_box_manifest.parquet"
            box_table = pq.read_table(box_path)
            first_box = box_table.to_pylist()[0]
            empty_id = f"{sid}__box_01"
            xy = [1, 1, 3, 3]
            second_box = {**first_box, "instance_id": empty_id, "idx": 1, "ordinal": 1, "raw": xy, "xy": xy}
            pq.write_table(pa.Table.from_pylist([first_box, second_box], schema=box_table.schema), box_path)
            fg_path = fg / "annotations/metadata.parquet"
            fg_table = pq.read_table(fg_path)
            first = {**fg_table.to_pylist()[0], "source_xml_sha256": xml_sha, "num_target_boxes_in_image": 2}
            second = {**first, **dict.fromkeys(_MOD._NULL_EMPTY_FIELDS_V13), "mask_packed": None,
                      "instance_id": empty_id, "xml_ordinal": 1, "box_idx": 1,
                      "original_bbox_xyxy": xy, "corrected_bbox_xyxy": xy,
                      "raw_mask_area_px": 0, "component_filtered_mask_area_px": 0, "expanded_mask_area_px": 0,
                      "foreground_pixel_count": 0, "background_pixel_count": 0, "largest_component_area_px": 0,
                      "largest_component_fraction": 0.0, "connected_component_count": 0, "reference_component_id": None,
                      "accepted_component_ids": [], "secondary_component_ids": [], "qc_status": "REJECTED",
                      "qc_flags": ["EMPTY_MASK"], "disposition": "REJECTED", "active_membership": False,
                      "extraction_failure_reason": "EMPTY_MASK"}
            pq.write_table(pa.Table.from_pylist([first, second], schema=fg_table.schema), fg_path)
            (fg / "reports/FAILED_INSTANCES.csv").write_text(f"id,reason\n{empty_id},EMPTY_MASK\n", encoding="utf8")
            (fg / "reports/SOURCE_DATASET_STATISTICS.csv").write_text(
                f"id,split,wnid,valid_boxes,invalid_or_mismatch,exclusion\n{sid},validation,{wnid},2,0,\n", encoding="utf8")
            analysis = Path(tmp) / "analysis"
            analysis.mkdir()
            for kind, column, values in (("sources", "source_image_id", [sid]), ("boxes", "instance_id", [first_box["instance_id"], empty_id])):
                table = pa.table({column: values})
                pq.write_table(table, analysis / f"val_eligible_{kind}.parquet")
                pq.write_table(table.slice(0, 0), analysis / f"train_eligible_{kind}.parquet")
            with patch.multiple(_MOD, EXPECTED_TRAIN_SOURCES=0, EXPECTED_TRAIN_BOXES=0,
                                EXPECTED_VAL_SOURCES=1, EXPECTED_VAL_BOXES=2,
                                EXPECTED_TOTAL_SOURCES=1, EXPECTED_TOTAL_BOXES=2), \
                    patch.object(_MOD, "official_class_mapping", return_value=({wnid: [0, "tench"]}, [wnid])), \
                    patch.object(_MOD, "_production_provenance", return_value=(None, None)):
                result = verify_constructed_datasets(config_path=cfg, dataset_root=root, smoke=False, full_pixel_check=True, analysis_dir=analysis)
            self.assertTrue(result["passed"], result["errors"])
            self.assertEqual((result["successful_nonempty_foreground_instances"], result["empty_or_rejected_foreground_instances"], result["failed_instances"]), (1, 1, 0))



if __name__ == "__main__":
    unittest.main()
