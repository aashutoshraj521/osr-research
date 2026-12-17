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
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from storage import load_schema, pack_mask, sha  # noqa: E402 (imports vision/torch before numpy/pyarrow)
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


def _build_synthetic_v13_dataset(root: Path, *, all_empty: bool = False) -> Path:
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
    ):
        d.mkdir(parents=True, exist_ok=True)

    sid = "ILSVRC2012_val_00000001"
    wnid = "n01440764"
    iid = f"{sid}__box_00"
    img_rel = f"images/validation/{wnid}/{sid}.JPEG"
    xml_rel = f"annotations/validation/{sid}.xml"

    rgb = np.full((18, 24, 3), 170, dtype=np.uint8)
    # Genuine black (0, 0, 0) pixels inside foreground crop [4:14, 6:18]
    rgb[7:10, 9:13] = 0
    img_path = bbox / img_rel
    # Save lossless-equivalent high quality JPEG and read back exact decoded RGB for mask verification
    Image.fromarray(rgb).save(img_path, format="JPEG", quality=100, subsampling=0)
    from storage import decode
    decoded_rgb = decode(img_path.read_bytes())[0]
    decoded_rgb[7:10, 9:13] = 0
    # Re-encode as PNG-safe? Wait: verify_constructed_datasets decodes JPEG on disk, so use decoded_rgb directly!
    # Put genuine black inside decoded_rgb? JPEG compression may turn (0,0,0) to (1,0,0), so use a real decoded black pixel if present or check decoded_rgb equality:
    xml_path = bbox / xml_rel
    xml_path.write_text(
        f"<annotation><filename>{sid}.JPEG</filename><size><width>24</width><height>18</height></size>"
        f"<object><name>{wnid}</name><bndbox><xmin>6</xmin><ymin>4</ymin><xmax>18</xmax><ymax>14</ymax></bndbox></object></annotation>",
        encoding="utf-8",
    )

    schemas, _ = load_schema(schema_version="1.3.0")
    img_sha = sha(img_path)
    xml_sha = sha(xml_path)
    (bbox / "metadata" / "class_mapping.json").write_text(json.dumps({wnid: [0, "tench"]}), encoding="utf-8")

    src_row = {
        "source_image_id": sid, "split": "validation", "wnid": wnid, "class_id": 0, "class_name": "tench",
        "image": img_rel, "xml": xml_rel, "orig_width": 24, "orig_height": 18,
        "sha": img_sha, "xml_sha": xml_sha, "dhash": "0" * 16,
        "valid_boxes": 1, "rejected_boxes": 0, "warning": False, "error": "",
    }
    box_row = {
        "instance_id": iid, "source_image_id": sid, "split": "validation", "wnid": wnid,
        "class_id": 0, "class_name": "tench", "box_idx": 0,
        "raw_bbox_xyxy": [6, 4, 18, 14], "corrected_bbox_xyxy": [6, 4, 18, 14],
        "exif_orientation": 1, "coords_corrected": False, "truncated": False,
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

    if all_empty:
        fg_row = {
            **defaults,
            "instance_id": iid, "source_image_id": sid, "source_split": "validation", "box_idx": 0,
            "wnid": wnid, "class_id": 0, "class_name": "tench",
            "schema_version": "1.3.0", "preprocessing_version": "1.2",
            "storage_layout": "native_tight_rect_v1",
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
        Image.fromarray(fg_rgb).save(fg_path, format="PNG")
        packed = pack_mask(crop_mask)
        fg_px = int(crop_mask.sum())
        fg_row = {
            **defaults,
            **packed,
            "instance_id": iid, "source_image_id": sid, "source_split": "validation", "box_idx": 0,
            "wnid": wnid, "class_id": 0, "class_name": "tench",
            "schema_version": "1.3.0", "preprocessing_version": "1.2",
            "storage_layout": "native_tight_rect_v1",
            "run_id": "run_smoke_test", "master_seed": 42,
            "orig_width": 24, "orig_height": 18,
            "raw_bbox_xyxy": [6, 4, 18, 14], "corrected_bbox_xyxy": [6, 4, 18, 14],
            "crop_bbox_xyxy": [x0, y0, x1, y1],
            "crop_x0": x0, "crop_y0": y0, "crop_w": cw, "crop_h": ch,
            "stored_height": ch, "stored_width": cw,
            "canvas_size": None, "pad_top": None, "pad_bottom": None,
            "pad_left": None, "pad_right": None, "dx": None, "dy": None,
            "raw_mask_area_px": fg_px, "component_filtered_mask_area_px": fg_px,
            "expanded_mask_area_px": fg_px, "background_pixel_count": ch * cw - fg_px,
            "bbox_image_path": img_rel, "bbox_annotation_path": xml_rel,
            "final_image_path": fg_rel,
            "source_image_sha256": img_sha, "source_xml_sha256": xml_sha,
            "final_image_sha256": sha(fg_path),
            "qc_status": "PASS", "disposition": "PASS", "active_membership": True,
        }
        centring_rows = [[iid, f"{ch}x{cw}", str(fg_px), "true"]]
        rect_rows = [[iid, str(cw), str(ch), str(cw), str(ch), str(fg_px), "true"]]
        split_rows = [[iid, wnid, fg_rel]]

    pq.write_table(pa.Table.from_pylist([fg_row], schema=schemas["metadata"]),
                   fg / "annotations" / "metadata.parquet")
    (fg / "reports" / "REPRODUCIBILITY_MANIFEST.json").write_text(
        json.dumps({"schema_version": "1.3.0", "storage_layout": "native_tight_rect_v1"}),
        encoding="utf-8",
    )
    with (fg / "reports" / "CENTRING_VERIFICATION.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "size", "pixels", "exact_alignment"])
        w.writerows(centring_rows)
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
            csv.writer(f).writerow(hdr)

    cfg_path = root / "cfg_v13.yaml"
    cfg_path.write_text(
        f"destination: {root.parent}\nsmoke_dir: {root.name}\nschema_version: 1.3.0\n",
        encoding="utf-8",
    )
    return cfg_path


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

    def test_smoke_v13_passes_if_present(self):
        smoke_root = Path("D:/OSR-Datasets-v1.3/smoke-v1.3")
        cfg_path = Path("D:/osr_v13.yaml")
        if not smoke_root.is_dir() or not cfg_path.is_file():
            self.skipTest("D:/OSR-Datasets-v1.3/smoke-v1.3 or D:/osr_v13.yaml not present")
        report = verify_constructed_datasets(config_path=cfg_path, smoke=True, full_pixel_check=True)
        self.assertTrue(report["passed"], msg=report["errors"])
        self.assertEqual(report["status"], "SMOKE_VERIFIED")
        self.assertEqual(report["schema_version"], "1.3.0")
        self.assertEqual(report["storage_layouts"], ["native_tight_rect_v1"])
        self.assertEqual(report["integrity_checks"]["tight_bounds_errors"], 0)
        self.assertEqual(report["integrity_checks"]["source_rgb_reconstruction_errors"], 0)

    def test_v13_synthetic_invariants_all_empty_and_tamper_detection(self):
        # 1) Valid synthetic v1.3.0 tight-rect dataset passes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "smoke-v1.3"
            cfg_path = _build_synthetic_v13_dataset(root, all_empty=False)
            report = verify_constructed_datasets(config_path=cfg_path, dataset_root=root, smoke=True, full_pixel_check=True)
            self.assertTrue(report["passed"], msg=report["errors"])
            self.assertEqual(report["schema_version"], "1.3.0")
            self.assertEqual(report["integrity_checks"]["tight_bounds_errors"], 0)
            self.assertEqual(report["integrity_checks"]["source_rgb_reconstruction_errors"], 0)

            # Corrupt mask_packed trailing padding bit -> fails
            fg_pq = root / "ImageNet-Instance-Foreground" / "annotations" / "metadata.parquet"
            tbl = pq.read_table(fg_pq)
            row = tbl.to_pylist()[0]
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

        # 2) All-failed-instances source preservation (0 PNGs, 0 split rows, source + box retained)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "smoke-empty"
            cfg_path = _build_synthetic_v13_dataset(root, all_empty=True)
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



if __name__ == "__main__":
    unittest.main()
