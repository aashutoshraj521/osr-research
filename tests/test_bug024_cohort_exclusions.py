"""Focused unit tests for BUG-024 cohort-level conflicting-WNID exact SHA-256 exclusion policy."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import torch  # Windows DLL init order before pyarrow/numpy.

import experiments.cohort as cohort_mod
from standard_vit.data import ClassSplit, paired_samples

REPO = Path(__file__).resolve().parents[1]


def _sha_bytes(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _write_fixture(
    root: Path,
    *,
    specs: list[dict],
    reverse_rows: bool = False,
) -> tuple[Path, Path, Path]:
    bbox = root / "ImageNet-BBox"
    fg = root / "ImageNet-Instance-Foreground"
    for p in (fg / "annotations", fg / "splits", bbox / "metadata"):
        p.mkdir(parents=True, exist_ok=True)
    wnids = ["n00000001", "n00000002", "n00000003", "n00000004", "n00000005", "n00000006"]
    split_manifest = {
        "schema": 1,
        "partition_name": "bug024_test",
        "approved": True,
        "status": "APPROVED",
        "known_train": wnids[:2],
        "known_validation": wnids[:2],
        "known_test": wnids[:2],
        "unknown_validation": wnids[2:4],
        "unknown_test": wnids[4:6],
        "unknown_difficulty": {wnids[4]: "semantically_adjacent", wnids[5]: "semantically_distant"},
        "master_seed": 42,
        "uses_test_performance": False,
    }
    split_path = root / "class_split.json"
    split_path.write_text(json.dumps(split_manifest), encoding="utf-8")

    cols = [
        "instance_id", "source_image_id", "source_split", "box_idx", "wnid",
        "disposition", "active_membership", "bbox_image_path", "final_image_path",
        "source_image_sha256", "final_image_sha256", "bbox_annotation_path", "source_xml_sha256",
    ]
    meta_rows = []
    train_csv, val_csv = [], []
    written_xml: dict[Path, str] = {}

    for item in specs:
        sid = item["sid"]
        split = item["split"]
        wnid = item["wnid"]
        box_idx = item.get("box_idx", 0)
        iid = f"{sid}__box_{box_idx:02d}"
        src_sha = item.get("src_sha") or _sha_bytes(f"src:{sid}")
        fg_sha = _sha_bytes(f"fg:{iid}")
        rel_xml = f"annotations/{split}/{sid}.xml"
        xml_path = bbox / rel_xml
        xml_path.parent.mkdir(parents=True, exist_ok=True)
        if xml_path not in written_xml:
            xml_el = ET.Element("annotation")
            for tag in item.get("xml_tags", [wnid]):
                obj = ET.SubElement(xml_el, "object")
                ET.SubElement(obj, "name").text = tag
            xml_bytes = ET.tostring(xml_el, encoding="utf-8")
            xml_path.write_bytes(xml_bytes)
            written_xml[xml_path] = hashlib.sha256(xml_bytes).hexdigest()
        xml_sha = written_xml[xml_path]

        rel_img = f"images/{split}/{wnid}/{sid}.JPEG"
        rel_fg = f"images/{split}/{wnid}/{iid}.png"
        for full_p in (bbox / rel_img, fg / rel_fg):
            full_p.parent.mkdir(parents=True, exist_ok=True)
            if not full_p.exists():
                full_p.write_bytes(b"fixture")

        disp = item.get("disp", "PASS")
        active = item.get("active", True)
        meta_rows.append({
            "instance_id": iid,
            "source_image_id": sid,
            "source_split": split,
            "box_idx": box_idx,
            "wnid": wnid,
            "disposition": disp,
            "active_membership": str(active).lower(),
            "bbox_image_path": rel_img,
            "final_image_path": rel_fg,
            "source_image_sha256": src_sha,
            "final_image_sha256": fg_sha,
            "bbox_annotation_path": rel_xml,
            "source_xml_sha256": xml_sha,
        })
        if active and disp in ("PASS", "FLAGGED_FOR_REVIEW"):
            (train_csv if split == "train" else val_csv).append((iid, wnid, rel_fg))

    if reverse_rows:
        meta_rows = list(reversed(meta_rows))
    with (fg / "annotations" / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(meta_rows)
    for name, rows in (("train.csv", train_csv), ("validation.csv", val_csv)):
        with (fg / "splits" / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["instance_id", "wnid", "image"])
            w.writerows(rows)
    return bbox, fg, split_path


def _base_valid_specs() -> list[dict]:
    wnids = ["n00000001", "n00000002", "n00000003", "n00000004", "n00000005", "n00000006"]
    specs = [
        {"sid": "kt0_clean", "split": "train", "wnid": wnids[0], "box_idx": 0},
        {"sid": "kt0_clean", "split": "train", "wnid": wnids[0], "box_idx": 1},
        {"sid": "kt1_clean", "split": "train", "wnid": wnids[1], "box_idx": 0},
    ]
    for k_i, w in enumerate(wnids[:2]):
        for s_i in range(2):
            specs.append({"sid": f"kv_{k_i}_{s_i}", "split": "validation", "wnid": w})
    for u_w in wnids[2:6]:
        specs.append({"sid": f"uv_{u_w}", "split": "validation", "wnid": u_w})
    return specs


class Bug024CohortExclusionTests(unittest.TestCase):
    def test_excludes_all_four_conflicting_wnid_exact_dup_categories_deterministically(self):
        wnids = ["n00000001", "n00000002", "n00000003", "n00000004", "n00000005", "n00000006"]
        sha_kt_only = _sha_bytes("dup_kt_only")
        sha_kt_unused = _sha_bytes("dup_kt_unused")
        sha_unk_only = _sha_bytes("dup_unk_only")
        sha_val_kk = _sha_bytes("dup_val_kk")
        sha_val_ku = _sha_bytes("dup_val_ku")
        sha_val_uu = _sha_bytes("dup_val_uu")

        extra = [
            {"sid": "dup_kt_a", "split": "train", "wnid": wnids[0], "box_idx": 0, "src_sha": sha_kt_only},
            {"sid": "dup_kt_a", "split": "train", "wnid": wnids[0], "box_idx": 1, "src_sha": sha_kt_only},
            {"sid": "dup_kt_b", "split": "train", "wnid": wnids[1], "box_idx": 0, "src_sha": sha_kt_only},
            {"sid": "dup_ku_k", "split": "train", "wnid": wnids[0], "box_idx": 0, "src_sha": sha_kt_unused},
            {"sid": "dup_ku_u", "split": "train", "wnid": wnids[4], "box_idx": 0, "src_sha": sha_kt_unused},
            {"sid": "dup_uu_a", "split": "train", "wnid": wnids[2], "box_idx": 0, "src_sha": sha_unk_only},
            {"sid": "dup_uu_b", "split": "train", "wnid": wnids[5], "box_idx": 0, "src_sha": sha_unk_only},
            {"sid": "dup_vkk_a", "split": "validation", "wnid": wnids[0], "src_sha": sha_val_kk},
            {"sid": "dup_vkk_b", "split": "validation", "wnid": wnids[1], "src_sha": sha_val_kk},
            {"sid": "dup_vku_k", "split": "validation", "wnid": wnids[1], "src_sha": sha_val_ku},
            {"sid": "dup_vku_u", "split": "validation", "wnid": wnids[3], "src_sha": sha_val_ku},
            {"sid": "dup_vuu_a", "split": "validation", "wnid": wnids[2], "src_sha": sha_val_uu},
            {"sid": "dup_vuu_b", "split": "validation", "wnid": wnids[4], "src_sha": sha_val_uu},
        ]

        with TemporaryDirectory() as t1, TemporaryDirectory() as t2:
            b1, f1, s1 = _write_fixture(Path(t1), specs=_base_valid_specs() + extra, reverse_rows=False)
            b2, f2, s2 = _write_fixture(Path(t2), specs=_base_valid_specs() + extra, reverse_rows=True)
            a1, r1 = cohort_mod.build_matched_cohort(
                bbox_root=b1, foreground_root=f1, class_split_path=s1, cohort_version="t_bug024"
            )
            a2, r2 = cohort_mod.build_matched_cohort(
                bbox_root=b2, foreground_root=f2, class_split_path=s2, cohort_version="t_bug024"
            )

            self.assertEqual(a1, a2)
            self.assertEqual(r1["cohort_assignments_sha256"], r2["cohort_assignments_sha256"])
            ev1 = r1["exact_sha256_conflicting_label_exclusions"]
            ev2 = r2["exact_sha256_conflicting_label_exclusions"]
            self.assertEqual(ev1["evidence_sha256"], ev2["evidence_sha256"])
            self.assertEqual(ev1["groups_excluded"], 6)
            self.assertEqual(ev1["sources_excluded"], 12)
            self.assertEqual(ev1["instances_excluded"], 13)
            self.assertEqual(ev1["remaining_exact_sha256_duplicate_groups_in_cohort"], 0)
            self.assertEqual(ev1["affected_class_count"], 6)
            self.assertEqual(
                ev1["by_reason_groups"],
                {
                    "conflicting_unknown_only_train": 1,
                    "known_only_train_conflict": 1,
                    "known_train_matching_unused_unknown_train": 1,
                    "within_validation_known_only_conflict": 1,
                    "within_validation_known_unknown_conflict": 1,
                    "within_validation_unknown_only_conflict": 1,
                },
            )
            assigned_ids = dict(a1)
            for excl_iid in ev1["excluded_instance_ids"]:
                self.assertNotIn(excl_iid, assigned_ids)
            self.assertIn("kt0_clean__box_00", assigned_ids)
            self.assertIn("kt0_clean__box_01", assigned_ids)
            self.assertEqual(r1["class_coverage"]["known_train"]["actual"], 2)
            self.assertEqual(r1["class_coverage"]["unknown_validation"]["actual"], 2)
            self.assertEqual(r1["class_coverage"]["unknown_test"]["actual"], 2)

            cohort_csv = Path(t1) / "cohort.csv"
            report_json = Path(t1) / "report.json"
            cohort_mod.write_cohort_outputs(a1, r1, cohort_csv_path=cohort_csv, report_json_path=report_json)
            samples = paired_samples(
                f1 / "annotations/metadata.csv", cohort_csv, ClassSplit.from_json(s1), b1, f1
            )
            self.assertEqual(len(samples), len(a1))

    def test_cross_official_split_active_exact_duplicate_still_fails_closed(self):
        sha_cross = _sha_bytes("cross_split")
        specs = _base_valid_specs() + [
            {"sid": "cx_tr", "split": "train", "wnid": "n00000001", "src_sha": sha_cross},
            {"sid": "cx_va", "split": "validation", "wnid": "n00000002", "src_sha": sha_cross},
        ]
        with TemporaryDirectory() as tmp:
            b, f, s = _write_fixture(Path(tmp), specs=specs)
            with self.assertRaisesRegex(ValueError, "cross-official-split"):
                cohort_mod.build_matched_cohort(bbox_root=b, foreground_root=f, class_split_path=s)

    def test_same_wnid_active_exact_duplicate_still_fails_closed(self):
        sha_same = _sha_bytes("same_wnid")
        specs = _base_valid_specs() + [
            {"sid": "sw_a", "split": "train", "wnid": "n00000001", "src_sha": sha_same},
            {"sid": "sw_b", "split": "train", "wnid": "n00000001", "src_sha": sha_same},
        ]
        with TemporaryDirectory() as tmp:
            b, f, s = _write_fixture(Path(tmp), specs=specs)
            with self.assertRaisesRegex(ValueError, "same-WNID"):
                cohort_mod.build_matched_cohort(bbox_root=b, foreground_root=f, class_split_path=s)

    def test_exclusion_causing_missing_class_coverage_fails_closed(self):
        sha_drop_all = _sha_bytes("drop_uval_class")
        specs = [s for s in _base_valid_specs() if s["sid"] != "uv_n00000003"] + [
            {"sid": "only_n3", "split": "validation", "wnid": "n00000003", "src_sha": sha_drop_all},
            {"sid": "conflict_n1", "split": "validation", "wnid": "n00000001", "src_sha": sha_drop_all},
        ]
        with TemporaryDirectory() as tmp:
            b, f, s = _write_fixture(Path(tmp), specs=specs)
            with self.assertRaisesRegex(ValueError, "lacks class coverage"):
                cohort_mod.build_matched_cohort(bbox_root=b, foreground_root=f, class_split_path=s)

    def test_paired_samples_digest_leakage_guard_preserved(self):
        sha_leak = _sha_bytes("bypass_leak")
        specs = _base_valid_specs() + [
            {"sid": "lk_a", "split": "validation", "wnid": "n00000001", "src_sha": sha_leak},
            {"sid": "lk_b", "split": "validation", "wnid": "n00000005", "src_sha": sha_leak},
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            b, f, s = _write_fixture(root, specs=specs)
            cohort_csv = root / "bypass.csv"
            with cohort_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["instance_id", "partition"])
                w.writerow(["lk_a__box_00", "known_validation"])
                w.writerow(["lk_b__box_00", "unknown_test"])
            with self.assertRaisesRegex(ValueError, "identical source digest crosses downstream partitions"):
                paired_samples(f / "annotations/metadata.csv", cohort_csv, ClassSplit.from_json(s), b, f)

    def test_existing_revision_readiness_cohort_test_passes_with_patch(self):
        test_path = REPO / "tests/test_revision_readiness.py"
        spec = importlib.util.spec_from_file_location("test_revision_readiness_bug024", test_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(mod.RevisionReadinessTests)
        result = unittest.TestResult()
        suite.run(result)
        self.assertTrue(result.wasSuccessful(), f"Failures={result.failures}, Errors={result.errors}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
