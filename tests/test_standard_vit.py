"""Dataset-independent contract tests for the primary matched ViT workflow."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import numpy as np
from PIL import Image
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from standard_vit.config import profiles, require_training_authorization
from standard_vit.data import (COLUMNS, ClassSplit, PairedDataset, active_membership, annotation_audit,
                               exposure_summary, paired_samples, verify_paired_images)
from standard_vit.engine import fit, optimizer_and_scheduler, train_epoch
from standard_vit.metrics import calibration_threshold, knownness, unknown_detection
from standard_vit.repro import digest, exclusive_writer, initialize_rng
from standard_vit.cli import dispatch, parse_args
from standard_vit.study import Cohort


def recipe():
    return {"epochs": 2, "lr": 0.01, "min_lr": 0.001, "betas": [0.9, 0.999],
            "weight_decay": 0.01, "warmup_updates": 1, "micro_batch_size": 2, "accumulation": 2,
            "precision": "fp32", "pin_memory": False, "workers": 0, "label_smoothing": 0.0,
            "gradient_clip": None, "resampling": "bilinear", "mean": [0.5] * 3, "std": [0.5] * 3,
            "flip_probability": 0.5, "gradient_checkpointing": False, "drop_path_rate": 0.0,
            "known_acceptance": 0.95, "energy_temperature": 1.0, "selection_condition": "original"}


class SmallModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.head = nn.Linear(3, num_classes)
        self.embed_dim = 3

    def forward_features(self, image):
        return image.mean((2, 3))

    def forward_head(self, features, pre_logits=False):
        return features if pre_logits else self.head(features)

    def forward(self, image):
        return self.forward_head(self.forward_features(image))


class EngineTests(unittest.TestCase):
    def test_update_weighted_by_examples_and_final_partial(self):
        torch.manual_seed(17)
        linear = nn.Linear(3, 2)
        reference = deepcopy(linear)
        data = torch.randn(7, 3)
        labels = torch.arange(7) % 2
        cfg = recipe()
        a, ls = optimizer_and_scheduler(linear, cfg, 2)
        b, rs = optimizer_and_scheduler(reference, cfg, 2)
        small = [{"image": data[i:j], "label": labels[i:j]} for i, j in ((0, 3), (3, 5), (5, 7))]
        large = [{"image": data[:5], "label": labels[:5]}, small[-1]]
        report = train_epoch(linear, small, a, ls, cfg, torch.device("cpu"), None, None)
        train_epoch(reference, large, b, rs, {**cfg, "accumulation": 1}, torch.device("cpu"), None, None)
        self.assertEqual((report["samples"], report["updates"]), (7, 2))
        self.assertEqual(ls.state_dict(), rs.state_dict())
        for x, y in zip(linear.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-7)

    def test_schedule_progresses_once_per_update(self):
        cfg = {**recipe(), "warmup_updates": 2}
        optimizer, scheduler = optimizer_and_scheduler(nn.Linear(2, 2), cfg, 6)
        used = []
        for _ in range(6):
            used.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        expect = [0.005, 0.01, 0.01, 0.00775, 0.00325, 0.001]
        for actual, wanted in zip(used, expect, strict=True):
            self.assertAlmostEqual(actual, wanted)

    def test_uninterrupted_and_epoch_resume_match(self):
        device = torch.device("cpu")
        cfg = recipe()
        data = [{"image": torch.arange(3).float() * (i + 1), "label": i % 2, "partition": "known_validation"}
                for i in range(5)]

        class Rows(torch.utils.data.Dataset):
            def __len__(self):
                return len(data)

            def __getitem__(self, index):
                return data[index]

        run = {"paired_run": "scratch:trial-0"}
        initialize_rng(run["paired_run"], device)
        model = nn.Sequential(nn.Linear(3, 4), nn.Dropout(0.2), nn.Linear(4, 2))
        full, interrupted, recovered = deepcopy(model), deepcopy(model), deepcopy(model)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for target, location in ((full, root / "full"), (interrupted, root / "interrupted")):
                initialize_rng(run["paired_run"], device)
                if target is full:
                    expected = fit(target, Rows(), Rows(), cfg, device, run, location)
                else:
                    guard = unittest.mock.Mock(side_effect=[None, InterruptedError("fixture stop")])
                    with self.assertRaises(InterruptedError):
                        fit(target, Rows(), Rows(), cfg, device, run, location, check_resources=guard)
            location = root / "interrupted"
            actual = fit(recovered, Rows(), Rows(), cfg, device, run, location, resume=True)
            self.assertEqual([row["loss"] for row in actual], [row["loss"] for row in expected])
            self.assertEqual(actual[-1]["global_step"], 4)
            for x, y in zip(full.parameters(), recovered.parameters(), strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            progress = json.loads((location / "progress.json").read_text())
            latest = location / f"epoch-{progress['epoch']:06}.pt"
            with latest.open("ab") as stream:
                stream.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fit(recovered, Rows(), Rows(), cfg, device, run, location, resume=True)

    def test_lock_and_unknown_training_exclusion(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "writer.lock"
            with exclusive_writer(path), self.assertRaises(PermissionError), exclusive_writer(path):
                self.fail("Second writer was admitted")
        model, cfg = nn.Linear(2, 2), recipe()
        optimizer, scheduler = optimizer_and_scheduler(model, cfg, 2)
        with self.assertRaisesRegex(ValueError, "known classes"):
            train_epoch(model, [{"image": torch.ones(2, 2), "label": torch.tensor([0, -1])}],
                        optimizer, scheduler, cfg, torch.device("cpu"), None, None)


class PairedDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bbox, self.foreground = self.root / "bbox", self.root / "foreground"
        self.bbox.mkdir()
        self.foreground.mkdir()
        self.known = ["n00000001", "n00000002"]
        self.unknown = "n00000003"
        self.spec = {key: self.known for key in ("known_train", "known_validation", "known_test")}
        self.spec.update(unknown_test=[self.unknown], unknown_difficulty={self.unknown: "adjacent"})
        self.classes_path = self.root / "classes.json"
        self.classes_path.write_text(json.dumps(self.spec), encoding="utf-8")
        self.classes = ClassSplit.from_json(self.classes_path)
        self.rows = []
        self.assignments = []
        for part in ("known_train", "known_validation", "known_test", "unknown_test"):
            for label in self.spec[part]:
                self.add_sample(part, label)
        self.add_sample("known_train", self.known[0], shared=self.rows[0])

    def add_sample(self, part, label, shared=None):
        index = len(self.rows)
        sid = shared["source_image_id"] if shared else f"source-{index}"
        split = "train" if part == "known_train" else "validation"
        original, xml, fg = f"{sid}.JPEG", f"{sid}.xml", f"instance-{index}.png"
        if not shared:
            Image.new("RGB", (24, 12), (20 + 25 * index, 75, 80)).save(self.bbox / original)
            (self.bbox / xml).write_text(f"<annotation><object><name>{label}</name></object></annotation>")
        Image.new("RGB", (16, 16), (60 + index, 5, 1)).save(self.foreground / fg)
        iid = fg.removesuffix(".png")
        self.rows.append({"instance_id": iid, "source_image_id": sid, "source_split": split,
                          "box_idx": int(shared is not None), "wnid": label, "disposition": "PASS",
                          "active_membership": True, "bbox_image_path": original,
                          "bbox_annotation_path": xml, "final_image_path": fg,
                          "source_image_sha256": digest(self.bbox / original),
                          "source_xml_sha256": digest(self.bbox / xml),
                          "final_image_sha256": digest(self.foreground / fg)})
        self.assignments.append((iid, part))

    def read_cohort(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        manifest = self.foreground / "metadata.parquet"
        self.assertEqual(set(self.rows[0]), set(COLUMNS))
        pq.write_table(pa.Table.from_pylist(self.rows), manifest)
        cohort = self.root / "cohort.csv"
        with cohort.open("w", newline="") as stream:
            csv.writer(stream).writerows([("instance_id", "partition"), *self.assignments])
        archive = self.foreground / "splits"
        archive.mkdir(exist_ok=True)
        for split in ("train", "validation"):
            with (archive / f"{split}.csv").open("w", newline="") as stream:
                csv.writer(stream).writerows([
                    ("instance_id", "wnid", "image"),
                    *((r["instance_id"], r["wnid"], r["final_image_path"]) for r in self.rows
                      if r["source_split"] == split),
                ])
        return paired_samples(manifest, cohort, self.classes, self.bbox, self.foreground,
                              active=active_membership(self.foreground))

    def test_pairing_dimensions_validation_and_repeated_exposure(self):
        samples = self.read_cohort()
        self.assertEqual(verify_paired_images(samples), 15)
        self.assertEqual(exposure_summary(samples)["repeated_original_exposures"], 1)
        self.assertEqual(annotation_audit(samples, self.classes)["annotated_unknown_training_exposure"], {})
        original = PairedDataset(samples, {"known_train"}, "original", recipe(), training=True)
        foreground = PairedDataset(samples, {"known_train"}, "foreground", recipe(), training=True)
        for a, b in zip(original, foreground, strict=True):
            self.assertEqual(a["instance_id"], b["instance_id"])
            self.assertEqual(a["label"], b["label"])
            self.assertEqual(a["image"].shape, (3, 224, 224))
            self.assertEqual(b["image"].shape, (3, 224, 224))
        original = PairedDataset(samples, {"unknown_test"}, "original", recipe())
        self.assertEqual(original[0]["label"], -1)
        self.assertEqual(original[0]["difficulty"], "adjacent")

    def test_group_leakage_and_missing_image(self):
        saved = self.assignments[-1]
        self.assignments[-1] = (saved[0], "known_validation")
        with self.assertRaisesRegex(ValueError, "crosses partitions"):
            self.read_cohort()
        self.assignments[-1] = saved
        (self.foreground / self.rows[0]["final_image_path"]).unlink()
        with self.assertRaises(FileNotFoundError):
            self.read_cohort()

    def test_xml_unknown_exposure_and_conflicting_source_label(self):
        row = self.rows[0]
        annotation = self.bbox / row["bbox_annotation_path"]
        annotation.write_text("<annotation>" + "".join(
            f"<object><name>{label}</name></object>" for label in (*self.known, self.unknown)) + "</annotation>")
        for record in self.rows:
            if record["source_image_id"] == row["source_image_id"]:
                record["source_xml_sha256"] = digest(annotation)
        self.rows[-1]["wnid"] = self.known[1]
        audit = annotation_audit(self.read_cohort(), self.classes)
        self.assertEqual(audit["annotated_unknown_training_exposure"], {row["source_image_id"]: [self.unknown]})
        self.assertEqual(audit["conflicting_cohort_labels"], {row["source_image_id"]: self.known})
        from standard_vit.config import read_json
        from standard_vit.repro import write_json
        from standard_vit.study import check_receipt, validate_dataset

        cohort = Cohort(self.classes, self.read_cohort(), {}, self.foreground / "metadata.parquet", self.foreground)
        receipt = self.root / "receipt.json"
        with self.assertRaisesRegex(ValueError, "annotated unknown exposure"):
            validate_dataset(cohort, receipt)
        write_json(receipt, {**read_json(receipt), "verified": True})
        with self.assertRaisesRegex(ValueError, "annotation checks"):
            check_receipt(cohort, receipt)

    def test_overlapping_unknown_classes_are_rejected(self):
        self.spec["unknown_validation"] = [self.unknown]
        self.classes_path.write_text(json.dumps(self.spec), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disjoint"):
            ClassSplit.from_json(self.classes_path)

    def production_fixture(
        self,
        *,
        schema_version="1.3.0",
        preprocessing_version=None,
        component_filtering_strategy=None,
    ):
        import hashlib
        import pyarrow as pa
        import pyarrow.parquet as pq
        from storage import DEFAULT_SCHEMA_PATH, load_schema, pack_mask
        from standard_vit.repro import write_json
        from standard_vit.study import SCHEMA_1_2_SHA256, SCHEMA_1_3_C2_SHA256

        pv = ("1.3" if schema_version == "1.3.0" else "1.2") if preprocessing_version is None else str(preprocessing_version)
        strat = (
            ("C0" if pv == "1.3" else "C2")
            if component_filtering_strategy is None
            else str(component_filtering_strategy)
        )
        schemas, _ = load_schema(schema_version=schema_version)

        def write_table(path, rows, schema):
            values = {
                "string": "", "int32": 0, "int64": 0, "float": 0.0, "bool": False, "binary": b"",
                "list<item: int32>": [], "list<item: string>": [],
                "map<string, float>": [], "map<string, string>": [],
            }
            defaults = {field.name: values[str(field.type)] for field in schema if not field.nullable}
            data = [{**defaults, **row} for row in rows]
            pq.write_table(pa.Table.from_pylist(data, schema=schema), path)
        self.read_cohort()
        destination = self.root / "dataset"
        destination.mkdir()
        bbox, fg = destination / "ImageNet-BBox", destination / "ImageNet-Instance-Foreground"
        self.bbox.rename(bbox)
        self.foreground.rename(fg)
        for path in (bbox / "metadata", fg / "annotations", fg / "reports"):
            path.mkdir()
        manifest = fg / "annotations/metadata.parquet"
        full_mask = pack_mask(np.ones((16, 16), dtype=bool))
        manifest_rows = []
        for row in self.rows:
            if schema_version == "1.3.0":
                manifest_rows.append({
                    **row,
                    **full_mask,
                    "schema_version": "1.3.0",
                    "preprocessing_version": pv,
                    "component_filtering_strategy": strat,
                    "boundary_expansion_strategy": "D_adapt",
                    "storage_layout": "native_tight_rect_v1",
                    "orig_width": 24, "orig_height": 16,
                    "crop_bbox_xyxy": [0, 0, 16, 16],
                    "crop_x0": 0, "crop_y0": 0, "crop_w": 16, "crop_h": 16,
                    "stored_height": 16, "stored_width": 16,
                    "canvas_size": None, "pad_top": None, "pad_bottom": None,
                    "pad_left": None, "pad_right": None, "dx": None, "dy": None,
                    "background_pixel_count": 0,
                })
            else:
                manifest_rows.append({
                    **row,
                    **full_mask,
                    "schema_version": "1.2.0",
                    "preprocessing_version": pv,
                    "component_filtering_strategy": strat,
                    "boundary_expansion_strategy": "D_adapt",
                    "orig_width": 24, "orig_height": 16,
                    "crop_bbox_xyxy": [0, 0, 16, 16],
                    "crop_x0": 0, "crop_y0": 0, "crop_w": 16, "crop_h": 16,
                    "canvas_size": 16, "pad_top": 0, "pad_bottom": 0,
                    "pad_left": 0, "pad_right": 0, "dx": 0, "dy": 0,
                    "background_pixel_count": 0,
                })
        write_table(manifest, manifest_rows, schemas["metadata"])
        canonical = {label: label for label in (*self.known, self.unknown)}
        write_json(bbox / "metadata/class_mapping.json", canonical)
        write_json(fg / "annotations/class_mapping.json", canonical)
        count = len(self.rows)
        sources = count - 1
        for name, table, rows in (("source_manifest", "bbox_source_manifest", sources),
                                  ("bounding_box_manifest", "bbox_bounding_box_manifest", count)):
            write_table(bbox / "metadata" / f"{name}.parquet", [{}] * rows, schemas[table])
        inventory = self.root / "inventory.json"
        inputs = self.root / "archives"
        inputs.mkdir()
        fields = ("train_archive", "validation_archive", "train_xml", "validation_xml", "devkit_archive")
        identities, entries, references, archives = {}, {}, {}, {}
        for field in fields:
            path = inputs / field
            payload = field.encode()
            path.write_bytes(payload)
            md5 = hashlib.md5(payload).hexdigest()
            size = len(payload)
            references[field] = (field, size, md5)
            entries[field] = {"status": "complete", "current_bytes": size, "expected_bytes": size,
                              "md5": md5, "final_path": str(path)}
            archives[field] = str(path)
            identities[field] = digest(path)
        write_json(inputs / "download_manifest.json", entries)
        verified = {"sha256": identities}
        write_json(inventory, verified)
        config = self.root / "production.yaml"
        write_json(config, {"destination": str(destination), "download_root": str(inputs),
                            "verified_inventory": str(inventory), **archives})
        report = fg / "reports"
        (report / "DATASET_INTEGRITY_REPORT.md").write_text("# Production — checks passed\n", encoding="utf-8")
        if schema_version == "1.2.0":
            expected_schema_sha = SCHEMA_1_2_SHA256
        elif pv == "1.2":
            expected_schema_sha = SCHEMA_1_3_C2_SHA256
        else:
            expected_schema_sha = digest(DEFAULT_SCHEMA_PATH)
        write_json(report / "REPRODUCIBILITY_MANIFEST.json",
                   {"smoke": False, "inventory_sha256": digest(inventory), "schema_version": schema_version,
                    "preprocessing_version": pv, "component_filtering_strategy": strat,
                    "boundary_expansion_strategy": "D_adapt",
                    "config_sha256": digest(config), "run_id": "run_prod_fixture",
                    "schema_sha256": expected_schema_sha, "root": str(destination),
                    "counts": {"inventoried": sources, "eligible": sources, "valid_boxes": count, "extracted": count,
                               "active_train": sum(row["source_split"] == "train" for row in self.rows),
                               "active_validation": sum(row["source_split"] == "validation" for row in self.rows)}})
        spec = self.root / "data.json"
        write_json(spec, {"bbox_root": str(bbox), "foreground_root": str(fg),
                          "class_split": str(self.classes_path), "cohort": "cohort.csv", "production_config": str(config)})
        return spec, verified, references, archives

    def test_load_cohort_v12_compat_and_v13_tamper_rejection(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from standard_vit.study import SCHEMA_1_3_C2_SHA256, load_cohort

        # 1) Legacy schema 1.2.0 cohort passes load_cohort()
        spec12, inv12, acq12, _ = self.production_fixture(schema_version="1.2.0")
        with (patch("standard_vit.study.preflight", return_value=inv12),
              patch("standard_vit.evidence.ACQUISITION", acq12)):
            cohort12 = load_cohort(spec12)
            self.assertEqual(len(cohort12.samples), len(self.rows))

        # 2) Historical (schema_version="1.3.0", preprocessing_version="1.2", C2) passes with SCHEMA_1_3_C2_SHA256
        self.setUp()
        spec13_c2, inv13_c2, acq13_c2, _ = self.production_fixture(
            schema_version="1.3.0", preprocessing_version="1.2", component_filtering_strategy="C2"
        )
        with (patch("standard_vit.study.preflight", return_value=inv13_c2),
              patch("standard_vit.evidence.ACQUISITION", acq13_c2)):
            cohort13_c2 = load_cohort(spec13_c2)
            self.assertEqual(len(cohort13_c2.samples), len(self.rows))

        # 3) Current C0 (schema_version="1.3.0", preprocessing_version="1.3", C0) passes,
        #    and tampered schema_sha256 or non-null canvas_size is rejected fail-closed by load_cohort()
        self.setUp()
        spec13, inv13, acq13, _ = self.production_fixture(schema_version="1.3.0")
        fg_dir = Path(json.loads(spec13.read_text())["foreground_root"])
        repro_path = fg_dir / "reports/REPRODUCIBILITY_MANIFEST.json"
        orig_repro = repro_path.read_text(encoding="utf-8")
        repro_data = json.loads(orig_repro)
        with (patch("standard_vit.study.preflight", return_value=inv13),
              patch("standard_vit.evidence.ACQUISITION", acq13)):
            cohort13 = load_cohort(spec13)
            self.assertEqual(len(cohort13.samples), len(self.rows))

            # Tampered schema_sha256 (using historical C2 hash for a C0 pv="1.3" manifest) must fail closed
            repro_path.write_text(json.dumps({**repro_data, "schema_sha256": SCHEMA_1_3_C2_SHA256}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance"):
                load_cohort(spec13)
            repro_path.write_text(orig_repro, encoding="utf-8")

        manifest13 = fg_dir / "annotations/metadata.parquet"
        tbl = pq.read_table(manifest13)
        rows = tbl.to_pylist()
        rows[0]["canvas_size"] = 16
        pq.write_table(pa.Table.from_pylist(rows, schema=tbl.schema), manifest13)
        with (patch("standard_vit.study.preflight", return_value=inv13),
              patch("standard_vit.evidence.ACQUISITION", acq13)):
            with self.assertRaisesRegex(ValueError, "square padding"):
                load_cohort(spec13)

    def test_guarded_paired_cli_and_four_evaluation_cells_with_synthetic_inputs(self):
        self.check_guarded_paired_study("vit_base_patch16_224", "VIT-E01", "VIT-E02")

    def test_guarded_hiera_cli_resume_features_and_cross_evaluation(self):
        self.check_guarded_paired_study("hiera_base_224", "HIERA-ORIGINAL", "HIERA-FOREGROUND")

    def check_guarded_paired_study(self, model_id, original, foreground):
        from standard_vit.metrics import calibration_threshold
        from standard_vit.config import VIT_MODEL, read_json
        from standard_vit.repro import json_digest, write_json
        from standard_vit.resources import measurement_kind, runtime
        from standard_vit.study import load_cohort, pair_directory

        is_vit = model_id == VIT_MODEL
        data_path, inventory, acquisition, archives = self.production_fixture()
        receipt = self.root / "receipt.json"
        settings = recipe()
        config = self.root / "recipe.json"
        approval = self.root / "approval.json"
        policy = self.root / "annotations.md"
        policy.write_text("Synthetic cohort with zero unresolved annotation issues.", encoding="utf-8")
        write_json(config, settings)
        resources = self.root / "resources.json"
        write_json(resources, {"schema": 1, "measurement": measurement_kind(model_id), "model": model_id, "known_classes": 2,
                               "runtime": runtime(torch.device("cpu")), "recipe_sha256": json_digest(settings),
                               "warmup_updates": 1, "timed_updates": 2,
                               "measurements": [
                                   {"micro_batch_size": 2, "effective_batch_size": 4, "precision": "fp32",
                                    "forward_seconds": 1, "backward_seconds": 1, "update_seconds": 1,
                                    "images_per_second": 1, "peak_reserved_bytes": None}]})
        run_root, evaluations = self.root / "runs", self.root / "evaluations"
        data = ["--data", str(data_path), "--receipt", str(receipt)]
        run = [*data, "--trial", "0", "--run-root", str(run_root)]
        evidence = ["--device", "cpu", "--recipe", str(config), "--resources", str(resources),
                    "--approval", str(approval), "--annotation-policy", str(policy)]
        commit = "1" * 40

        def invoke(*args):
            return dispatch(parse_args(args, model_id=model_id)[1])

        def make(n, **_options):
            return SmallModel(n)

        with patch("standard_vit.study.preflight", return_value=inventory), patch(
                "standard_vit.evidence.ACQUISITION", acquisition), patch(
                "standard_vit.study.git_commit", return_value=commit), patch(
                "standard_vit.model.build_model", side_effect=make), patch("standard_vit.study.build_model", side_effect=make):
            cohort = load_cohort(data_path)
            self.assertTrue(invoke("validate-data", *data)["verified"])
            initial = invoke("initialize", *run, "--profile", original)
            common = [*run, *evidence, "--initial-sha256", initial["sha256"]]
            approval_data = {
                "schema": 1, "dataset": cohort.identity, "dataset_receipt_sha256": digest(receipt),
                "recipe_sha256": json_digest(settings), "repository_commit": commit, "initialization": "scratch",
                "annotation_policy_sha256": digest(policy), "resource_evidence_sha256": digest(resources),
                "sampling": "matched_instance_exposures",
                "input_policy": {"layout": "letterbox", "size": 224, "resampling": settings["resampling"],
                                 "mean": settings["mean"], "std": settings["std"]},
                "calibration_policy": {"cohort": "known_validation", "transfer": "training_matched",
                                       "known_acceptance": settings["known_acceptance"]},
            }
            if not is_vit:
                write_json(approval, approval_data)
                with self.assertRaisesRegex(ValueError, "model"):
                    invoke("check-readiness", *common, "--profile", original, "--approval-sha256", digest(approval))
            approval_data["model"] = model_id
            write_json(approval, approval_data)
            first = [*common, "--profile", original]
            with self.assertRaisesRegex(ValueError, "missing"):
                invoke("train", *first, "--authorize-training")
            with self.assertRaisesRegex(ValueError, "approval SHA-256"):
                invoke("check-readiness", *first, "--approval-sha256", "0" * 64)
            write_json(approval, ["not", "approval"])
            with self.assertRaisesRegex(ValueError, "JSON object"):
                invoke("check-readiness", *first, "--approval-sha256", digest(approval))
            for field in ("recipe_sha256", "dataset", "repository_commit", "initialization"):
                bad = dict(approval_data)
                bad[field] = None
                write_json(approval, bad)
                with self.assertRaisesRegex(ValueError, field):
                    invoke("check-readiness", *first, "--approval-sha256", digest(approval))
            for field in ("cohort", "class_split", "manifest"):
                bad = {**approval_data, "dataset": {**cohort.identity, field: "f" * 64}}
                write_json(approval, bad)
                with self.assertRaisesRegex(ValueError, "dataset"):
                    invoke("check-readiness", *first, "--approval-sha256", digest(approval))
            write_json(approval, approval_data)
            shared = [*common, "--approval-sha256", digest(approval)]
            first = [*shared, "--profile", original]
            edited = Path(archives["train_archive"])
            snapshot = edited.read_bytes()
            edited.write_bytes(b"!" * len(snapshot))
            with self.assertRaisesRegex(ValueError, "digest mismatch for train_archive"):
                invoke("check-readiness", *first)
            edited.write_bytes(snapshot)
            image = cohort.samples[0].foreground
            snapshot = image.read_bytes()
            image.write_bytes(snapshot + b"modified")
            with self.assertRaisesRegex(ValueError, "Image SHA-256 mismatch"):
                invoke("check-readiness", *first)
            image.write_bytes(snapshot)
            self.assertEqual(invoke("check-readiness", *first)["status"], "ready_for_authorized_training")

            initial_path = Path(initial["initial"])
            saved = initial_path.read_bytes()
            modified = torch.load(initial_path, weights_only=True)
            modified["model"]["head.weight"][0, 0] += 1
            torch.save(modified, initial_path)
            changed = first.copy()
            changed[changed.index("--initial-sha256") + 1] = digest(initial_path)
            with self.assertRaisesRegex(ValueError, "tensor SHA-256"):
                invoke("check-readiness", *changed)
            initial_path.write_bytes(saved)

            with patch("standard_vit.study.check_capacity", side_effect=[None, InterruptedError("fixture pause")]):
                with self.assertRaisesRegex(InterruptedError, "fixture pause"):
                    invoke("train", *first, "--authorize-training")
            pair = pair_directory(run_root, "scratch", 0, model_id=model_id)
            interrupted = read_json(pair / original / "registry.json")
            self.assertEqual(interrupted["status"], "interrupted")
            self.assertEqual(interrupted["checkpoints"]["latest"]["epoch"], 1)
            self.assertEqual(invoke("resume", *first, "--authorize-training")["completed_epochs"], 2)
            self.assertEqual(invoke("train", *shared, "--profile", foreground, "--authorize-training")[
                "completed_epochs"], 2)
            self.assertEqual(len(invoke("cross-evaluate", *run, "--device", "cpu", "--output",
                                        str(evaluations), "--semantic", "--projection", "pca")["evaluations"]), 4)

            if is_vit:
                measured = invoke("summarize", "--evaluations", str(evaluations), "--run-root", str(run_root),
                                  "--trials", "0", "1", "2", "--output", str(self.root / "summary.json"))
                for result in measured["test_conditions"].values():
                    self.assertEqual(result["paired"]["auroc"]["count"], 1)
                    self.assertEqual(result["trials"][1]["results"][original]["status"], "pending")
                self.assertTrue((self.root / "summary.md").is_file())
            for profile, condition in ((original, "original"), (foreground, "foreground")):
                matched, crossed = [read_json(evaluations / profile / "trial-000" / name / "evaluation.json")
                                    for name in ("original", "foreground")]
                self.assertEqual(matched["training_condition"], condition)
                self.assertEqual(crossed["training_condition"], condition)
                self.assertEqual(matched["test_condition"], "original")
                self.assertEqual(crossed["test_condition"], "foreground")
                self.assertEqual(matched["test_identity_sha256"], crossed["test_identity_sha256"])
                self.assertEqual(matched["checkpoint_sha256"], crossed["checkpoint_sha256"])
                self.assertEqual(matched["run"]["initialization"]["tensor_sha256"], initial["provenance"]["tensor_sha256"])
                for key in ("mls", "msp", "energy"):
                    actual = matched["measured"][key]["calibration"]
                    self.assertEqual(actual["source_condition"], condition)
                    self.assertEqual(actual["threshold"], crossed["measured"][key]["calibration"]["threshold"])
                self.assertEqual(matched["measured"]["mls"]["calibration"]["threshold"],
                                 calibration_threshold(matched["calibration"], target=settings["known_acceptance"]))
                self.assertIn("adjacent", matched["measured"]["mls"]["by_unknown_difficulty"])
                self.assertEqual(matched["measured"]["semantic"]["feature_dimension"], 3)
                record = read_json(pair / profile / "registry.json")
                self.assertEqual(record["status"], "experimentally_verified")
                self.assertEqual(set(record["evaluations"]), {"original", "foreground"})
                from scripts.semantic_analysis import analyze

                filename = "cls.pt" if is_vit else "pooled.pt"
                paths = {name: evaluations / profile / "trial-000" / name / filename
                         for name in ("original", "foreground")}
                analysis = analyze(paths[condition], paths, projection="pca")
                self.assertEqual(analysis["feature_contract"]["model_id"], model_id)
                self.assertEqual(analysis["representation_stability"]["count"], 3)
                if not is_vit:
                    artifact = torch.load(evaluations / profile / "trial-000" / "original" / "pooled.pt",
                                          weights_only=True)
                    self.assertEqual(artifact["run"]["initialization"]["model"], model_id)
                    self.assertEqual(artifact["reference"]["features"].shape[1], 3)
                    self.assertTrue(all(row["partition"] == "known_train" for row in artifact["reference"]["rows"]))
            path = pair / original / "progress.json"
            progress = read_json(path)
            progress["best_sha256"] = "0" * 64
            write_json(path, progress)
            with self.assertRaisesRegex(ValueError, "provenance"):
                invoke("evaluate", *run, "--profile", original, "--output", str(evaluations))

    def test_background_diagnostics_reconstruct_native_masks(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from storage import decode, pack_mask
        from standard_vit.semantic import diagnostic_report

        samples = self.read_cohort()
        selected = [sample for sample in samples if sample.partition == "known_test"]
        geometry = {"canvas_size": 8, "orig_height": 12, "orig_width": 24,
                    "crop_x0": 5, "crop_y0": 4, "crop_w": 8, "crop_h": 8, "pad_top": 0, "pad_left": 0}
        mask = np.zeros((8, 8), dtype=bool)
        mask[2:6, 2:6] = True
        rows = []
        for sample in selected:
            rgb, _, _, _ = decode(sample.original.read_bytes())
            native_crop = rgb[4:12, 5:13]
            Image.fromarray(np.where(mask[..., None], native_crop, np.uint8(0))).save(sample.foreground)
            rows.append({"instance_id": sample.instance_id, "final_image_path": sample.foreground.name,
                         "final_image_sha256": digest(sample.foreground), **geometry, **pack_mask(mask)})
        manifest = self.foreground / "diagnostics.parquet"
        pq.write_table(pa.Table.from_pylist(rows), manifest)
        cohort = Cohort(self.classes, samples, {}, manifest, self.foreground)
        a, b = [sample.instance_id for sample in selected]
        result = diagnostic_report(SmallModel(2), cohort, recipe(), torch.device("cpu"),
                                   {"instance_ids": [a], "swap_donors": {a: b}}, attribution=True)
        self.assertEqual(result["rows"][0]["donor"], b)
        self.assertGreater(result["rows"][0]["foreground_gradient_mass"], 0)
        self.assertEqual(set(result["rows"][0]["views"]), {"background", "foreground", "natural_crop", "swapped"})
        self.assertEqual(result["summary"]["swapped"]["count"], 1)
        from standard_vit.semantic import background_probe, select_donors

        rgb = torch.tensor([[[[0, 5]], [[0, 6]], [[0, 7]]]], dtype=torch.uint8)
        mask = torch.tensor([[[True, False]]])
        replaced = background_probe(rgb, mask, torch.full_like(rgb, 250))
        self.assertEqual(replaced[0, :, 0, 0].tolist(), [0, 0, 0])
        self.assertEqual(replaced[0, :, 0, 1].tolist(), [250, 250, 250])
        spec = {"instance_ids": [a], "swap_seed": 42}
        self.assertEqual(select_donors(samples, spec), {a: b})
        self.assertEqual(select_donors(list(reversed(samples)), spec), {a: b})
        with self.assertRaisesRegex(ValueError, "distinct source"):
            select_donors(samples, {"instance_ids": [a], "swap_donors": {a: a}})
        training = next(sample.instance_id for sample in samples if sample.partition == "known_train")
        with self.assertRaisesRegex(ValueError, "known test"):
            select_donors(samples, {"instance_ids": [a], "swap_donors": {a: training}})

        # Verify v1.3.0 native tight rectangular diagnostic probe reconstruction (pad_top=None, pad_left=None)
        rect_mask = np.zeros((6, 10), dtype=bool)
        rect_mask[0, 2] = rect_mask[-1, 7] = rect_mask[2, 0] = rect_mask[3, -1] = True
        rect_mask[1:5, 2:8] = True
        rect_geom = {"storage_layout": "native_tight_rect_v1", "canvas_size": None,
                     "orig_height": 12, "orig_width": 24,
                     "crop_x0": 4, "crop_y0": 3, "crop_w": 10, "crop_h": 6,
                     "pad_top": None, "pad_left": None}
        rect_rows = []
        for sample in selected:
            rgb, _, _, _ = decode(sample.original.read_bytes())
            native_crop = rgb[3:9, 4:14]
            Image.fromarray(np.where(rect_mask[..., None], native_crop, np.uint8(0))).save(sample.foreground)
            rect_rows.append({"instance_id": sample.instance_id, "final_image_path": sample.foreground.name,
                              "final_image_sha256": digest(sample.foreground), **rect_geom, **pack_mask(rect_mask)})
        rect_manifest = self.foreground / "diagnostics_v13.parquet"
        pq.write_table(pa.Table.from_pylist(rect_rows), rect_manifest)
        rect_cohort = Cohort(self.classes, samples, {}, rect_manifest, self.foreground)
        rect_result = diagnostic_report(SmallModel(2), rect_cohort, recipe(), torch.device("cpu"),
                                          {"instance_ids": [a], "swap_donors": {a: b}}, attribution=True)
        self.assertEqual(set(rect_result["rows"][0]["views"]), {"background", "foreground", "natural_crop", "swapped"})


class SemanticAndCliTests(unittest.TestCase):
    def test_data_free_cli_and_import(self):
        import subprocess

        root = Path(__file__).resolve().parents[1]
        script = ["scripts/standard_vit.py"]
        run = ["--data", "missing.json", "--receipt", "missing-receipt.json", "--profile", "VIT-E01",
               "--trial", "0", "--run-root", "missing-runs"]
        train = ["train", *run, "--initial-sha256", "a" * 64, "--recipe", "missing-recipe.json"]
        checks = [
            (["-c", "import sys; sys.path.insert(0, 'src'); import standard_vit.cli; "
                    "assert 'torch' not in sys.modules"], 0, ""),
            ([*script, "--help"], 0, "check-readiness"),
            ([*script, "validate-config"], 0, "VIT-E02"),
            ([*script, *train], 2, "authorize-training"),
            ([*script, *train, "--authorize-training"], 2, "Production prerequisites missing"),
            ([*script, "initialize", *run, "--profile", "VIT-F01"], 2, "authorize-fallback"),
            ([*script, "evaluate", *run, "--output", "out", "--test-condition", "foreground", "--probes", "probe.json"],
             2, "require original"),
        ]
        for args, status, phrase in checks:
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, "-B", "-S", *args], cwd=root, text=True,
                                        capture_output=True, check=False)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertIn(phrase, result.stdout + result.stderr)

    def test_shared_augmentation_and_sampler_streams(self):
        from dataclasses import replace
        from standard_vit.data import InputTransform, Sample, patch_grid
        from standard_vit.repro import seed

        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder) / "rgb.png"
            Image.new("RGB", (8, 12)).save(photo)
            first = Sample("a", "source", "train", 0, "n00000001", 0, "known_train",
                           photo, photo, photo, "", "x", "x", "x")
            samples = [replace(first, instance_id=str(i)) for i in range(12)]
            run = "scratch:trial-2"
            original = PairedDataset(samples, {"known_train"}, "original", recipe(), run=run, training=True)
            foreground = PairedDataset(samples, {"known_train"}, "foreground", recipe(), run=run, training=True)
            original.epoch = foreground.epoch = 3
            with patch.object(InputTransform, "__call__", return_value=torch.zeros(1)) as transform:
                batches = []
                for dataset in (original, foreground):
                    generator = torch.Generator().manual_seed(seed("sampler", run=dataset.run, stream="train"))
                    loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True, generator=generator)
                    batches.append([identity for batch in loader for identity in batch["instance_id"]])
                self.assertEqual(batches[0], batches[1])
                flips = [call.args[1] for call in transform.call_args_list]
                self.assertEqual(flips[:len(samples)], flips[len(samples):])
                self.assertEqual(set(flips), {True, False})
        self.assertEqual(patch_grid(224, 320), (14, 20))
        with self.assertRaisesRegex(ValueError, "multiples"):
            patch_grid(224, 319)

    def test_hand_calculated_geometry_retrieval_and_stability(self):
        from standard_vit.semantic import class_geometry, feature_report, representation_stability, retrieval_accuracy

        features = torch.tensor([[1., 0.], [0., 1.], [0., -1.]])
        labels = torch.tensor([0, 0, 1])
        result = class_geometry(features, labels)
        self.assertAlmostEqual(result["within_mean_sq_distance"]["0"], 0.5)
        self.assertAlmostEqual(result["between_mean_distance"], 2.5**.5)
        hit = retrieval_accuracy(features[:1], features, labels[:1], labels, ["a"], ["a", "b", "c"])
        self.assertEqual(hit, 1)
        miss = retrieval_accuracy(features[:1], features, labels[:1], labels, ["a"], ["a", "a", "c"])
        self.assertEqual(miss, 0)

        def row(identity, label, partition, condition="original", difficulty=""):
            return {"instance_id": identity, "source_image_id": identity, "source_split": "train",
                    "wnid": str(label), "label": label, "known": label >= 0, "partition": partition,
                    "condition": condition, "difficulty": difficulty}

        base = {"checkpoint_sha256": "x", "feature_dimension": 2}
        training = {**base, "cls": torch.eye(2),
                    "rows": [row("a", 0, "known_train"), row("b", 1, "known_train")]}
        original = {**base, "cls": torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]),
                    "rows": [row("c", 0, "known_test"), row("d", -1, "unknown_test", difficulty="hard"),
                             row("e", -1, "unknown_test")]}
        report = feature_report(training, original, projection="pca")
        proximity = report["unknown_nearest_centroid_cosine"]
        self.assertEqual(proximity["by_difficulty"]["hard"]["mean_cosine"], 1)
        self.assertEqual(proximity["by_difficulty"]["unlabeled"]["mean_cosine"], 0)
        self.assertEqual(report["class_identity_retrieval"]["hit_at_1"], 1)
        self.assertEqual(report["projection"]["fit_partition"], "known_train")
        with self.assertRaisesRegex(ValueError, "known training"):
            feature_report(original, original)
        foreground = {**base, "cls": torch.eye(2)[[1, 0, 1]],
                      "rows": [{**item, "condition": "foreground"} for item in original["rows"]]}
        stability = representation_stability(original, foreground)
        self.assertAlmostEqual(stability["rows"][0]["cosine"], 0)
        self.assertAlmostEqual(stability["rows"][0]["l2"], 2**.5)
        with self.assertRaisesRegex(ValueError, "same checkpoint"):
            representation_stability(original, {**foreground, "checkpoint_sha256": "y"})


class MetricAndConfigurationTests(unittest.TestCase):
    def test_calibrated_operating_point_and_unavailable_metrics(self):
        from standard_vit.metrics import evaluate_test_rows

        measured = unknown_detection([0.9, 0.4, 0.5], [0, 1, -1], [0, 0, 0], 2, threshold=0.8)
        self.assertAlmostEqual(measured["auroc"], 0.5)
        self.assertAlmostEqual(measured["oscr"], 0.5)
        self.assertEqual(measured["tnr_at_95_tpr"], 0)
        self.assertEqual(measured["calibrated_unknown_tnr"], 1)
        self.assertEqual(measured["calibrated_known_tpr"], 0.5)
        self.assertEqual(measured["open_confusion_matrix"], [[1, 0, 0], [0, 0, 1], [0, 0, 1]])
        self.assertLess(unknown_detection([0.9, 0.4, 0.5], [0, 1, -1], [1, 0, 0], 2,
                                          threshold=0.8)["oscr"], measured["oscr"])
        empty = evaluate_test_rows([], 2, 0.8)
        self.assertIn("unavailable", empty["known_classification"])
        self.assertIn("unavailable", empty["unknown_detection"])
        known = [{"partition": "known_test", "label": 0, "score": 0.9, "prediction": 0, "top_classes": [0, 1]}]
        self.assertIn("unavailable", evaluate_test_rows(known, 2, 0.8)["unknown_detection"])
        for invalid_score in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaisesRegex(ValueError, "finite"):
                knownness(torch.tensor([[1., invalid_score]]), "msp")
            with self.assertRaisesRegex(ValueError, "finite"):
                evaluate_test_rows([{**known[0], "score": invalid_score}], 2, .8)
        with self.assertRaisesRegex(ValueError, "valid known labels"):
            evaluate_test_rows([{"partition": "unknown_test", "label": -2, "score": 0.5}], 2, .8)
        tiny_temperature = knownness(torch.tensor([[1., 1.]]), "energy", temperature=1e-250)
        self.assertEqual(tiny_temperature.item(), 1.0)
        with self.assertRaisesRegex(ValueError, "known validation"):
            calibration_threshold(known)

    def test_fallback_strictly_loads_backbone_and_retains_head(self):
        from safetensors.torch import save_file
        from standard_vit.model import load_pretrained_backbone

        class WithBody(nn.Module):
            def __init__(self, k):
                super().__init__()
                self.body, self.head = nn.Linear(3, 4), nn.Linear(4, k)

        source, target = WithBody(1000), WithBody(2)
        head = target.head.weight.clone()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.safetensors"
            save_file(source.state_dict(), path)
            load_pretrained_backbone(target, path, digest(path))
            torch.testing.assert_close(source.body.weight, target.body.weight)
            torch.testing.assert_close(head, target.head.weight)
            self.assertTrue(all(p.requires_grad for p in target.parameters()))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_pretrained_backbone(target, path, "0" * 64)

    def test_ties_and_orientation(self):
        scores, labels = [1., 2., 2., 0.], [0, 1, -1, -1]
        actual = unknown_detection(scores, labels, [0, 1, 0, 0], 2, threshold=1.)
        ranks = rankdata(scores)
        self.assertEqual(actual["auroc"], (sum(ranks[:2]) - 3) / 4)
        self.assertAlmostEqual(actual["oscr"], actual["auroc"])
        self.assertEqual(actual["fpr_at_95_tpr"] + actual["tnr_at_95_tpr"], 1)
        logits = torch.tensor([[5., 0.], [1., 0.]])
        for score in ("mls", "msp", "energy"):
            value = knownness(logits, score)
            self.assertGreater(value[0], value[1])
        with self.assertRaises(ValueError):
            calibration_threshold([{"score": 1., "partition": "unknown_test", "label": -1}])

    def test_exactly_two_primary_profiles_and_guards(self):
        spec = profiles()
        self.assertEqual({name for name, profile in spec.items() if profile["group"] == "primary"},
                         {"VIT-E01", "VIT-E02"})
        with self.assertRaisesRegex(PermissionError, "authorize-training"):
            require_training_authorization(spec["VIT-E01"], False, False)
        with self.assertRaisesRegex(PermissionError, "authorize-fallback"):
            require_training_authorization(spec["VIT-F01"], True, False)
        with self.assertRaisesRegex(PermissionError, "benchmark"):
            require_training_authorization(spec["VIT-BENCHMARK"], True, True)
