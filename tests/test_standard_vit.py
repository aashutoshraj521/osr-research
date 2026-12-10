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
from PIL import Image
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from standard_vit.config import profiles, require_training_authorization
from standard_vit.data import (COLUMNS, ClassSplit, PairedDataset, active_membership, annotation_audit,
                               exposure_summary, paired_samples, verify_paired_images)
from standard_vit.engine import fit, optimizer_and_scheduler, train_epoch
from standard_vit.metrics import calibration_threshold, knownness, unknown_detection
from standard_vit.repro import digest, exclusive_writer, initialize_rng


def recipe():
    return {"epochs": 2, "lr": 0.01, "min_lr": 0.001, "betas": [0.9, 0.999],
            "weight_decay": 0.01, "warmup_updates": 1, "micro_batch_size": 2, "accumulation": 2,
            "precision": "fp32", "pin_memory": False, "workers": 0, "label_smoothing": 0.0,
            "gradient_clip": None, "resampling": "bilinear", "mean": [0.5] * 3, "std": [0.5] * 3,
            "flip_probability": 0.5}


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

    def test_overlapping_unknown_classes_are_rejected(self):
        self.spec["unknown_validation"] = [self.unknown]
        self.classes_path.write_text(json.dumps(self.spec), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disjoint"):
            ClassSplit.from_json(self.classes_path)


class MetricAndConfigurationTests(unittest.TestCase):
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
