"""Focused invariants of the versioned ResNet-50 data path."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.io import savemat
import torch
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.atlas import Atlas, atlas_generator, build_atlases, centered_crop
from experiments.conditions import normalize_uint8_to_chw_float32
from experiments.dynamic import Augmentation, augmentation, render
from experiments.resampling import recover_tight_rectangle, resample_foreground
from experiments.sampler import BucketBatchSampler
from resnet50.buckets import WEIGHTING, fit_candidates, load_bank, select_candidate, update_groups
from resnet50.config import DEFAULT, load_config
from resnet50.data import DynamicDataset, fit_rows, read_geometry
from resnet50.trainer import fit, tail_batchnorm
from standard_vit.repro import digest, json_digest
from storage import pack_mask


KNOWN = ("n00000001", "n00000002")
CLASSES = (*KNOWN, "n00000003")
SHAPES = {"buckets": [[128, 384], [384, 128]]}


class DynamicPreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        h, w = 13, 29
        self.rgb = np.random.default_rng(42).integers(0, 256, (h, w, 3), dtype=np.uint8)
        self.mask = np.zeros((h, w), dtype=bool)
        self.mask[3:9, 4:17] = True
        self.mask[0, 0] = self.mask[-1, -1] = True
        self.rgb[5, 10] = 0
        self.foreground = np.where(self.mask[..., None], self.rgb, 0)
        self.record = dict(orig_height=h, orig_width=w, crop_x0=0, crop_y0=0, crop_h=h, crop_w=w)
        self.noise = atlas_generator(CLASSES, (384, 384), KNOWN, expected_count=3)

    def test_matched_foreground_and_centered_noise(self):
        draw = Augmentation(True, (("hue", .04), ("contrast", 1.15), ("brightness", .85),
                                   ("saturation", .84)), True)
        kwargs = dict(source=self.rgb, foreground=self.foreground, mask=self.mask, record=self.record,
                      draw=draw, noise=self.noise, known_training_wnid=KNOWN[0])
        views = [render(cond, (32, 64), **kwargs) for cond in ("E3", "E4", "E5")]
        e3, e4, e5 = views
        for view in views:
            self.assertEqual(view.geometry, e4.geometry)
            self.assertTrue(np.array_equal(view.mask, e4.mask))
            self.assertFalse(view.mask[~view.valid_content_mask].any())
            self.assertTrue(np.array_equal(view.rgb_uint8[e4.mask], e4.rgb_uint8[e4.mask]))
            actual, expected = (normalize_uint8_to_chw_float32(x.rgb_uint8)[:, e4.mask] for x in (view, e4))
            self.assertTrue(np.array_equal(actual, expected))
        self.assertTrue(e3.rgb_uint8[e3.valid_content_mask & ~e3.mask].any())
        self.assertFalse(e4.rgb_uint8[~e4.mask].any())
        self.assertTrue(np.array_equal(e5.rgb_uint8[~e5.mask],
                                       self.noise.sample(KNOWN[0], 32, 64)[~e5.mask]))
        self.assertEqual((e4.geometry.new_h, e4.geometry.new_w), (29, 64))
        no_jitter = render("E4", self.mask.shape, foreground=self.foreground,
                           mask=self.mask, record=self.record)
        self.assertTrue(no_jitter.mask[5, 10])
        self.assertFalse(no_jitter.rgb_uint8[5, 10].any())
        with self.assertRaisesRegex(ValueError, "known training"):
            render("E5", (32, 64), foreground=self.foreground, mask=self.mask, record=self.record)

    def test_seed_and_legacy_roundtrip_and_extreme_shrink(self):
        draws = [augmentation("source", "instance", "repeat", e) for e in range(15)]
        self.assertEqual(draws, [augmentation("source", "instance", "repeat", e) for e in range(15)])
        self.assertGreater(len(set(draws)), 2)
        h, w = self.mask.shape
        top = (w - h) // 2
        canvas = np.zeros((w, w, 3), dtype=np.uint8)
        legacy_mask = np.zeros((w, w), dtype=bool)
        canvas[top:top + h] = self.foreground
        legacy_mask[top:top + h] = self.mask
        legacy = {**self.record, "canvas_size": w, "pad_top": top, "pad_bottom": w-h-top,
                  "pad_left": 0, "pad_right": 0}
        recovered = recover_tight_rectangle(canvas, legacy_mask, legacy, require_black_outside=True)
        self.assertTrue(np.array_equal(recovered[0], self.foreground))
        self.assertTrue(np.array_equal(recovered[1], self.mask))
        mask = np.zeros((256, 256), dtype=bool)
        mask[12, 13] = True
        rgb = np.full((256, 256, 3), (15, 44, 89), dtype=np.uint8)
        self.assertEqual(resample_foreground(rgb, mask, (1, 1)).rgb[0, 0].tolist(), [15, 44, 89])

    def test_on_disk_atlas_and_odd_center_offsets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bank = {**SHAPES, "governance": {"frozen": True}}
            path = root / "bank.json"
            path.write_text(json.dumps(bank))
            manifest = build_atlases(root / "v2", path, bank, CLASSES, KNOWN, expected_count=3)
            atlas = Atlas(manifest, path, bank, KNOWN, CLASSES, expected_count=3)
            for h, w in ((33, 64), (128, 95), (384, 383)):
                np.testing.assert_array_equal(atlas.sample(KNOWN[0], h, w), self.noise.sample(KNOWN[0], h, w))
            np.testing.assert_array_equal(centered_crop(atlas.sample(KNOWN[0], 35, 67), 32, 61),
                                          atlas.sample(KNOWN[0], 32, 61))
            with self.assertRaisesRegex(ValueError, "approved known"):
                atlas.sample(CLASSES[-1], 224, 224, require_active=True)
            manifest.with_name(f"{KNOWN[0]}.png").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                Atlas(manifest, path, bank, KNOWN, CLASSES, expected_count=3).verify_all()

    def test_native_parquet_training_views_and_label_independent_evaluation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, foreground, manifest = (root / n for n in ("source.png", "foreground.png", "metadata.parquet"))
            Image.fromarray(self.rgb).save(original)
            Image.fromarray(self.foreground).save(foreground)
            iid = "instance"
            mask = pack_mask(self.mask)
            pq.write_table(pa.Table.from_pylist([dict(self.record, instance_id=iid, **mask)]), manifest)
            row = SimpleNamespace(instance_id=iid, source_id="source", source_split="train", box_idx=0,
                                  wnid=KNOWN[0], label=0, original=original, foreground=foreground,
                                  partition="known_train", difficulty="")
            geometry = read_geometry(manifest, [row])
            datasets = [DynamicDataset([row], {"known_train"}, f"E{n}", manifest, geometry, SHAPES,
                                       training=True, seed_run="paired", atlas=self.noise, known=KNOWN)
                        for n in range(1, 6)]
            exposures = [d[0] for d in datasets]
            self.assertTrue(all(e["instance_id"] == iid for e in exposures))
            self.assertEqual(exposures[0]["image"].shape, (3, 224, 224))
            self.assertEqual(datasets[2].shapes, datasets[3].shapes)
            self.assertEqual(datasets[2].shapes, datasets[4].shapes)
            for d in datasets:
                if d.masks:
                    d.masks.close()
            row.partition = "known_test"
            evaluation = DynamicDataset([row], {"known_test"}, "foreground", manifest, geometry, SHAPES)
            left = evaluation[0]["image"]
            row.label, row.wnid = -1, CLASSES[-1]
            evaluation.epoch = 10
            self.assertTrue(torch.equal(left, evaluation[0]["image"]))
            self.assertFalse(evaluation.diagnostic(0, "EVAL_BACKGROUND_ONLY").metadata["primary_metric_allowed"])
            evaluation.masks.close()

            from models import build_resnet50
            from resnet50.cli import main

            row.partition = "unknown_test"
            data = {"selection_condition": "foreground", "fixture": 1}
            classes = SimpleNamespace(classes=dict(zip(KNOWN, (0, 1))), partitions={"unknown_test": {row.wnid}})
            bank = {**SHAPES, "method": "method_c_direct_opt", "assignment_rule": "min_padding", "tie_order": "hw",
                    "weighting": WEIGHTING, "governance": {"dataset_sha256": json_digest(data), "frozen": True,
                                                           "exploratory_only": False, "partition_approved": True,
                                                           "fit_split": "train"}}
            bank_path, recipe, output = (root / name for name in ("bank.json", "recipe.json", "features.parquet"))
            bank_path.write_text(json.dumps(bank))
            config = load_config(DEFAULT)
            config["dynamic"] = {"version": 2, "bucket_bank_sha256": digest(bank_path), "noise_atlas_sha256": "0" * 64}
            recipe.write_text(json.dumps(config))
            with (patch("resnet50.cli.read_study", return_value=([row], classes, manifest, data,
                                                               {"multi_label_selected_sources": 0})),
                  patch("resnet50.cli.load_best", return_value=(
                      build_resnet50(2).eval(), {"sha256": "a" * 64, "epoch": 1, "provenance": {}})),
                  patch("resnet50.cli.report")):
                main(["features", "--profile", "RESNET-E5", "--partition", "unknown_test", "--config", str(recipe),
                      "--bucket-bank", str(bank_path), "--data", str(root / "fixture"), "--run-dir", str(root / "runs"),
                      "--device", "cpu", "--output", str(output)])
            table = pq.read_table(output)
            self.assertEqual(table["condition"].to_pylist(), ["foreground"])
            contract = json.loads(table.schema.metadata[b"osr"])["feature_contract"]
            self.assertEqual((contract["training_condition"], contract["reference_condition"]),
                             ("RESNET-E5", "foreground"))
            self.assertEqual(table.schema.field("features").type.list_size, 2048)

    def test_batch_plan_and_singleton_batchnorm(self):
        shapes = [(64, 96)] * 3 + [(96, 64)] * 5 + [(224, 224)]
        sampler = BucketBatchSampler(shapes, 2, run_id="repeat")
        plan = list(update_groups(sampler, 4))
        self.assertEqual([sum(map(len, group)) for group in plan], [4, 4, 1])
        self.assertEqual(sorted(i for group in plan for batch in group for i in batch), list(range(9)))
        self.assertTrue(all(len({shapes[i] for i in batch}) == 1 for group in plan for batch in group))
        self.assertEqual(plan, list(update_groups(BucketBatchSampler(shapes, 2, run_id="repeat"), 4)))
        layer = torch.nn.BatchNorm2d(2)
        batch = {"image": torch.ones((1, 2, 1, 1))}
        with tail_batchnorm(layer, batch):
            self.assertFalse(layer.training)
            self.assertTrue(layer(batch["image"]).isfinite().all())
        self.assertTrue(layer.training)
        self.assertEqual(int(layer.num_batches_tracked), 0)

    def test_frozen_fit_requires_exact_known_training_cohort(self):
        samples = [SimpleNamespace(instance_id=f"box{i}", source_id=f"source{i}", source_split="train",
                                   wnid=KNOWN[i % 2], partition="known_train") for i in range(6)]
        geo = {s.instance_id: dict(orig_height=400, orig_width=i * 10 + 100, crop_h=32,
                                   crop_w=10 + i * 39, foreground_pixel_count=90) for i, s in enumerate(samples)}
        classes = SimpleNamespace(classes={w: i for i, w in enumerate(KNOWN)},
                                  partitions={"unknown_validation": set(), "unknown_test": {CLASSES[-1]}})
        cohort = SimpleNamespace(samples=samples, classes=classes, identity={"fixture": 1})
        sources, objects = fit_rows(samples, geo)
        with self.assertRaisesRegex(ValueError, "partition_approved"):
            fit_candidates(sources, objects, batch_size=2, cohort=cohort)
        with self.assertRaisesRegex(ValueError, "exactly"):
            fit_candidates(sources, objects[:-1], batch_size=2, cohort=cohort, partition_approved=True)
        result = fit_candidates(sources, objects, batch_size=2, cohort=cohort, partition_approved=True)
        bank = select_candidate(result, min_utilization=0, minimum_gain=.0025)["bank"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.json"
            path.write_text(json.dumps(bank))
            self.assertEqual(load_bank(path, digest(path), cohort.identity)["buckets"], bank["buckets"])
            with self.assertRaisesRegex(ValueError, "frozen"):
                load_bank(path, digest(path), {"fixture": 2})

    def test_checkpoint_replays_versioned_tail_plan(self):
        class Inputs:
            seed_run = "resnet50-dynamic-v2:fixture"
            epoch = 0

            def __init__(self, partition, shapes):
                self.rows = [SimpleNamespace(partition=partition, label=i % 2) for i in range(len(shapes))]
                self.shapes = shapes
                self.partition = partition

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, index):
                row = self.rows[index]
                return {"image": torch.ones((2, *self.shapes[index])) * (index + 1), "label": row.label,
                        "partition": row.partition}

            def batch_sampler(self, size):
                return BucketBatchSampler(self.shapes, size, epoch=self.epoch, run_id=self.seed_run,
                                          training=self.partition == "known_train")

        def initialize(*_):
            torch.manual_seed(42)
            return torch.nn.Sequential(torch.nn.BatchNorm2d(2), torch.nn.AdaptiveAvgPool2d(1),
                                       torch.nn.Flatten(), torch.nn.Linear(2, 2)), "fixture"

        def interrupt(log):
            if log.get("epoch") == 1:
                raise InterruptedError("fixture restart")

        config = load_config(DEFAULT)
        config["dynamic"] = {"version": 2}
        config["runtime"].update(micro_batch_size=2, accumulation=2, precision="fp32")
        config["training"].update(epochs=2, warmup_epochs=0, reference_batch_size=4)
        config["batch_schedule"] = {
            **config["batch_schedule"],
            "reference_batch_size": 4,
            "max_effective_batch_size": 4,
            "phases": [{
                "start_epoch": 1, "end_epoch": 2,
                "physical_batch_size": 2, "accumulation": 2, "effective_batch_size": 4,
            }],
        }
        base = {"recipe": config, "seed_run": Inputs.seed_run, "class_to_index": dict(zip(KNOWN, (0, 1)))}
        device = torch.device("cpu")
        train = Inputs("known_train", [(1, 1)] * 3 + [(2, 2)] * 4)
        validation = Inputs("known_validation", [(2, 2)] * 2)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with TemporaryDirectory() as temp, patch("resnet50.trainer.initialize_model", side_effect=initialize):
                resumed, control = (Path(temp) / name / "run" for name in ("resumed", "control"))
                with self.assertRaises(InterruptedError):
                    fit(train, validation, resumed, base, device, report=interrupt)
                fit(train, validation, resumed, base, device, resume=True, report=lambda _: None)
                fit(train, validation, control, base, device, report=lambda _: None)

                def state(root):
                    pointer = json.loads((root / "latest.json").read_text())
                    return torch.load(root / f"state-{pointer['slot']}.pt", weights_only=True)

                left, right = state(resumed), state(control)
                self.assertEqual(left["budget"]["planned_sample_exposures"], 14)
                self.assertEqual(left["metrics"]["sample_exposures"], 14)
                self.assertEqual(left["metrics"]["singleton_running_statistics_batches"], 1)
                self.assertEqual(left["scheduler"], right["scheduler"])
                self.assertTrue(all(torch.equal(value, right["model"][name])
                                    for name, value in left["model"].items()))
        finally:
            torch.set_num_threads(previous_threads)

    def test_schema_v13_tight_rect_and_v12_backward_compat(self):
        h, w = self.mask.shape
        # 1) Explicit schema 1.3.0 metadata.parquet (stored_height == crop_h, stored_width == crop_w, null square fields)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, foreground, manifest = (root / n for n in ("source.png", "foreground.png", "metadata.parquet"))
            Image.fromarray(self.rgb).save(original)
            Image.fromarray(self.foreground).save(foreground)
            iid = "v13__box_00"
            packed = pack_mask(self.mask)
            v13_row = {
                **self.record, **packed, "instance_id": iid,
                "schema_version": "1.3.0",
                "preprocessing_version": "1.3",
                "component_filtering_strategy": "C0",
                "boundary_expansion_strategy": "D_adapt",
                "feature_extractor_architecture": "none",
                "feature_extractor_checkpoint": "none",
                "storage_layout": "native_tight_rect_v1",
                "stored_height": h, "stored_width": w,
                "canvas_size": None, "pad_top": None, "pad_bottom": None,
                "pad_left": None, "pad_right": None, "dx": None, "dy": None,
            }
            schema = pa.schema([
                pa.field("orig_height", pa.int32()),
                pa.field("orig_width", pa.int32()),
                pa.field("crop_x0", pa.int32()),
                pa.field("crop_y0", pa.int32()),
                pa.field("crop_h", pa.int32()),
                pa.field("crop_w", pa.int32()),
                pa.field("stored_height", pa.int32()),
                pa.field("stored_width", pa.int32()),
                pa.field("storage_layout", pa.string()),
                pa.field("schema_version", pa.string()),
                pa.field("preprocessing_version", pa.string()),
                pa.field("component_filtering_strategy", pa.string()),
                pa.field("boundary_expansion_strategy", pa.string()),
                pa.field("feature_extractor_architecture", pa.string()),
                pa.field("feature_extractor_checkpoint", pa.string()),
                pa.field("canvas_size", pa.int32()),
                pa.field("pad_top", pa.int32()),
                pa.field("pad_bottom", pa.int32()),
                pa.field("pad_left", pa.int32()),
                pa.field("pad_right", pa.int32()),
                pa.field("dx", pa.int32()),
                pa.field("dy", pa.int32()),
                pa.field("instance_id", pa.string()),
                pa.field("mask_packed", pa.binary()),
                pa.field("mask_height", pa.int32()),
                pa.field("mask_width", pa.int32()),
                pa.field("mask_encoding_version", pa.string()),
                pa.field("mask_bit_order", pa.string()),
                pa.field("mask_packed_sha256", pa.string()),
                pa.field("foreground_pixel_count", pa.int64()),
            ])
            pq.write_table(pa.Table.from_pylist([v13_row], schema=schema), manifest)
            row = SimpleNamespace(instance_id=iid, source_id="source", source_split="train", box_idx=0,
                                  wnid=KNOWN[0], label=0, original=original, foreground=foreground,
                                  partition="known_train", difficulty="")
            geometry = read_geometry(manifest, [row])
            self.assertEqual(geometry[iid]["storage_layout"], "native_tight_rect_v1")
            self.assertEqual((geometry[iid]["stored_height"], geometry[iid]["stored_width"]), (h, w))
            self.assertNotIn("canvas_size", geometry[iid])
            self.assertIsNone(pq.read_table(manifest).to_pylist()[0]["canvas_size"])
            datasets = [DynamicDataset([row], {"known_train"}, cond, manifest, geometry, SHAPES,
                                       training=True, seed_run="v13", atlas=self.noise, known=KNOWN)
                        for cond in ("E1", "E2", "E3", "E4", "E5")]
            try:
                r3, r4, r5 = (datasets[2].render(0), datasets[3].render(0), datasets[4].render(0))
                self.assertTrue(np.array_equal(r3.mask, r4.mask))
                self.assertTrue(np.array_equal(r4.mask, r5.mask))
                self.assertTrue(np.array_equal(r3.rgb_uint8[r4.mask], r4.rgb_uint8[r4.mask]))
                self.assertTrue(np.array_equal(r4.rgb_uint8[r4.mask], r5.rgb_uint8[r4.mask]))
                i3, i4, i5 = (datasets[2][0]["image"], datasets[3][0]["image"], datasets[4][0]["image"])
                self.assertTrue(torch.equal(i3[:, r4.mask], i4[:, r4.mask]))
                self.assertTrue(torch.equal(i4[:, r4.mask], i5[:, r4.mask]))
            finally:
                for d in datasets:
                    if d.masks:
                        d.masks.close()

            # Reject fake non-null square padding under native_tight_rect_v1
            with self.assertRaises(ValueError):
                recover_tight_rectangle(self.foreground, self.mask,
                                        {**self.record, "storage_layout": "native_tight_rect_v1", "canvas_size": w})

        # 2) Legacy schema 1.2.0 centered square metadata.parquet still works seamlessly
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            s = max(h, w)
            top = (s - h) // 2
            canvas = np.zeros((s, s, 3), dtype=np.uint8)
            sq_mask = np.zeros((s, s), dtype=bool)
            canvas[top:top + h] = self.foreground
            sq_mask[top:top + h] = self.mask
            original, foreground, manifest = (root / n for n in ("source.png", "foreground.png", "metadata.parquet"))
            Image.fromarray(self.rgb).save(original)
            Image.fromarray(canvas).save(foreground)
            iid = "v12__box_00"
            v12_row = {
                **self.record, **pack_mask(sq_mask), "instance_id": iid,
                "schema_version": "1.2.0",
                "preprocessing_version": "1.2",
                "component_filtering_strategy": "C2",
                "boundary_expansion_strategy": "D_adapt",
                "canvas_size": s, "pad_top": top, "pad_bottom": s - h - top, "pad_left": 0, "pad_right": 0,
            }
            pq.write_table(pa.Table.from_pylist([v12_row]), manifest)
            row = SimpleNamespace(instance_id=iid, source_id="source", source_split="train", box_idx=0,
                                  wnid=KNOWN[0], label=0, original=original, foreground=foreground,
                                  partition="known_train", difficulty="")
            geometry = read_geometry(manifest, [row])
            ds = DynamicDataset([row], {"known_train"}, "E4", manifest, geometry, SHAPES,
                                training=True, seed_run="v12", atlas=self.noise, known=KNOWN)
            try:
                rendered = ds.render(0)
                self.assertEqual(rendered.mask.dtype, bool)
                self.assertGreater(int(rendered.mask.sum()), 0)
                self.assertEqual(ds[0]["image"].ndim, 3)
            finally:
                if ds.masks:
                    ds.masks.close()

    def test_verify_resnet50_smoke_v13_method_aware_c0_vs_legacy_c2(self):
        repo_root = Path(__file__).resolve().parents[1]
        mod_path = repo_root / "scripts" / "verify_resnet50_smoke_v13.py"
        spec = importlib.util.spec_from_file_location("_verify_resnet50_smoke_v13", mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            devkit = tmp / "devkit"
            devkit.mkdir()
            dtype = np.dtype([("ILSVRC2012_ID", "O"), ("WNID", "O"), ("num_children", "O")])
            synsets = np.array([(i, f"n{i:08d}", 0) for i in range(1, 1001)], dtype=dtype)
            savemat(devkit / "meta.mat", {"synsets": synsets})

            c0_root = tmp / "smoke-v1.3-c0"
            v12_root = tmp / "smoke-v1.2"
            cfg_path = tmp / "osr_c0_v13.yaml"
            cfg_path.write_text(
                f"destination: {tmp}\nsmoke_dir: smoke-v1.3-c0\nschema_version: '1.3.0'\n"
                f"preprocessing_version: '1.3'\ncomponent_filtering_strategy: C0\ndevkit: {devkit}\n",
                encoding="utf-8",
            )

            c0_rows, v12_rows = [], []
            rng = np.random.default_rng(7)
            for idx in range(7):
                sid = f"ILSVRC2012_val_{idx + 1:08d}"
                iid = f"{sid}__box_00"
                wnid = "n00000001" if idx < 4 else "n00000002"
                rgb = rng.integers(10, 240, size=(20, 24, 3), dtype=np.uint8)
                src_rel = f"images/validation/{wnid}/{sid}.png"
                for base_root in (c0_root, v12_root):
                    p = base_root / "ImageNet-BBox" / src_rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(rgb).save(p, format="PNG")

                raw_mask = np.zeros((20, 24), dtype=bool)
                raw_mask[4:14, 5:17] = True
                if idx in (1, 2):  # 2 instances where C2 rejected a 2nd component and C0 retains all
                    raw_mask[1:3, 1:3] = True
                    c2_mask = np.zeros((20, 24), dtype=bool)
                    c2_mask[4:14, 5:17] = True
                    c2_rej = [f"{iid}__comp_002"]
                else:
                    c2_mask = raw_mask
                    c2_rej = []
                raw_area = int(raw_mask.sum())

                # C0 v1.3.0 tight rect
                ys, xs = np.where(raw_mask)
                y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                ch, cw = y1 - y0, x1 - x0
                c0_crop_mask = raw_mask[y0:y1, x0:x1]
                c0_crop_rgb = np.where(c0_crop_mask[..., None], rgb[y0:y1, x0:x1], np.uint8(0))
                fg_rel = f"images/validation/{wnid}/{iid}.png"
                c0_fg_path = c0_root / "ImageNet-Instance-Foreground" / fg_rel
                c0_fg_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(c0_crop_rgb).save(c0_fg_path, format="PNG")
                c0_rows.append({
                    "instance_id": iid, "source_image_id": sid, "source_split": "validation",
                    "box_idx": 0, "wnid": wnid, "bbox_image_path": src_rel, "final_image_path": fg_rel,
                    "final_image_sha256": digest(c0_fg_path),
                    "schema_version": "1.3.0", "preprocessing_version": "1.3",
                    "component_filtering_strategy": "C0", "boundary_expansion_strategy": "D_adapt",
                    "feature_extractor_architecture": "none", "feature_extractor_checkpoint": "none",
                    "similarity_threshold": None, "rejected_component_ids": [],
                    "storage_layout": "native_tight_rect_v1",
                    "orig_height": 20, "orig_width": 24,
                    "crop_bbox_xyxy": [x0, y0, x1, y1], "crop_x0": x0, "crop_y0": y0, "crop_w": cw, "crop_h": ch,
                    "stored_height": ch, "stored_width": cw,
                    "canvas_size": None, "pad_top": None, "pad_bottom": None, "pad_left": None, "pad_right": None,
                    "dx": None, "dy": None,
                    "raw_mask_area_px": raw_area, "component_filtered_mask_area_px": raw_area,
                    "expanded_mask_area_px": raw_area,
                    **pack_mask(c0_crop_mask),
                })

                # Legacy v1.2.0 centered square C2
                y0_2, y1_2, x0_2, x1_2 = 4, 14, 5, 17
                ch2, cw2 = y1_2 - y0_2, x1_2 - x0_2
                s = max(ch2, cw2)
                pt, pl = (s - ch2) // 2, (s - cw2) // 2
                sq_rgb = np.zeros((s, s, 3), dtype=np.uint8)
                sq_mask = np.zeros((s, s), dtype=bool)
                sq_rgb[pt : pt + ch2, pl : pl + cw2] = np.where(
                    c2_mask[y0_2:y1_2, x0_2:x1_2, None], rgb[y0_2:y1_2, x0_2:x1_2], np.uint8(0)
                )
                sq_mask[pt : pt + ch2, pl : pl + cw2] = c2_mask[y0_2:y1_2, x0_2:x1_2]
                v12_fg_path = v12_root / "ImageNet-Instance-Foreground" / fg_rel
                v12_fg_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(sq_rgb).save(v12_fg_path, format="PNG")
                v12_rows.append({
                    "instance_id": iid, "source_image_id": sid, "source_split": "validation",
                    "box_idx": 0, "wnid": wnid, "bbox_image_path": src_rel, "final_image_path": fg_rel,
                    "final_image_sha256": digest(v12_fg_path),
                    "schema_version": "1.2.0", "preprocessing_version": "1.2",
                    "component_filtering_strategy": "C2", "boundary_expansion_strategy": "D_adapt",
                    "rejected_component_ids": c2_rej,
                    "orig_height": 20, "orig_width": 24,
                    "crop_bbox_xyxy": [x0_2, y0_2, x1_2, y1_2], "crop_x0": x0_2, "crop_y0": y0_2,
                    "crop_w": cw2, "crop_h": ch2,
                    "canvas_size": s, "pad_top": pt, "pad_bottom": s - ch2 - pt,
                    "pad_left": pl, "pad_right": s - cw2 - pl,
                    "dx": pl - x0_2, "dy": pt - y0_2,
                    "raw_mask_area_px": raw_area, "component_filtered_mask_area_px": int(c2_mask.sum()),
                    "expanded_mask_area_px": int(c2_mask.sum()),
                    **pack_mask(sq_mask),
                })

            c0_ann = c0_root / "ImageNet-Instance-Foreground" / "annotations"
            c0_rep = c0_root / "ImageNet-Instance-Foreground" / "reports"
            v12_ann = v12_root / "ImageNet-Instance-Foreground" / "annotations"
            for d in (c0_ann, c0_rep, v12_ann):
                d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(c0_rows), c0_ann / "metadata.parquet")
            pq.write_table(pa.Table.from_pylist(v12_rows), v12_ann / "metadata.parquet")
            (c0_rep / "REPRODUCIBILITY_MANIFEST.json").write_text(
                json.dumps({"component_filtering_strategy": "C0", "preprocessing_version": "1.3"}),
                encoding="utf-8",
            )

            summary = mod.verify_smoke_v13(
                config_path=cfg_path,
                smoke_dir=c0_root,
                legacy_smoke_dir=v12_root,
                devkit_dir=devkit,
                epochs=2,
            )
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["component_filtering_strategy"], "C0")
            self.assertEqual(summary["preprocessing_version"], "1.3")
            self.assertEqual(len(summary["legacy_exact_parity_instances"]), 5)
            self.assertEqual(
                [d["instance_id"] for d in summary["c2_rejected_component_instances"]],
                ["ILSVRC2012_val_00000002__box_00", "ILSVRC2012_val_00000003__box_00"],
            )
