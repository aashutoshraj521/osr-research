"""Small synthetic acceptance checks for the DINOv3 implementation."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from torch.nn import functional as F

from dinov3.config import DEFAULT, load_config
from dinov3.data import MultiCrop, SSLDataset, diagnostic_masks, loader, make_masks, read_study
from dinov3.linear import evaluate, fit_linear
from dinov3.ssl import DinoSSL, dino_loss, gram_loss, ibot_loss, sinkhorn
from dinov3.trainer import base_identity, completed_ssl, fit_ssl, optimizer_step, read_checkpoint, schedules
from models import DinoLinearClassifier, build_dinov3
from models.dinov3 import AxialRotary, DinoVisionTransformer, rotate_patches
from standard_vit.metrics import knownness
from storage import pack_mask


def small_backbone(**options):
    return DinoVisionTransformer(64, 2, 1, activation_checkpointing=True)


FIXTURE_EVIDENCE = ["--receipt", "fixture-receipt.json", "--approval", "fixture-approval.json",
                    "--approval-sha256", "0" * 64]


def fixture_authorization(args, recipe, model, stage, initialization):
    """Isolate the external approval boundary for the small model lifecycle tests."""
    from standard_vit.study import Cohort, dataset_report

    samples, classes, manifest, identity, _ = read_study(args.data, include_training_geometry=False)
    cohort = Cohort(classes, samples, identity, manifest, manifest.parent.parent)
    return cohort, dataset_report(cohort), {"fixture": True, "model": model, "stage": stage}


def small_ssl(config, *, gram=False):
    return DinoSSL(small_backbone(), config["dino_head"], config["ibot_head"], config["loss"],
                   config["gram"] if gram else None)


def small_config():
    cfg = load_config(DEFAULT)
    for name in ("dino_head", "ibot_head"):
        cfg[name].update(hidden=32, bottleneck=8, prototypes=13)
    cfg["crops"].update(global_size=32, local_size=16, local_count=1)
    cfg["optimizer"].update(steps=2, warmup_steps=0, temperature_warmup_steps=0, freeze_last_steps=0)
    cfg["runtime"].update(micro_batch_size=2, accumulation=2, checkpoint_every=1)
    cfg["gram"].update(steps=1, crop_size=48, refresh_from_step=1, refresh_every=1)
    cfg["validation"].update(knn_k=2, reference_per_class=2, interval_steps=1, batch_size=2)
    cfg["linear"].update(epochs=1, batch_size=2)
    return cfg


def fixture(root, *, leak=False):
    """Write a synthetic canonical cohort with an optional co-annotated unknown."""
    root.joinpath("annotations").mkdir()
    root.joinpath("splits").mkdir()
    labels = [f"n{i:08d}" for i in (1, 2, 3)]
    partitions = {
        "known_train": labels[:2] * 4, "known_validation": labels[:2],
        "known_test": labels[:2], "unknown_test": labels[2:],
    }
    classes = {key: list(dict.fromkeys(value)) for key, value in partitions.items()}
    classes["unknown_difficulty"] = {labels[2]: "hard"}
    root.joinpath("classes.json").write_text(json.dumps(classes))
    rows, assignments, membership = [], [], {"train": [], "validation": []}
    for number, (partition, wnid) in enumerate(
        (partition, wnid) for partition, wnids in partitions.items() for wnid in wnids
    ):
        source = f"source-{number}"
        image = np.random.default_rng(number).integers(0, 256, (36, 36, 3), dtype=np.uint8)
        mask = np.zeros((36, 36), dtype=bool)
        mask[9:27, 9:27] = True
        original, foreground, xml = (root / f"{source}{suffix}" for suffix in (".jpg", ".png", ".xml"))
        Image.fromarray(image).save(original)
        Image.fromarray(np.where(mask[..., None], image, 0)).save(foreground)
        objects = [wnid, labels[2]] if leak and number == 0 else [wnid]
        xml.write_text("<annotation>" + "".join(f"<object><name>{w}</name></object>" for w in objects)
                       + "</annotation>")
        split = "train" if partition == "known_train" else "validation"
        iid = f"{source}-box"
        rows.append({
            **pack_mask(mask), "instance_id": iid, "source_image_id": source, "source_split": split,
            "box_idx": 0, "wnid": wnid, "disposition": "PASS", "active_membership": True,
            "bbox_image_path": original.name, "final_image_path": foreground.name,
            "bbox_annotation_path": xml.name, "canvas_size": 36, "orig_height": 36, "orig_width": 36,
            "source_image_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "final_image_sha256": hashlib.sha256(foreground.read_bytes()).hexdigest(),
            "source_xml_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
        })
        assignments.append((iid, partition))
        membership[split].append((iid, wnid, foreground.name))
    pq.write_table(pa.Table.from_pylist(rows), root / "annotations" / "metadata.parquet")
    with (root / "cohort.csv").open("w", newline="") as stream:
        csv.writer(stream).writerows([("instance_id", "partition"), *assignments])
    for split, rows in membership.items():
        with (root / "splits" / f"{split}.csv").open("w", newline="") as stream:
            csv.writer(stream).writerows([("instance_id", "wnid", "image"), *rows])
    spec = root / "dataset.json"
    spec.write_text(json.dumps({
        "bbox_root": ".", "foreground_root": ".", "class_split": "classes.json", "cohort": "cohort.csv",
        "sampling": "matched_instance_exposures", "selection_condition": "original",
    }))
    return spec


class DinoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_variants_and_rotary_grid(self):
        with self.assertRaisesRegex(ValueError, "Unknown DINOv3 model"):
            build_dinov3("dinov3_vits16")
        for name, dim, heads, count in (("dinov3_vitb16", 768, 12, 85666560),):
            with self.subTest(model=name), torch.no_grad():
                model = build_dinov3(name).eval()
                self.assertEqual(len(model.blocks), 12)
                self.assertEqual(model.blocks[0].attn.heads, heads)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                for height, width in ((224, 224), (96, 96), (48, 64)):
                    result = model.forward_features(torch.randn(1, 3, height, width))
                    self.assertEqual(result.grid, (height // 16, width // 16))
                    self.assertEqual(result.global_embedding.shape, (1, dim))
                    self.assertEqual(result.patch_embeddings.shape, (1, height * width // 256, dim))
                    self.assertEqual(result.storage_tokens.shape, (1, 0, dim))
                del model
        rope = AxialRotary(8)
        sin, cos = rope(2, 3)
        expected = (2 * torch.pi * torch.tensor([-0.5, -2 / 3])[:, None] / torch.tensor([1., 10.]))
        torch.testing.assert_close(sin[0], expected.flatten().repeat(2).sin())
        raw = torch.randn(1, 1, 8, 8)
        rotated = rotate_patches(raw, (sin, cos))
        torch.testing.assert_close(rotated[:, :, :2], raw[:, :, :2])
        torch.testing.assert_close(rotated.norm(dim=-1), raw.norm(dim=-1))
        left = DinoVisionTransformer(64, 1, 1, storage_tokens=2).eval()
        right = DinoVisionTransformer(64, 1, 1, storage_tokens=2, attention="standard").eval()
        right.load_state_dict(left.state_dict())
        images = torch.randn(2, 3, 32, 48)
        torch.testing.assert_close(left(images), right(images))
        self.assertEqual(left.forward_features(images).storage_tokens.shape, (2, 2, 64))

    def test_losses_match_direct_equations(self):
        logits = torch.randn(5, 11)
        temp = 0.7
        weights = (logits / temp).exp()
        for _ in range(3):
            weights = weights / weights.sum(0) / weights.size(1)
            weights = weights / weights.sum(1, keepdim=True) / weights.size(0)
        torch.testing.assert_close(sinkhorn(logits, temp), weights * len(weights))
        extreme = sinkhorn(logits * 1000, 0.04)
        self.assertTrue(extreme.isfinite().all())
        torch.testing.assert_close(extreme.sum(1), torch.ones(5), atol=1e-4, rtol=1e-4)
        students = torch.randn(4, 2, 5)
        teachers = torch.randn(2, 2, 5).softmax(-1)
        ce = -(students.div(temp).log_softmax(-1)[:, None] * teachers).sum(-1).mean(-1)
        expected = ce[torch.tensor([[False, True], [True, False], [True, True], [True, True]])].mean()
        torch.testing.assert_close(dino_loss(students[:2], students[2:], teachers, temp), expected)
        mask = torch.tensor([[True, True, False], [False, True, False], [False, False, False]])
        student = torch.randn(3, 5)
        teacher = torch.randn(3, 5).softmax(-1)
        ce = -(teacher * (student / temp).log_softmax(-1)).sum(-1)
        torch.testing.assert_close(ibot_loss(student, teacher, mask, temp), (ce[:2].mean() + ce[2]) / 3)
        patches = torch.randn(3, 3, 8)
        target = torch.randn(3, 3, 8)
        p, q = F.normalize(patches, dim=-1), F.normalize(target, dim=-1)
        torch.testing.assert_close(gram_loss(patches, target, mask, tokens="all", image_level=True),
                                   (p @ p.mT - q @ q.mT).square().mean())

    def test_teacher_updates_mask_index_and_linear_head(self):
        cfg = small_config()
        model = small_ssl(cfg)
        for student, teacher in zip(model.student.parameters(), model.teacher.parameters(), strict=True):
            torch.testing.assert_close(student, teacher, atol=0, rtol=0)
            self.assertFalse(teacher.requires_grad)
        global_views = torch.randn(2, 2, 3, 32, 32)
        local_views = torch.randn(1, 2, 3, 16, 16)
        masks = make_masks(4, (2, 2), 0.5, (0.1, 0.5), 9)
        self.assertEqual(masks.sum().item(), 3)
        masked = []
        hook = model.teacher["ibot_head"].register_forward_pre_hook(lambda _, args: masked.append(args[0]))
        loss = model(global_views, local_views, masks, 0.07)
        hook.remove()
        with torch.no_grad():
            patches = model.teacher["backbone"].forward_features(global_views.flatten(0, 1)).patch_embeddings
        torch.testing.assert_close(masked[0], patches[masks])
        self.assertTrue(all(value.isfinite() for value in loss.values()))
        model(global_views, local_views, torch.zeros_like(masks), 0.07)["total"].backward()
        self.assertTrue(all(param.grad is None for param in model.teacher.parameters()))
        self.assertEqual(model(global_views, local_views, torch.zeros_like(masks), 0.07)["ibot"].item(), 0)
        before = next(model.teacher.parameters()).clone()
        optimizer = torch.optim.AdamW(model.student.parameters(), lr=0.001)
        optimizer.step()
        after = next(model.student.parameters()).detach()
        model.update_teacher(0.9)
        torch.testing.assert_close(next(model.teacher.parameters()), before.lerp(after, 0.1))
        head = DinoLinearClassifier(model.teacher["backbone"], 3).train()
        logits, features = head.forward_with_features(global_views[0])
        self.assertEqual(logits.shape, (2, 3))
        self.assertEqual(features.shape, (2, 64))
        torch.testing.assert_close(knownness(logits), logits.amax(-1))
        logits.sum().backward()
        self.assertFalse(head.backbone.training)
        self.assertTrue(all(param.grad is None for param in head.backbone.parameters()))
        self.assertIsNotNone(head.head.weight.grad)
        images = global_views[0].detach().requires_grad_()
        attribution, = torch.autograd.grad(head(images)[0, 0], images)
        self.assertTrue(attribution.isfinite().all())
        self.assertGreater(torch.count_nonzero(attribution).item(), 0)
        self.assertTrue(all(param.grad is None for param in head.backbone.parameters()))

    def test_overflow_reports_skipped_optimizer_update(self):
        module = torch.nn.Linear(2, 2)
        opt = torch.optim.AdamW(module.parameters())
        scaler = torch.amp.GradScaler("cpu", init_scale=4)
        prior = module.weight.detach().clone()
        scaler.scale(module(torch.ones(1, 2)).sum() * float("inf")).backward()
        self.assertFalse(optimizer_step([module], opt, scaler, 1))
        self.assertEqual(scaler.get_scale(), 2)
        torch.testing.assert_close(prior, module.weight)
        scaler.scale(module(torch.ones(1, 2)).sum()).backward()
        self.assertTrue(optimizer_step([module], opt, scaler, 1))
        self.assertFalse(torch.equal(prior, module.weight))

    def test_spawning_data_leakage_and_run_recovery(self):
        with (
            TemporaryDirectory() as temp,
            patch("dinov3.trainer.make_model", small_ssl),
            patch("dinov3.linear.build_dinov3", small_backbone),
        ):
            root = Path(temp)
            blocked = root / "blocked"
            blocked.mkdir()
            with self.assertRaisesRegex(ValueError, "non-known"):
                read_study(fixture(blocked, leak=True))
            study = root / "study"
            study.mkdir()
            samples, classes, manifest, identity, _ = read_study(fixture(study))
            cfg = small_config()
            device = torch.device("cpu")
            base = base_identity(cfg, identity, "DINOV3-E1", "original")
            forms = MultiCrop(cfg["crops"])
            train = SSLDataset(samples, "original", forms, run_seed=cfg["seed"])
            masks = diagnostic_masks(manifest, train.rows, 1)
            foreground = SSLDataset(samples, "foreground", forms, run_seed=cfg["seed"], masks=masks)
            self.assertEqual(foreground[0]["foreground_diagnostic"][0].item(), 1)
            workers = {**cfg["runtime"], "workers": 1}
            batches = loader(train, workers, device, batch_size=2)
            example = next(iter(batches))
            torch.testing.assert_close(example["global"][0], train[0]["global"])
            from dinov3.knn import DINOv3KNNEvaluator
            from dinov3.linear import make_dataset as _mk_ds
            knn_ev = DINOv3KNNEvaluator(
                _mk_ds(samples, {"known_train"}, "foreground", base, train=False),
                _mk_ds(samples, {"known_validation"}, "foreground", base, train=False),
                num_classes=len(classes.classes), runtime=cfg["runtime"],
                knn_config=cfg["validation"], selection_condition="foreground",
                device=device, seed_run=str(cfg["seed"]),
            )
            clean, restart = root / "clean", root / "restart"
            fit_ssl(train, clean, base, device, report=lambda _: None, knn_evaluator=knn_ev)

            def interrupt(row):
                if row.get("step") == 2:
                    raise InterruptedError

            with self.assertRaises(InterruptedError):
                fit_ssl(train, restart, base, device, report=interrupt, knn_evaluator=knn_ev)
            fit_ssl(train, restart, base, device, resume=True, report=lambda _: None, knn_evaluator=knn_ev)
            _, expected = completed_ssl(clean, base, "ssl")
            _, resumed = completed_ssl(restart, base, "ssl")
            for role in ("student", "teacher"):
                for key, param in expected[role].items():
                    torch.testing.assert_close(resumed[role][key], param, rtol=0, atol=0)
            with patch("dinov3.trainer.git_commit", return_value="0" * 40):
                with self.assertRaisesRegex(ValueError, "original code revision"):
                    fit_ssl(train, restart, base, device, resume=True, report=lambda _: None, knn_evaluator=knn_ev)
            corrupted = root / "corrupt.pt"
            corrupted.write_bytes(b"corrupt checkpoint")
            with self.assertRaisesRegex(ValueError, "integrity check"):
                read_checkpoint(corrupted, base)
            second = base_identity(cfg, identity, "DINOV3-E4", "foreground")
            with self.assertRaisesRegex(ValueError, "different condition"):
                fit_ssl(foreground, clean, second, device, resume=True, knn_evaluator=knn_ev)
            fit_ssl(foreground, root / "foreground", second, device, report=lambda _: None, knn_evaluator=knn_ev)
            _, paired = completed_ssl(root / "foreground", second, "ssl")
            self.assertEqual(expected["initial_weights_sha256"], paired["initial_weights_sha256"])
            gram_train = SSLDataset(samples, "original", MultiCrop(cfg["crops"], anchor_size=48), run_seed=42)
            fit_ssl(gram_train, clean, base, device, gram=True, report=lambda _: None, knn_evaluator=knn_ev)
            _, gram = completed_ssl(clean, base, "gram")
            self.assertEqual(gram["progress"]["anchor_refreshes"], 1)
            continued = schedules(cfg, 1, 2)
            self.assertGreater(continued["momentum"], cfg["optimizer"]["teacher_momentum"])
            for stage, path, provenance in (("ssl", clean, base), ("gram", clean, base),
                                            ("ssl", root / "foreground", second)):
                fit_linear(samples, len(classes.classes), path, provenance, stage, device, report=lambda _: None)
                for condition in ("original", "foreground"):
                    output = evaluate(samples, len(classes.classes), path, provenance, stage, device,
                                      test_condition=condition)
                    self.assertEqual(output["test_size"], 3)
                    self.assertIn("auroc", output["unknown_detection"])
                    self.assertIn("oscr", output["unknown_detection"])
                    self.assertIn("tnr_at_95_tpr", output["unknown_detection"])
                    self.assertIn("hard", output["by_difficulty"])

            from dinov3.linear import export_features

            artifact = root / "features.parquet"
            export_features(samples, classes.classes, clean, base, "gram", device,
                            condition="original", partition="known_train", output=artifact)
            table = pq.read_table(artifact)
            self.assertEqual(table["instance_id"].to_pylist(),
                             [row.instance_id for row in train.rows])
            self.assertEqual(set(table["partition"].to_pylist()), {"known_train"})
            meta = json.loads(table.schema.metadata[b"osr"])
            self.assertEqual(meta["class_to_index"], classes.classes)
            self.assertEqual(meta["teacher_stage"], "gram")
            self.assertEqual(len(meta["linear_checkpoint_sha256"]), 64)
            self.assertEqual(table["features"].type.list_size, meta["feature_dimension"])
            from scripts.semantic_analysis import analyze

            tests = {condition: root / f"{condition}-final.parquet" for condition in ("original", "foreground")}
            for condition, output in tests.items():
                export_features(samples, classes.classes, clean, base, "gram", device,
                                condition=condition, partition="final_test", output=output)
            measured = analyze(artifact, tests, projection="pca")
            self.assertIn("hard", measured["evaluations"]["original"]["unknown_nearest_centroid_cosine"]["by_difficulty"])
            self.assertEqual(measured["representation_stability"]["count"], 3)

    def test_schema_v13_tight_rect_training_geometry_and_masks(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            root.joinpath("annotations").mkdir()
            root.joinpath("splits").mkdir()
            labels = ["n00000001", "n00000002", "n00000003"]
            classes = {
                "known_train": labels[:2],
                "known_validation": labels[:2],
                "known_test": labels[:2],
                "unknown_test": labels[2:],
                "unknown_difficulty": {labels[2]: "hard"},
            }
            root.joinpath("classes.json").write_text(json.dumps(classes))
            rows, assignments, membership = [], [], {"train": [], "validation": []}
            # Non-square tight crop (12x24) inside 36x40 source image, with genuine black pixel
            orig_h, orig_w = 36, 40
            ch, cw = 12, 24
            y0, x0 = 6, 8
            for idx, (part, wnid) in enumerate(
                [("known_train", labels[0]), ("known_train", labels[1]),
                 ("known_validation", labels[0]), ("known_validation", labels[1]),
                 ("known_test", labels[0]), ("known_test", labels[1]),
                 ("unknown_test", labels[2])]
            ):
                src_id = f"v13-src-{idx}"
                img = np.random.default_rng(100 + idx).integers(1, 255, (orig_h, orig_w, 3), dtype=np.uint8)
                img[y0 + 3, x0 + 5] = 0
                crop_mask = np.zeros((ch, cw), dtype=bool)
                crop_mask[0, 0] = crop_mask[-1, -1] = True
                crop_mask[2:10, 4:20] = True
                crop_rgb = np.where(crop_mask[..., None], img[y0:y0 + ch, x0:x0 + cw], np.uint8(0))
                original, foreground, xml = (root / f"{src_id}{suf}" for suf in (".jpg", ".png", ".xml"))
                Image.fromarray(img).save(original)
                Image.fromarray(crop_rgb).save(foreground)
                xml.write_text(f"<annotation><object><name>{wnid}</name></object></annotation>")
                split = "train" if part == "known_train" else "validation"
                iid = f"{src_id}__box_00"
                rows.append({
                    **pack_mask(crop_mask),
                    "instance_id": iid, "source_image_id": src_id, "source_split": split,
                    "box_idx": 0, "wnid": wnid, "disposition": "PASS", "active_membership": True,
                    "bbox_image_path": original.name, "final_image_path": foreground.name,
                    "bbox_annotation_path": xml.name,
                    "storage_layout": "native_tight_rect_v1",
                    "crop_x0": x0, "crop_y0": y0, "crop_w": cw, "crop_h": ch,
                    "stored_height": ch, "stored_width": cw,
                    "canvas_size": None, "pad_top": None, "pad_bottom": None,
                    "pad_left": None, "pad_right": None, "dx": None, "dy": None,
                    "orig_height": orig_h, "orig_width": orig_w,
                    "source_image_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
                    "final_image_sha256": hashlib.sha256(foreground.read_bytes()).hexdigest(),
                    "source_xml_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
                })
                assignments.append((iid, part))
                membership[split].append((iid, wnid, foreground.name))
            table = pa.Table.from_pylist(rows)
            pq.write_table(table, root / "annotations" / "metadata.parquet")
            with (root / "cohort.csv").open("w", newline="") as stream:
                csv.writer(stream).writerows([("instance_id", "partition"), *assignments])
            for split, srows in membership.items():
                with (root / "splits" / f"{split}.csv").open("w", newline="") as stream:
                    csv.writer(stream).writerows([("instance_id", "wnid", "image"), *srows])
            spec = root / "dataset.json"
            spec.write_text(json.dumps({
                "bbox_root": ".", "foreground_root": ".", "class_split": "classes.json", "cohort": "cohort.csv",
                "sampling": "matched_instance_exposures", "selection_condition": "original",
            }))
            samples, _, manifest, _, exposure = read_study(spec, include_training_geometry=True)
            fg_frac = exposure["training_geometry"]["median_mask_fraction_foreground"]
            orig_frac = exposure["training_geometry"]["median_mask_fraction_original"]
            expected_fg_count = int(crop_mask.sum())
            self.assertAlmostEqual(fg_frac, expected_fg_count / (ch * cw), places=6)
            self.assertAlmostEqual(orig_frac, expected_fg_count / (orig_h * orig_w), places=6)
            cfg = small_config()
            ds = SSLDataset(samples, "foreground", MultiCrop(cfg["crops"]), run_seed=cfg["seed"],
                            masks=diagnostic_masks(manifest, samples, 2))
            self.assertEqual(ds[0]["foreground_diagnostic"][0].item(), 1)
            # Fake non-null canvas_size alongside native_tight_rect_v1 must be rejected
            bad_rows = [dict(r, canvas_size=24) for r in rows]
            pq.write_table(pa.Table.from_pylist(bad_rows), manifest)
            with self.assertRaisesRegex(ValueError, "native_tight_rect_v1"):
                read_study(spec, include_training_geometry=True)


if __name__ == "__main__":
    unittest.main()
