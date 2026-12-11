"""Synthetic acceptance checks for the ResNet-50 baseline and paired CLI."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import pyarrow.parquet as pq
from torchvision.models import ResNet50_Weights

from models import build_resnet50
from resnet50.cli import main
from resnet50.config import DEFAULT, EVALUATIONS, PROFILES, load_config
from resnet50.trainer import initialize_model
from standard_vit.metrics import knownness
from test_dinov3 import FIXTURE_EVIDENCE, fixture, fixture_authorization


class ResNet50Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.no_grad()
    def test_architecture_and_stage_outputs(self):
        with patch.object(ResNet50_Weights, "get_state_dict", side_effect=AssertionError("weight access")):
            model = build_resnet50(1000).eval()
        backbone = model.backbone
        stages = (backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4)
        self.assertEqual([len(stage) for stage in stages], [3, 4, 6, 3])
        self.assertEqual(backbone.conv1.kernel_size, (7, 7))
        self.assertEqual(backbone.conv1.stride, (2, 2))
        for stage in stages[1:]:
            self.assertEqual(stage[0].conv1.stride, (1, 1))
            self.assertEqual(stage[0].conv2.stride, (2, 2))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 25_557_032)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        for height, width in ((224, 224), (224, 320)):
            images = torch.randn(1, 3, height, width)
            maps = model.forward_intermediates(images)
            pooled = model.forward_intermediates(images, pooled=True)
            for index, (name, channels) in enumerate(zip(maps, (256, 512, 1024, 2048), strict=True)):
                stride = 2 ** (index + 2)
                self.assertEqual(maps[name].shape, (1, channels, height // stride, width // stride))
                self.assertEqual(pooled[name].shape, (1, channels))
                torch.testing.assert_close(pooled[name], maps[name].mean((2, 3)))
            logits, features = model.forward_with_features(images)
            self.assertEqual(features.shape, (1, 2048))
            self.assertEqual(logits.shape, (1, 1000))
            torch.testing.assert_close(features, pooled["layer4"], atol=0, rtol=0)
            torch.testing.assert_close(logits, backbone(images), atol=0, rtol=0)
        self.assertEqual(backbone.bn1.num_batches_tracked.item(), 0)

    def test_trainability_gradcam_and_pair_seed(self):
        base = {"seed_run": "resnet50:repeat-1", "class_to_index": {"a": 0, "b": 1}}
        device = torch.device("cpu")
        model, first = initialize_model({**base, "condition": "original"}, device)
        _, second = initialize_model({**base, "condition": "foreground"}, device)
        _, distinct = initialize_model({**base, "seed_run": "resnet50:repeat-2"}, device)
        self.assertEqual(first, second)
        self.assertNotEqual(first, distinct)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 23_512_130)
        captured = []
        handle = model.grad_cam_target.register_forward_hook(lambda module, inputs, output: captured.append(output))
        inputs, labels = torch.randn(2, 3, 64, 96), torch.tensor([0, 1])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        try:
            previous = model.backbone.conv1.weight.detach().clone()
            logits = model(inputs)
            self.assertEqual(logits.shape, (2, 2))
            # The target also supports gradient-based interpretation in eval mode.
            model.eval()
            eval_logits = model(inputs)
            gradient, = torch.autograd.grad(eval_logits[:, 0].sum(), captured[-1])
            self.assertTrue(torch.isfinite(gradient).all() and gradient.abs().sum() > 0)
            model.train()
            torch.nn.CrossEntropyLoss()(logits, labels).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            optimizer.step()
            self.assertFalse(torch.equal(previous, model.backbone.conv1.weight))
            self.assertEqual(model.backbone.bn1.num_batches_tracked.item(), 1)
        finally:
            handle.remove()

    def test_paired_cli_resume_evaluation_and_feature_artifacts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            study = fixture(root)
            config = load_config(DEFAULT)
            for name, value in (("micro_batch_size", 2), ("accumulation", 2)):
                config["runtime"][name] = value
            config["training"].update(epochs=2, warmup_epochs=1)
            config["input"]["buckets"] = [[64, 96]]
            recipe = root / "recipe.json"
            recipe.write_text(json.dumps(config))
            runs = root / "runs"

            def args(profile, run_dir=runs):
                return ["--profile", profile, "--config", str(recipe), "--device", "cpu", "--data", str(study),
                        "--run-dir", str(run_dir)]

            original, foreground = PROFILES

            def interrupt(value):
                if value.get("epoch") == 1:
                    raise InterruptedError("synthetic interruption")

            with (patch("resnet50.cli.report", side_effect=interrupt),
                  patch("resnet50.cli.authorize_training", side_effect=fixture_authorization)):
                with self.assertRaises(InterruptedError):
                    main(["train", *args(original), "--authorize-training", *FIXTURE_EVIDENCE])
            with (patch("resnet50.cli.report"),
                  patch("resnet50.cli.authorize_training", side_effect=fixture_authorization)):
                main(["train", *args(original), "--authorize-training", *FIXTURE_EVIDENCE, "--resume"])
                main(["train", *args(foreground), "--authorize-training", *FIXTURE_EVIDENCE])
                main(["train", *args(original, root / "control"), "--authorize-training", *FIXTURE_EVIDENCE])

            def state(run_dir, profile):
                path = run_dir / "repeat-1" / profile
                pointer = json.loads((path / "latest.json").read_text())
                return torch.load(path / f"state-{pointer['slot']}.pt", weights_only=True)

            left, right = state(runs, original), state(runs, foreground)
            self.assertEqual(left["provenance"]["initialization_sha256"], right["provenance"]["initialization_sha256"])
            self.assertEqual(left["budget"], right["budget"])
            self.assertEqual(left["global_step"], 4)
            self.assertEqual(int(left["model"]["backbone.bn1.num_batches_tracked"]), 8)
            self.assertFalse(torch.equal(left["model"]["backbone.conv1.weight"],
                                         right["model"]["backbone.conv1.weight"]))
            del right
            control = state(root / "control", original)
            self.assertEqual(left["scheduler"], control["scheduler"])
            self.assertTrue(all(torch.equal(value, control["model"][name]) for name, value in left["model"].items()))
            del control, left

            with patch("resnet50.cli.report"):
                for profile, training_condition in PROFILES.items():
                    for testing_condition in PROFILES.values():
                        evaluation_id = EVALUATIONS[training_condition, testing_condition]
                        report, artifact = (root / f"{evaluation_id}.{suffix}" for suffix in ("json", "parquet"))
                        main(["evaluate", *args(profile), "--condition", testing_condition, "--output", str(report),
                              "--artifacts", str(artifact)])
                        result = json.loads(report.read_text())
                        self.assertEqual(result["evaluation_id"], evaluation_id)
                        self.assertEqual(result["calibration_condition"], training_condition)
                        self.assertEqual(result["test_size"], 3)
                        for method in ("mls", "energy"):
                            self.assertIn("oscr", result[method]["unknown_detection"])
                            self.assertIn("auroc", result[method]["by_difficulty"]["hard"])
                            self.assertIn("known_validation", result[method]["score_quantiles"])
                        table = pq.read_table(artifact)
                        metadata = json.loads(table.schema.metadata[b"osr"])
                        self.assertEqual(metadata["checkpoint_sha256"], result["checkpoint_sha256"])
                        self.assertEqual(table.schema.field("features").type.list_size, 2048)
                        self.assertEqual(table.schema.field("logits").type.list_size, 2)
                        logits = torch.tensor(table["logits"].to_pylist())
                        self.assertEqual(knownness(logits).tolist(), table["mls"].to_pylist())
                output = root / "known-training.parquet"
                main(["features", *args(original), "--partition", "known_train", "--output", str(output)])
                cache = pq.read_table(output)
                self.assertEqual(cache.num_rows, 8)
                self.assertEqual(set(cache["partition"].to_pylist()), {"known_train"})
                self.assertEqual(json.loads(cache.schema.metadata[b"osr"])["partition"], "known_train")
                from scripts.semantic_analysis import analyze

                measured = analyze(output, {view: root / f"{EVALUATIONS['original', view]}.parquet"
                                            for view in PROFILES.values()})
                self.assertEqual(measured["feature_contract"]["normalization"], "native_adaptive_average_pool")
                self.assertEqual(measured["representation_stability"]["count"], 3)

    def test_configuration_rejects_invalid_buckets_and_schedule(self):
        config = load_config(DEFAULT)
        self.assertEqual(config["training"]["epochs"], 90)
        self.assertEqual(config["repeats"], 3)
        with TemporaryDirectory() as directory:
            recipe = Path(directory) / "recipe.json"
            config["training"]["warmup_epochs"] = 90
            recipe.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "schedule"):
                load_config(recipe)
            config["training"]["warmup_epochs"] = 5
            config["input"]["buckets"] = [[32, 32]]
            recipe.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "BatchNorm"):
                load_config(recipe)
