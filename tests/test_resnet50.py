"""Synthetic acceptance checks for the ResNet-50 V1.5 architecture and adaptive config."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torchvision.models import ResNet50_Weights

from models import build_resnet50
from resnet50.config import DEFAULT, load_config
from resnet50.trainer import initialize_model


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

    def test_configuration_rejects_fixed_batch_invalid_buckets_and_schedule(self):
        config = load_config(DEFAULT)
        self.assertEqual(config["training"]["epochs"], 90)
        self.assertEqual(config["repeats"], 1)
        self.assertIn("batch_schedule", config)
        with TemporaryDirectory() as directory:
            recipe = Path(directory) / "recipe.json"
            fixed = {k: v for k, v in config.items() if k != "batch_schedule"}
            fixed["training"] = {**config["training"], "scale_lr": True}
            recipe.write_text(json.dumps(fixed))
            with self.assertRaisesRegex(ValueError, "adaptive progressive batch-size schedule"):
                load_config(recipe)
            config["training"]["warmup_epochs"] = 90
            recipe.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "schedule"):
                load_config(recipe)
            config["training"]["warmup_epochs"] = 5
            config["input"]["buckets"] = [[32, 32]]
            recipe.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "BatchNorm"):
                load_config(recipe)
