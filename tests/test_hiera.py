"""Black-box acceptance tests for the standard Hiera-Base (hiera_base_224) classifier."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

try:
    from models import (
        HIERA_FEATURE_DIM,
        HIERA_INPUT_SIZE,
        HIERA_MODEL_ID,
        HieraBase224Classifier,
        build_hiera_base_224,
    )
    from models.hiera import validate_num_classes
except ModuleNotFoundError:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.models import (
        HIERA_FEATURE_DIM,
        HIERA_INPUT_SIZE,
        HIERA_MODEL_ID,
        HieraBase224Classifier,
        build_hiera_base_224,
    )
    from src.models.hiera import validate_num_classes


class HieraAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_1000 = build_hiera_base_224(num_classes=1000)
        cls.model_1000.eval()
        cls.model_7 = build_hiera_base_224(num_classes=7)
        cls.model_7.eval()

    def test_no_import_side_effects_and_no_download_on_init(self):
        added_repo = False
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
            added_repo = True
        added_src = False
        if str(SRC_DIR) not in sys.path:
            sys.path.insert(0, str(SRC_DIR))
            added_src = True

        try:
            with patch.dict(sys.modules), patch(
                "timm.create_model",
                side_effect=AssertionError("timm.create_model must not run on import"),
            ) as mock_create:
                for mod_name in ("models", "models.hiera", "src.models", "src.models.hiera"):
                    sys.modules.pop(mod_name, None)
                importlib.import_module("src.models")
                importlib.import_module("src.models.hiera")
                importlib.import_module("models")
                importlib.import_module("models.hiera")
                mock_create.assert_not_called()
        finally:
            if added_src and str(SRC_DIR) in sys.path:
                sys.path.remove(str(SRC_DIR))
            if added_repo and str(REPO_ROOT) in sys.path:
                sys.path.remove(str(REPO_ROOT))

        fake_backbone = MagicMock(spec=nn.Module)
        fake_backbone.num_features = 768
        with patch("timm.create_model", return_value=fake_backbone) as mock_create:
            clf = HieraBase224Classifier(num_classes=7)
            built = build_hiera_base_224(num_classes=11)

        self.assertEqual(mock_create.call_count, 2)
        for call, expected_k in zip(mock_create.call_args_list, (7, 11)):
            model_name = call.args[0] if call.args else call.kwargs.get("model_name")
            self.assertEqual(model_name, "hiera_base_224")
            self.assertIs(call.kwargs.get("pretrained"), False)
            self.assertEqual(call.kwargs.get("num_classes"), expected_k)
            self.assertNotIn("checkpoint_path", call.kwargs)
            self.assertNotIn("pretrained_cfg", call.kwargs)
            self.assertNotIn("cache_dir", call.kwargs)

        fake_backbone.to.assert_not_called()
        fake_backbone.cuda.assert_not_called()
        self.assertEqual(clf.num_classes, 7)
        self.assertEqual(built.num_classes, 11)

        for tensor in list(self.model_7.parameters()) + list(self.model_7.buffers()):
            self.assertEqual(tensor.device.type, "cpu")

    def test_import_path_compatibility(self):
        added_repo = False
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
            added_repo = True
        try:
            src_pkg = importlib.import_module("src.models")
            src_mod = importlib.import_module("src.models.hiera")
            expected_exports = {
                "HIERA_FEATURE_DIM",
                "HIERA_INPUT_SIZE",
                "HIERA_MODEL_ID",
                "HieraBase224Classifier",
                "build_hiera_base_224",
            }
            self.assertEqual(set(src_pkg.__all__), expected_exports)
            self.assertEqual(src_pkg.HIERA_MODEL_ID, "hiera_base_224")
            self.assertEqual(src_pkg.HIERA_INPUT_SIZE, (3, 224, 224))
            self.assertEqual(src_pkg.HIERA_FEATURE_DIM, 768)
            self.assertTrue(callable(src_mod.validate_num_classes))

            fake_backbone = MagicMock(spec=nn.Module)
            fake_backbone.num_features = 768
            with patch("timm.create_model", return_value=fake_backbone):
                inst = src_pkg.build_hiera_base_224(3)
                self.assertIsInstance(inst, src_pkg.HieraBase224Classifier)
        finally:
            if added_repo and str(REPO_ROOT) in sys.path:
                sys.path.remove(str(REPO_ROOT))

        added_src = False
        if str(SRC_DIR) not in sys.path:
            sys.path.insert(0, str(SRC_DIR))
            added_src = True
        try:
            models_pkg = importlib.import_module("models")
            models_mod = importlib.import_module("models.hiera")
            self.assertEqual(
                set(models_pkg.__all__),
                {
                    "HIERA_FEATURE_DIM",
                    "HIERA_INPUT_SIZE",
                    "HIERA_MODEL_ID",
                    "HieraBase224Classifier",
                    "build_hiera_base_224",
                },
            )
            self.assertEqual(models_pkg.HIERA_MODEL_ID, "hiera_base_224")
            self.assertEqual(models_pkg.HIERA_INPUT_SIZE, (3, 224, 224))
            self.assertEqual(models_pkg.HIERA_FEATURE_DIM, 768)
            self.assertTrue(callable(models_mod.validate_num_classes))

            fake_backbone = MagicMock(spec=nn.Module)
            fake_backbone.num_features = 768
            with patch("timm.create_model", return_value=fake_backbone):
                inst = models_pkg.build_hiera_base_224(3)
                self.assertIsInstance(inst, models_pkg.HieraBase224Classifier)
        finally:
            if added_src and str(SRC_DIR) in sys.path:
                sys.path.remove(str(SRC_DIR))

    def test_num_classes_validation_and_dynamic_k(self):
        invalid_values = [0, -1, -100, True, False, 1.5, 1.0, "10", None, [10]]
        for bad in invalid_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_num_classes(bad)
                with self.assertRaises(ValueError):
                    HieraBase224Classifier(num_classes=bad)
                with self.assertRaises(ValueError):
                    build_hiera_base_224(num_classes=bad)

        model_1 = build_hiera_base_224(num_classes=1)
        for model, expected_k in (
            (model_1, 1),
            (self.model_7, 7),
            (self.model_1000, 1000),
        ):
            with self.subTest(num_classes=expected_k):
                self.assertEqual(validate_num_classes(expected_k), expected_k)
                self.assertEqual(model.num_classes, expected_k)
                self.assertEqual(model.num_features, 768)
                self.assertEqual(model.model_id, HIERA_MODEL_ID)
                self.assertEqual(model.input_size, HIERA_INPUT_SIZE)
                self.assertEqual(model.backbone.head.fc.in_features, 768)
                self.assertEqual(model.backbone.head.fc.out_features, expected_k)

    def test_architecture_and_parameter_count(self):
        model = self.model_1000
        params_1000 = list(model.parameters())
        self.assertGreater(len(params_1000), 0)
        self.assertEqual(sum(p.numel() for p in params_1000), 51_524_968)
        self.assertTrue(all(p.requires_grad is True for p in params_1000))

        self.assertEqual(len(model.backbone.blocks), 24)
        self.assertEqual(list(model.backbone.stage_ends), [1, 4, 20, 23])
        self.assertEqual(model.num_features, 768)

        proj = model.backbone.patch_embed.proj
        self.assertIsInstance(proj, nn.Conv2d)
        self.assertEqual(proj.in_channels, 3)
        self.assertEqual(proj.out_channels, 96)
        self.assertEqual(proj.kernel_size, (7, 7))
        self.assertEqual(proj.stride, (4, 4))
        self.assertEqual(proj.padding, (3, 3))

        stage_specs = [(96, 1), (192, 2), (384, 4), (768, 8)]
        observed_stage_specs = [
            (model.backbone.blocks[idx].dim_out, model.backbone.blocks[idx].attn.heads)
            for idx in model.backbone.stage_ends
        ]
        self.assertEqual(observed_stage_specs, stage_specs)

        stage_bounds = zip([-1, *model.backbone.stage_ends[:-1]], model.backbone.stage_ends, stage_specs)
        stage_depths = []
        for prev_end, end, (expected_dim, expected_heads) in stage_bounds:
            stage_blocks = model.backbone.blocks[prev_end + 1 : end + 1]
            stage_depths.append(len(stage_blocks))
            for block in stage_blocks:
                self.assertEqual(block.dim_out, expected_dim)
                self.assertEqual(block.attn.heads, expected_heads)
        self.assertEqual(stage_depths, [2, 3, 16, 3])

        params_7 = list(self.model_7.parameters())
        self.assertEqual(sum(p.numel() for p in params_7), 50_755_968 + 769 * 7)
        self.assertTrue(all(p.requires_grad is True for p in params_7))

    def test_synthetic_forward_shapes_and_raw_logits(self):
        gen = torch.Generator(device="cpu").manual_seed(42)

        for model, batch_size, expected_k in (
            (self.model_7, 1, 7),
            (self.model_7, 2, 7),
            (self.model_1000, 1, 1000),
        ):
            with self.subTest(batch_size=batch_size, num_classes=expected_k):
                x = torch.randn(batch_size, 3, 224, 224, generator=gen)
                with torch.inference_mode():
                    logits = model(x)
                    feats = model.forward_features(x)
                    pooled = model.forward_pooled_features(x)
                    head_pre = model.forward_head(feats, pre_logits=True)
                    head_logits = model.forward_head(feats, pre_logits=False)
                    wf_logits, wf_pooled = model.forward_with_features(x)

                self.assertEqual(logits.shape, (batch_size, expected_k))
                self.assertEqual(feats.shape, (batch_size, 49, 768))
                self.assertEqual(pooled.shape, (batch_size, 768))
                self.assertEqual(wf_logits.shape, (batch_size, expected_k))
                self.assertEqual(wf_pooled.shape, (batch_size, 768))

                for tensor in (logits, feats, pooled, wf_logits, wf_pooled):
                    self.assertTrue(torch.isfinite(tensor).all())

                self.assertTrue(torch.allclose(head_pre, pooled, atol=1e-6, rtol=1e-6))
                self.assertTrue(torch.allclose(head_logits, logits, atol=1e-6, rtol=1e-6))
                self.assertTrue(torch.allclose(wf_logits, logits, atol=1e-6, rtol=1e-6))
                self.assertTrue(torch.allclose(wf_pooled, pooled, atol=1e-6, rtol=1e-6))

                # Fresh timm pretrained=False models zero-init head.fc, so raw logits sum to 0.0 (not 1.0).
                self.assertFalse(
                    torch.allclose(logits.sum(dim=-1), torch.ones(batch_size))
                )

        for mod in self.model_7.backbone.head.modules():
            self.assertNotIsInstance(mod, (nn.Softmax, nn.LogSoftmax))

        nonzero_model = build_hiera_base_224(num_classes=5)
        nonzero_model.eval()
        with torch.no_grad():
            fc_gen = torch.Generator(device="cpu").manual_seed(123)
            nonzero_model.backbone.head.fc.weight.copy_(
                torch.randn_like(nonzero_model.backbone.head.fc.weight, generator=fc_gen)
            )
            nonzero_model.backbone.head.fc.bias.copy_(
                torch.tensor([-2.5, -1.0, 0.5, -3.0, 1.25])
            )

        x2 = torch.randn(2, 3, 224, 224, generator=gen)
        with torch.inference_mode():
            nz_logits, nz_pooled = nonzero_model.forward_with_features(x2)
            nz_direct = nonzero_model(x2)
            nz_expected = nonzero_model.backbone.head.fc(nz_pooled)

        self.assertTrue(torch.allclose(nz_logits, nz_direct, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(nz_logits, nz_expected, atol=1e-6, rtol=1e-6))
        self.assertTrue((nz_logits < 0).any())
        self.assertFalse(torch.allclose(nz_logits.sum(dim=-1), torch.ones(2)))

    def test_input_validation(self):
        bad_inputs = [
            "not_a_tensor",
            torch.randn(3, 224, 224),
            torch.randn(1, 1, 3, 224, 224),
            torch.randn(0, 3, 224, 224),
            torch.randn(1, 1, 224, 224),
            torch.randn(1, 4, 224, 224),
            torch.randn(1, 3, 256, 256),
            torch.randn(1, 3, 112, 112),
            torch.randn(1, 3, 224, 256),
            torch.randint(0, 255, (1, 3, 224, 224), dtype=torch.uint8),
            torch.zeros((1, 3, 224, 224), dtype=torch.int64),
        ]
        for bad in bad_inputs:
            shape_desc = getattr(bad, "shape", type(bad).__name__)
            dtype_desc = getattr(bad, "dtype", None)
            for fn_name in (
                "forward",
                "forward_features",
                "forward_pooled_features",
                "forward_with_features",
            ):
                with self.subTest(fn=fn_name, shape=shape_desc, dtype=dtype_desc):
                    with self.assertRaises(ValueError):
                        getattr(self.model_7, fn_name)(bad)

    def test_nn_module_loss_backward_state_dict_and_modes(self):
        model = build_hiera_base_224(num_classes=5)
        model.train()
        self.assertTrue(model.training)
        self.assertTrue(model.backbone.training)

        gen = torch.Generator(device="cpu").manual_seed(99)
        x = torch.randn(2, 3, 224, 224, generator=gen)
        targets = torch.tensor([1, 3], dtype=torch.long)

        logits = model(x)
        self.assertTrue(logits.requires_grad)
        loss = F.cross_entropy(logits, targets)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"Missing grad for {name}")
        self.assertGreater(model.backbone.head.fc.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(model.backbone.head.fc.bias.grad.abs().sum().item(), 0.0)

        stem = model.backbone.patch_embed.proj.weight
        before = stem.detach().clone()
        self.assertEqual(torch.count_nonzero(stem.grad).item(), 0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        self.assertEqual({id(p) for group in optimizer.param_groups for p in group["params"]},
                         {id(p) for p in model.parameters()})
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), targets).backward()
        self.assertTrue(stem.grad.isfinite().all())
        self.assertGreater(torch.count_nonzero(stem.grad).item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(stem, before))

        model.zero_grad(set_to_none=True)
        wf_logits, wf_pooled = model.forward_with_features(x)
        self.assertTrue(wf_logits.requires_grad)
        self.assertTrue(wf_pooled.requires_grad)

        with torch.no_grad():
            model.backbone.head.fc.weight.copy_(
                torch.randn_like(model.backbone.head.fc.weight, generator=gen)
            )
            model.backbone.head.fc.bias.copy_(
                torch.randn_like(model.backbone.head.fc.bias, generator=gen)
            )

        state = model.state_dict()
        reloaded = build_hiera_base_224(num_classes=5)
        load_result = reloaded.load_state_dict(state)
        self.assertEqual(load_result.missing_keys, [])
        self.assertEqual(load_result.unexpected_keys, [])

        model.eval()
        reloaded.eval()
        self.assertFalse(model.training)
        self.assertFalse(model.backbone.training)

        moved = reloaded.to(torch.device("cpu"))
        self.assertIs(moved, reloaded)
        for p in reloaded.parameters():
            self.assertEqual(p.device.type, "cpu")

        with torch.inference_mode():
            orig_logits, orig_pooled = model.forward_with_features(x)
            new_logits, new_pooled = reloaded.forward_with_features(x)
        self.assertTrue(torch.equal(orig_logits, new_logits))
        self.assertTrue(torch.equal(orig_pooled, new_pooled))


if __name__ == "__main__":
    unittest.main()
