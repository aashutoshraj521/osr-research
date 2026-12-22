"""Focused, lightweight CPU verification tests for Hiera-Base two-stage sparse MAE.

Uses small in-memory tensors and lightweight test-only decoder widths where gradients/steps
are exercised so verification stays fast and never competes with production dataset build.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hiera_mae.cli import dispatch, parse_args
from hiera_mae.config import (
    DEFAULT_PROFILES_PATH,
    DEFAULT_RECIPE_TEMPLATE,
    HIERA_MAE_PROFILES,
    load_profiles,
    require_training_authorization,
    validate_recipe,
)
from hiera_mae.data import letterbox_with_validity
from hiera_mae.engine import (
    save_stage1_checkpoint,
    save_stage2_checkpoint,
    train_stage2_epoch,
    verify_stage1_artifact,
)
from hiera_mae.masking import (
    compute_padding_aware_mae_loss,
    generate_mask_unit_mask,
    patchify_mask_units_2d,
)
from hiera_mae.model import (
    build_hiera_mae,
    create_initial_stage1,
    restore_initial_stage1,
    state_dict_digest,
    transfer_encoder_to_classifier,
)


def _reference_padding_aware_mae_numpy(
    images: np.ndarray,
    preds: np.ndarray,
    keep_mask: np.ndarray,
    valid_mask: np.ndarray,
    *,
    patch_size: int = 32,
    normalize_targets: bool = True,
    var_eps: float = 1e-6,
) -> float:
    """Independent double-precision Python/NumPy reference for padding-aware MAE loss."""
    b, c, h, w = images.shape
    gh, gw = h // patch_size, w // patch_size
    unit_losses = []
    for bi in range(b):
        for r in range(gh):
            for col in range(gw):
                idx = r * gw + col
                if keep_mask[bi, idx]:
                    continue
                y0, x0 = r * patch_size, col * patch_size
                patch = images[bi, :, y0 : y0 + patch_size, x0 : x0 + patch_size].astype(np.float64).reshape(-1)
                v = valid_mask[bi, y0 : y0 + patch_size, x0 : x0 + patch_size]
                v3 = np.broadcast_to(v[None, :, :], (c, patch_size, patch_size)).reshape(-1).astype(np.float64)
                cnt = float(v3.sum())
                if cnt == 0.0:
                    continue
                if normalize_targets:
                    mean = float((patch * v3).sum() / cnt)
                    diff = (patch - mean) * v3
                    var = float((diff ** 2).sum() / max(cnt - 1.0, 1.0))
                    target = diff / math.sqrt(var + var_eps)
                else:
                    target = patch * v3
                p = preds[bi, idx].astype(np.float64)
                mse = float((((p - target) ** 2) * v3).sum() / cnt)
                unit_losses.append(mse)
    return float(np.mean(unit_losses))


def _sample_recipe(*, decoder_embed_dim: int = 512, decoder_depth: int = 8, decoder_num_heads: int = 16) -> dict:
    return {
        "backbone": "hiera_base_224",
        "official_reference_commit": "b12b842542ee5c757fcfec8c41f6b56fcbe89b65",
        "mask_ratio": 0.6,
        "mask_unit_pixels": 32,
        "q_pool": 3,
        "pred_stride": 32,
        "decoder_embed_dim": decoder_embed_dim,
        "decoder_depth": decoder_depth,
        "decoder_num_heads": decoder_num_heads,
        "decoder_mlp_ratio": 4.0,
        "transfer_encoder_norm": True,
        "normalize_targets": True,
        "target_var_eps": 1e-6,
        "resampling": "bicubic",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "flip_probability": 0.5,
        "stage1": {
            "epochs": 2,
            "micro_batch_size": 2,
            "accumulation": 1,
            "warmup_updates": 1,
            "lr": 1e-4,
            "min_lr": 1e-5,
            "betas": [0.9, 0.95],
            "weight_decay": 0.05,
            "gradient_clip": 1.0,
            "precision": "fp32",
            "workers": 0,
            "pin_memory": False,
        },
        "stage2": {
            "epochs": 2,
            "micro_batch_size": 2,
            "accumulation": 1,
            "warmup_updates": 1,
            "lr": 1e-3,
            "min_lr": 1e-4,
            "betas": [0.9, 0.999],
            "weight_decay": 0.05,
            "label_smoothing": 0.0,
            "gradient_clip": None,
            "precision": "fp32",
            "workers": 0,
            "pin_memory": False,
        },
        "selection_condition": "original",
        "known_acceptance": 0.95,
        "energy_temperature": 1.0,
    }


class HieraMAEConfigAndMaskTests(unittest.TestCase):
    def test_profiles_and_template_fail_closed(self):
        profs = load_profiles(DEFAULT_PROFILES_PATH)
        self.assertEqual(set(profs.keys()), set(HIERA_MAE_PROFILES))
        with self.assertRaises(ValueError):
            validate_recipe(DEFAULT_RECIPE_TEMPLATE)
        with self.assertRaises(PermissionError):
            require_training_authorization(profs["HIERA-MAE-ORIGINAL"], False)
        cfg = _sample_recipe()
        self.assertEqual(validate_recipe(cfg)["pred_stride"], 32)
        _parser, args = parse_args(["validate-config"])
        out = dispatch(args)
        self.assertEqual(set(out["profiles"].keys()), set(HIERA_MAE_PROFILES))

    def test_mask_unit_counts_and_reproducibility(self):
        m1 = generate_mask_unit_mask(num_units=49, mask_ratio=0.6, source_id="s1", instance_id="s1__box_00", run="r0", epoch=1)
        m2 = generate_mask_unit_mask(num_units=49, mask_ratio=0.6, source_id="s1", instance_id="s1__box_00", run="r0", epoch=1)
        m_ep2 = generate_mask_unit_mask(num_units=49, mask_ratio=0.6, source_id="s1", instance_id="s1__box_00", run="r0", epoch=2)
        self.assertEqual(m1.shape, (49,))
        self.assertEqual(m1.dtype, torch.bool)
        self.assertEqual(int(m1.sum().item()), 19)
        self.assertEqual(int((~m1).sum().item()), 30)
        self.assertTrue(torch.equal(m1, m2))
        self.assertFalse(torch.equal(m1, m_ep2))

    def test_patchify_matches_official_get_pixel_label_2d(self):
        x = torch.randn(2, 3, 224, 224)
        ours = patchify_mask_units_2d(x, 32)
        official = x.permute(0, 2, 3, 1).unfold(1, 32, 32).unfold(2, 32, 32).flatten(1, 2).flatten(2)
        self.assertEqual(ours.shape, (2, 49, 3072))
        self.assertTrue(torch.equal(ours, official))

    def test_padding_aware_mae_loss_matches_numpy_reference_and_diagnostics(self):
        torch.manual_seed(5)
        images = torch.randn(2, 3, 224, 224)
        preds = torch.randn(2, 49, 3072)
        keep = torch.stack([
            generate_mask_unit_mask(num_units=49, mask_ratio=0.6, source_id=f"s{i}", instance_id=f"i{i}", run="t", epoch=1)
            for i in range(2)
        ])
        valid = torch.ones(2, 224, 224, dtype=torch.bool)
        # Mask out top 64 rows as external letterbox padding -> leaves completely empty & partial units!
        valid[0, :64, :] = False
        valid[1, :16, :] = False
        fg = torch.zeros(2, 224, 224, dtype=torch.bool)
        fg[:, 80:160, 80:160] = True

        loss, diag = compute_padding_aware_mae_loss(images, preds, keep, valid, pred_stride=32, fg_mask=fg)
        ref = _reference_padding_aware_mae_numpy(images.numpy(), preds.numpy(), keep.numpy(), valid.numpy())
        self.assertTrue(math.isclose(loss.item(), ref, rel_tol=1e-5, abs_tol=1e-5), f"{loss.item()} vs {ref}")
        self.assertEqual(loss.dtype, torch.float32)
        self.assertGreater(diag["skipped_empty_padded_units"], 0)
        self.assertIsNotNone(diag["fg_only_mse"])
        self.assertIsNotNone(diag["bg_only_mse"])
        self.assertIsNotNone(diag["masked_fg_fraction"])

        # Loss MUST NOT change when foreground diagnostic mask is omitted or altered.
        loss_no_fg, _ = compute_padding_aware_mae_loss(images, preds, keep, valid, pred_stride=32, fg_mask=None)
        self.assertTrue(torch.equal(loss, loss_no_fg))

        # Changing padded pixels in images must NOT change target stats or loss.
        corrupted = images.clone()
        corrupted[0, :, :64, :] = 1e6
        corrupted[1, :, :16, :] = -1e6
        loss_corrupted, _ = compute_padding_aware_mae_loss(corrupted, preds, keep, valid, pred_stride=32)
        self.assertTrue(torch.allclose(loss, loss_corrupted, atol=1e-6, rtol=1e-6))

    def test_zero_variance_patch_is_finite(self):
        images = torch.zeros(1, 3, 224, 224)
        preds = torch.zeros(1, 49, 3072)
        keep = generate_mask_unit_mask(num_units=49, mask_ratio=0.6, source_id="z", instance_id="z0", run="t", epoch=1).unsqueeze(0)
        valid = torch.ones(1, 224, 224, dtype=torch.bool)
        loss, diag = compute_padding_aware_mae_loss(images, preds, keep, valid, pred_stride=32)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(diag["zero_variance_units"], 30)

    def test_letterbox_with_validity_geometry_only(self):
        # Pure black image MUST still have valid_mask=True inside image extent and False in letterbox bars.
        rgb = np.zeros((100, 200, 3), dtype=np.uint8)
        from PIL import Image
        fitted, valid, _fg = letterbox_with_validity(rgb, (224, 224), resample=Image.Resampling.BILINEAR)
        self.assertEqual(fitted.shape, (224, 224, 3))
        self.assertEqual(valid.shape, (224, 224))
        self.assertFalse(valid[0, 112])   # top letterbox bar
        self.assertTrue(valid[112, 112])  # inside black foreground image extent!


class HieraMAEModelAndTransferTests(unittest.TestCase):
    def test_official_reference_architecture_construction(self):
        # Construction & shape inspection only (no heavyweight full-decoder forward on CPU).
        model = build_hiera_mae(q_pool=3, decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16)
        self.assertEqual(model.encoder_dim_out, 768)
        self.assertEqual(model.pred_stride, 32)
        self.assertEqual(model.pred_dim, 3072)
        self.assertEqual(len(model.decoder_blocks), 8)
        self.assertEqual(model.decoder_embed_dim, 512)
        self.assertEqual(model.decoder_num_heads, 16)
        self.assertEqual(tuple(model.decoder_pos_embed.shape), (1, 49, 512))
        self.assertEqual(len(model.multi_scale_fusion_heads), 4)
        self.assertEqual(model.multi_scale_fusion_heads[0].kernel_size, (8, 8))
        self.assertEqual(model.multi_scale_fusion_heads[1].kernel_size, (4, 4))
        self.assertEqual(model.multi_scale_fusion_heads[2].kernel_size, (2, 2))
        self.assertIsInstance(model.multi_scale_fusion_heads[3], nn.Identity)

    def test_sparse_encoder_shapes_and_zero_hidden_pixel_leakage(self):
        # Use tiny decoder (depth=1, dim=64, heads=2) for fast CPU verification.
        model = build_hiera_mae(q_pool=3, decoder_embed_dim=64, decoder_depth=1, decoder_num_heads=2)
        model.eval()
        torch.manual_seed(42)
        x = torch.randn(1, 3, 224, 224)
        keep = generate_mask_unit_mask(num_units=49, mask_ratio=0.6, source_id="a", instance_id="a0", run="r", epoch=1).unsqueeze(0)

        # Build pixel-level hidden mask matching [1, 1, 224, 224].
        pix_keep = keep.view(1, 1, 7, 7).repeat_interleave(32, dim=2).repeat_interleave(32, dim=3)
        x_corrupted = x.clone()
        x_corrupted[~pix_keep.expand_as(x)] = 9999.0

        with torch.inference_mode():
            lat1, interms1 = model.forward_encoder(x, keep)
            lat2, interms2 = model.forward_encoder(x_corrupted, keep)
            pred, pred_keep = model.forward_decoder(lat1, keep)

        # Exact stage shapes: [B, 19, 8, 8, 96], [B, 19, 4, 4, 192], [B, 19, 2, 2, 384], [B, 19, 1, 1, 768].
        expected_shapes = [
            (1, 19, 8, 8, 96),
            (1, 19, 4, 4, 192),
            (1, 19, 2, 2, 384),
            (1, 19, 1, 1, 768),
        ]
        self.assertEqual([tuple(t.shape) for t in interms1], expected_shapes)
        self.assertEqual(tuple(lat1.shape), (1, 19, 1, 1, 768))
        self.assertEqual(tuple(pred.shape), (1, 49, 3072))
        self.assertEqual(tuple(pred_keep.shape), (1, 49))
        self.assertEqual(int(pred_keep.sum().item()), 19)

        # ZERO hidden-pixel leakage!
        self.assertTrue(torch.equal(lat1, lat2))
        for t1, t2 in zip(interms1, interms2, strict=True):
            self.assertTrue(torch.equal(t1, t2))

    def test_strict_encoder_transfer_checkpoint_and_osr_adapter(self):
        model = build_hiera_mae(q_pool=3, decoder_embed_dim=64, decoder_depth=1, decoder_num_heads=2)
        enc_state = model.encoder_state_dict()
        enc_norm = {f"encoder_norm.{s}": getattr(model.encoder_norm, s).detach().cpu() for s in ("weight", "bias")}

        clf, report = transfer_encoder_to_classifier(enc_state, num_classes=5, encoder_norm_state=enc_norm, transfer_encoder_norm=True)
        self.assertEqual(report["missing_encoder_keys"], [])
        self.assertEqual(report["unexpected_encoder_keys"], [])
        self.assertTrue(report["encoder_norm_transferred_to_head_norm"])
        self.assertEqual(report["freshly_initialized_keys"], ["head.fc.bias", "head.fc.weight"])
        self.assertTrue(all(p.requires_grad for p in clf.parameters()))

        # Confirm zero decoder keys leaked into classifier.
        self.assertFalse(any("decoder" in k or "fusion" in k or "mask_token" in k for k in clf.state_dict()))

        # Verify raw [B, 5] logits, [B, 768] pooled features, and OSR/COSTARR adapter parity.
        x = torch.randn(2, 3, 224, 224)
        clf.eval()
        with torch.inference_mode():
            logits, pooled = clf.forward_with_features(x)
        self.assertEqual(tuple(logits.shape), (2, 5))
        self.assertEqual(tuple(pooled.shape), (2, 768))

        from osr.adapters import check_logits, classifier_parameters

        params = classifier_parameters(clf, "hiera_base_224")
        self.assertEqual(params["weight"].shape, (5, 768))
        max_err = check_logits(pooled.double().numpy(), logits.double().numpy(), params, atol=1e-5, rtol=1e-5)
        self.assertLess(max_err, 1e-5)

        # Reject incompatible encoder transfer keys (fail closed).
        bad_state = dict(enc_state)
        bad_state.pop(next(iter(bad_state)))
        with self.assertRaises(ValueError):
            transfer_encoder_to_classifier(bad_state, num_classes=5)

    def test_paired_init_and_stage1_checkpoint_roundtrip(self):
        cfg = _sample_recipe(decoder_embed_dim=64, decoder_depth=1, decoder_num_heads=2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "init_s1.pt"
            _prov, sha = create_initial_stage1(p, trial=0, recipe=cfg)
            m1 = build_hiera_mae(q_pool=3, decoder_embed_dim=64, decoder_depth=1, decoder_num_heads=2)
            m2 = build_hiera_mae(q_pool=3, decoder_embed_dim=64, decoder_depth=1, decoder_num_heads=2)
            restore_initial_stage1(m1, p, sha, trial=0)
            restore_initial_stage1(m2, p, sha, trial=0)
            self.assertEqual(state_dict_digest(m1.state_dict()), state_dict_digest(m2.state_dict()))


if __name__ == "__main__":
    unittest.main()
