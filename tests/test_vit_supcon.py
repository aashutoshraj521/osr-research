"""Focused, lightweight CPU verification tests for isolated ViT-B/16 two-stage SupCon.

Uses small in-memory tensor fixtures and temporary directories only.
Does NOT touch GPU, production datasets, or running dataset construction processes.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from standard_vit.data import Sample
from vit_supcon.cli import dispatch, parse_args
from vit_supcon.config import (
    DEFAULT_PROFILES_PATH,
    DEFAULT_RECIPE_TEMPLATE,
    SUPCON_PROFILES,
    load_profiles,
    require_training_authorization,
    validate_recipe,
)
from vit_supcon.data import (
    ClassBalancedBatchSampler,
    SupConTwoViewDataset,
    build_class_balanced_batches,
)
from vit_supcon.diagnostics import cosine_similarity_statistics, summarize_contrastive_history
from vit_supcon.engine import (
    fit_stage1,
    fit_stage2,
    stage_epoch_path,
    train_stage1_epoch,
    train_stage2_epoch,
    verify_encoder_frozen,
    verify_stage1_artifact,
)
from vit_supcon.loss import supcon_loss
from vit_supcon.model import (
    CLS_EMBED_DIM,
    DEFAULT_PROJECTION_DIM,
    ViTLinearProbe,
    ViTSupConEncoder,
    ViTSupConProjectionHead,
    build_stage1_model,
    create_initial_classifier,
    create_initial_stage1,
    restore_initial_classifier,
    restore_initial_stage1,
    state_dict_digest,
)


def _reference_supcon_numpy(z1: np.ndarray, z2: np.ndarray, labels: np.ndarray, tau: float) -> float:
    """Independent double-precision Python/NumPy loop implementing Khosla et al. Eq. (2)."""
    z = np.concatenate([z1.astype(np.float64), z2.astype(np.float64)], axis=0)
    y = np.concatenate([labels, labels], axis=0)
    n = z.shape[0]
    total = 0.0
    for i in range(n):
        positives = [j for j in range(n) if j != i and y[j] == y[i]]
        others = [j for j in range(n) if j != i]
        logits = np.array([float(np.dot(z[i], z[j])) / tau for j in others], dtype=np.float64)
        m = float(np.max(logits))
        log_denom = m + math.log(float(np.sum(np.exp(logits - m))))
        pos_sum = 0.0
        for p in positives:
            logit_ip = float(np.dot(z[i], z[p])) / tau
            pos_sum += logit_ip - log_denom
        total += -pos_sum / len(positives)
    return total / n


def _sample_recipe(*, classes_per_batch: int = 2, samples_per_class: int = 2) -> dict:
    return {
        "backbone": "vit_base_patch16_224",
        "embedding_dim": 768,
        "projection_hidden_dim": 768,
        "projection_dim": 128,
        "temperature": 0.1,
        "augmentation_policy": "reference",
        "candidate_augmentations": {
            "enabled": False,
            "color_jitter": None,
            "grayscale_probability": None,
            "rotation_degrees": None,
            "translate_fraction": None,
        },
        "resampling": "bilinear",
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "flip_probability": 0.5,
        "sampler": {
            "mode": "class_balanced",
            "classes_per_batch": classes_per_batch,
            "samples_per_class": samples_per_class,
            "prefer_distinct_sources": True,
            "rare_class_policy": "report_and_fail",
            "drop_last": False,
        },
        "stage1": {
            "epochs": 2,
            "accumulation": 1,
            "warmup_updates": 1,
            "lr": 0.01,
            "min_lr": 0.001,
            "betas": [0.9, 0.999],
            "weight_decay": 0.0,
            "gradient_clip": 1.0,
            "precision": "fp32",
            "gradient_checkpointing": False,
            "drop_path_rate": 0.0,
            "workers": 0,
            "pin_memory": False,
        },
        "stage2": {
            "epochs": 2,
            "micro_batch_size": 2,
            "accumulation": 1,
            "warmup_updates": 1,
            "lr": 0.01,
            "min_lr": 0.001,
            "betas": [0.9, 0.999],
            "weight_decay": 0.0,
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


class TinyBackbone(nn.Module):
    """Tiny CPU encoder mimicking timm ViT forward_features / forward_head contract."""

    def __init__(self, embed_dim: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_features = embed_dim
        self.proj = nn.Linear(3, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Identity()

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        pooled = images.mean(dim=(2, 3))
        return self.norm(self.proj(pooled)).unsqueeze(1)

    def forward_head(self, tokens: torch.Tensor, pre_logits: bool = False) -> torch.Tensor:
        cls = tokens[:, 0]
        return cls if pre_logits else self.head(cls)


def _make_fake_samples(folder: Path, *, class_counts: dict[int, int], multi_source: bool = False) -> list[Sample]:
    samples = []
    img_dir = folder / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    for label, count in class_counts.items():
        wnid = f"n{label:08d}"
        for idx in range(count):
            src_idx = idx // 2 if multi_source else idx
            sid = f"src_{label}_{src_idx}"
            iid = f"{sid}__box_{idx % 2 if multi_source else 0:02d}"
            orig_p = img_dir / f"{iid}_orig.png"
            fg_p = img_dir / f"{iid}_fg.png"
            arr = np.full((32, 48, 3), (label * 40 + idx * 7) % 256, dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(orig_p)
            Image.fromarray(np.roll(arr, 1, axis=2), mode="RGB").save(fg_p)
            samples.append(
                Sample(
                    instance_id=iid,
                    source_id=sid,
                    source_split="train",
                    box_idx=idx % 2 if multi_source else 0,
                    wnid=wnid,
                    label=label,
                    partition="known_train",
                    original=orig_p,
                    foreground=fg_p,
                    annotation=orig_p,
                    difficulty="",
                    source_digest="0" * 64,
                    foreground_digest="1" * 64,
                    annotation_digest="2" * 64,
                )
            )
    return samples


class SupConConfigTests(unittest.TestCase):
    def test_profiles_and_template_fail_closed(self):
        profs = load_profiles(DEFAULT_PROFILES_PATH)
        self.assertEqual(set(profs.keys()), set(SUPCON_PROFILES))
        self.assertEqual(profs["VIT-E1"]["condition"], "original")
        self.assertEqual(profs["VIT-E4"]["condition"], "foreground")
        with self.assertRaises(ValueError):
            validate_recipe(DEFAULT_RECIPE_TEMPLATE)
        with self.assertRaises(PermissionError):
            require_training_authorization(profs["VIT-E1"], False)
        cfg = _sample_recipe()
        self.assertEqual(validate_recipe(cfg)["temperature"], 0.1)

    def test_candidate_augmentation_policy_guard(self):
        cfg = _sample_recipe()
        cfg["candidate_augmentations"]["enabled"] = True
        with self.assertRaises(ValueError):
            validate_recipe(cfg)
        cfg["augmentation_policy"] = "candidate_strong"
        cfg["candidate_augmentations"]["grayscale_probability"] = 0.2
        self.assertTrue(validate_recipe(cfg)["candidate_augmentations"]["enabled"])

    def test_cli_validate_config(self):
        _parser, args = parse_args(["validate-config"])
        out = dispatch(args)
        self.assertEqual(set(out["profiles"].keys()), set(SUPCON_PROFILES))


class SupConLossTests(unittest.TestCase):
    def test_matches_independent_numpy_reference(self):
        torch.manual_seed(123)
        z1 = F.normalize(torch.randn(8, 16, dtype=torch.float64), dim=-1)
        z2 = F.normalize(torch.randn(8, 16, dtype=torch.float64), dim=-1)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
        for tau in (0.07, 0.1, 0.5):
            with self.subTest(tau=tau):
                loss, diag = supcon_loss(z1, z2, labels, temperature=tau)
                ref = _reference_supcon_numpy(z1.numpy(), z2.numpy(), labels.numpy(), tau)
                self.assertTrue(
                    math.isclose(loss.item(), ref, rel_tol=1e-6, abs_tol=1e-6),
                    msg=f"SupCon FP32={loss.item()} vs NumPy FP64={ref}",
                )
                self.assertEqual(loss.dtype, torch.float32)
                self.assertEqual(diag["physical_views"], 16)
                self.assertEqual(diag["valid_anchors"], 16)
                self.assertEqual(diag["mean_positives_per_anchor"], 3.0)
                self.assertEqual(diag["mean_negatives_per_anchor"], 12.0)

    def test_self_excluded_and_gradients_flow_through_both_views(self):
        torch.manual_seed(7)
        raw1 = torch.randn(6, 12, requires_grad=True)
        raw2 = torch.randn(6, 12, requires_grad=True)
        z1 = F.normalize(raw1, dim=-1)
        z2 = F.normalize(raw2, dim=-1)
        labels = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
        loss, diag = supcon_loss(z1, z2, labels, temperature=0.1)
        self.assertEqual(diag["unused_mask_sanity"], 0)
        loss.backward()
        self.assertTrue(torch.isfinite(raw1.grad).all())
        self.assertTrue(torch.isfinite(raw2.grad).all())
        self.assertGreater(raw1.grad.abs().sum().item(), 0.0)
        self.assertGreater(raw2.grad.abs().sum().item(), 0.0)

    def test_validation_and_degenerate_batches_fail_closed(self):
        z1 = F.normalize(torch.randn(4, 8), dim=-1)
        z2 = F.normalize(torch.randn(4, 8), dim=-1)
        y = torch.tensor([0, 0, 1, 1], dtype=torch.long)

        for bad_tau in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                supcon_loss(z1, z2, y, temperature=bad_tau)

        # Single class (no negatives) must fail closed.
        with self.assertRaises(ValueError):
            supcon_loss(z1, z2, torch.zeros(4, dtype=torch.long), temperature=0.1)

        # Negative/unknown label must fail closed.
        with self.assertRaises(ValueError):
            supcon_loss(z1, z2, torch.tensor([0, -1, 1, 1], dtype=torch.long), temperature=0.1)

        # Nonfinite embeddings must fail closed.
        bad = z1.clone()
        bad[0, 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            supcon_loss(bad, z2, y, temperature=0.1)

        # Unnormalized embeddings must fail closed.
        with self.assertRaises(ValueError):
            supcon_loss(z1 * 2.0, z2, y, temperature=0.1)

    def test_fp32_reduction_under_cpu_bf16_autocast(self):
        torch.manual_seed(99)
        z1 = F.normalize(torch.randn(4, 16), dim=-1)
        z2 = F.normalize(torch.randn(4, 16), dim=-1)
        y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss_amp, _ = supcon_loss(z1.bfloat16(), z2.bfloat16(), y, temperature=0.1, norm_tolerance=0.05)
        self.assertEqual(loss_amp.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss_amp))


class SupConModelAndInitTests(unittest.TestCase):
    def test_projection_head_contract_and_l2_norm(self):
        head = ViTSupConProjectionHead(CLS_EMBED_DIM, 768, DEFAULT_PROJECTION_DIM)
        x = torch.randn(4, CLS_EMBED_DIM)
        z = head(x)
        self.assertEqual(z.shape, (4, 128))
        norms = z.norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones(4), atol=1e-5, rtol=1e-5)

    def test_vit_backbone_architecture_and_separate_outputs(self):
        # Construction + metadata check only (no heavy full-model training on CPU).
        with torch.random.fork_rng(devices=[]):
            model = build_stage1_model(projection_hidden_dim=768, projection_dim=128)
        self.assertEqual(model.embed_dim, 768)
        self.assertEqual(model.projection_dim, 128)
        self.assertEqual(len(model.encoder.blocks), 12)
        self.assertEqual(model.encoder.blocks[0].attn.num_heads, 12)
        self.assertEqual(model.encoder.blocks[0].mlp.fc1.out_features, 3072)
        self.assertIsInstance(model.encoder.head, nn.Identity)
        self.assertIsInstance(model.projection_head.fc1, nn.Linear)
        self.assertEqual(model.projection_head.fc1.out_features, 768)
        self.assertEqual(model.projection_head.fc2.out_features, 128)

    def test_paired_initialization_stage1_and_stage2_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "init_s1.pt"
            p2 = Path(tmp) / "init_cls.pt"
            _prov1, sha1 = create_initial_stage1(p1, trial=0, projection_hidden_dim=768, projection_dim=128)
            _prov2, sha2 = create_initial_classifier(p2, trial=0, known_classes=["n00000001", "n00000002", "n00000003"])
            m_a = build_stage1_model()
            m_b = build_stage1_model()
            restore_initial_stage1(m_a, p1, sha1, trial=0, verify_scratch=True)
            restore_initial_stage1(m_b, p1, sha1, trial=0, verify_scratch=True)
            self.assertEqual(state_dict_digest(m_a.state_dict()), state_dict_digest(m_b.state_dict()))
            h_a = nn.Linear(CLS_EMBED_DIM, 3)
            h_b = nn.Linear(CLS_EMBED_DIM, 3)
            restore_initial_classifier(h_a, p2, sha2, trial=0, known_classes=["n00000001", "n00000002", "n00000003"], verify_scratch=True)
            restore_initial_classifier(h_b, p2, sha2, trial=0, known_classes=["n00000001", "n00000002", "n00000003"], verify_scratch=True)
            self.assertEqual(state_dict_digest(h_a.state_dict()), state_dict_digest(h_b.state_dict()))


class SupConDataAndSamplerTests(unittest.TestCase):
    def test_two_view_independent_deterministic_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples = _make_fake_samples(Path(tmp), class_counts={0: 4, 1: 4})
            cfg = _sample_recipe()
            ds_a = SupConTwoViewDataset(samples, {"known_train"}, "original", cfg, run="vit_supcon:scratch:trial-0")
            ds_b = SupConTwoViewDataset(samples, {"known_train"}, "original", cfg, run="vit_supcon:scratch:trial-0")
            item_a = ds_a[0]
            item_b = ds_b[0]
            torch.testing.assert_close(item_a["view1"], item_b["view1"], rtol=0, atol=0)
            torch.testing.assert_close(item_a["view2"], item_b["view2"], rtol=0, atol=0)
            self.assertEqual(item_a["view1"].shape, (3, 224, 224))
            self.assertEqual(item_a["view2"].shape, (3, 224, 224))

    def test_class_balanced_sampler_matched_schedule_and_distinct_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples = _make_fake_samples(Path(tmp), class_counts={0: 8, 1: 8, 2: 8, 3: 8}, multi_source=True)
            batches_1, tel_1 = build_class_balanced_batches(
                samples, classes_per_batch=4, samples_per_class=2, run="pair-0", epoch=1, prefer_distinct_sources=True
            )
            batches_2, tel_2 = build_class_balanced_batches(
                samples, classes_per_batch=4, samples_per_class=2, run="pair-0", epoch=1, prefer_distinct_sources=True
            )
            self.assertEqual(batches_1, batches_2)
            self.assertEqual(tel_1["plan_sha256"], tel_2["plan_sha256"])
            self.assertEqual(tel_1["distinct_classes_per_batch"]["min"], 4)
            self.assertEqual(tel_1["positives_per_anchor"]["min"], 3)
            self.assertEqual(tel_1["negatives_per_anchor"]["min"], 12)
            self.assertEqual(tel_1["total_repeated_source_exposures"], 0)
            self.assertEqual(tel_1["total_sample_exposures"], 32)

    def test_rare_class_policy_fails_closed_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples = _make_fake_samples(Path(tmp), class_counts={0: 4, 1: 1})
            with self.assertRaises(ValueError):
                build_class_balanced_batches(
                    samples, classes_per_batch=2, samples_per_class=2, run="pair-0", epoch=1,
                    rare_class_policy="report_and_fail",
                )
            batches, tel = build_class_balanced_batches(
                samples, classes_per_batch=2, samples_per_class=2, run="pair-0", epoch=1,
                rare_class_policy="allow_partial_no_oversample",
            )
            self.assertGreaterEqual(len(batches), 1)
            self.assertEqual(tel["rare_class_shortfalls"], {"1": 1})
            self.assertEqual(tel["max_exposures_per_instance"], 1)


class SupConEngineAndRecoveryTests(unittest.TestCase):
    def test_stage1_stage2_end_to_end_and_resume_parity(self):
        device = torch.device("cpu")
        cfg = _sample_recipe(classes_per_batch=2, samples_per_class=2)
        cfg["embedding_dim"] = 8
        cfg["projection_hidden_dim"] = 8
        cfg["projection_dim"] = 4

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = _make_fake_samples(root, class_counts={0: 4, 1: 4})
            ds = SupConTwoViewDataset(samples, {"known_train"}, "original", cfg, run="vit_supcon:scratch:trial-0", size=(16, 16))
            from dataclasses import replace
            validation_rows = _make_fake_samples(root / "validation", class_counts={0: 2, 1: 2})
            validation_rows = [replace(row, partition="known_validation", source_id="val_" + row.source_id,
                                       instance_id="val_" + row.instance_id) for row in validation_rows]
            val_s1 = SupConTwoViewDataset(validation_rows, {"known_validation"}, "foreground", cfg,
                                           run="vit_supcon:scratch:trial-0", size=(16, 16))
            run_s1 = {"paired_run": "vit_supcon:scratch:trial-0", "stage": "stage1_supcon", "recipe": cfg}

            torch.manual_seed(42)
            base_enc = TinyBackbone(embed_dim=8)
            base_proj = ViTSupConProjectionHead(8, 8, 4)
            model_full = ViTSupConEncoder(deepcopy(base_enc), deepcopy(base_proj))
            model_int = ViTSupConEncoder(deepcopy(base_enc), deepcopy(base_proj))
            model_res = ViTSupConEncoder(deepcopy(base_enc), deepcopy(base_proj))

            hist_full = fit_stage1(model_full, ds, cfg, device, run_s1, root / "s1_full", validation_dataset=val_s1)
            guard = unittest.mock.Mock(side_effect=[None, InterruptedError("pause")])
            with self.assertRaises(InterruptedError):
                fit_stage1(model_int, ds, cfg, device, run_s1, root / "s1_int", validation_dataset=val_s1, check_resources=guard)
            hist_res = fit_stage1(model_res, ds, cfg, device, run_s1, root / "s1_int", validation_dataset=val_s1, resume=True)

            self.assertEqual([r["loss"] for r in hist_full], [r["loss"] for r in hist_res])
            self.assertEqual(hist_res[-1]["accumulation_expands_similarity_matrix"], False)
            self.assertEqual(
                state_dict_digest(model_full.state_dict()),
                state_dict_digest(model_res.state_dict()),
            )
            _ckpt_p, s1_sha, s1_state = verify_stage1_artifact(root / "s1_int", run_s1, require_complete=True)

            # Reject incomplete Stage 1 artifact.
            with self.assertRaises(ValueError):
                verify_stage1_artifact(root / "s1_int", {**run_s1, "recipe": {**cfg, "stage1": {**cfg["stage1"], "epochs": 3}}}, require_complete=True)

            # Stage 2 frozen linear probe with K = 2 classes.
            enc2 = TinyBackbone(embed_dim=8)
            enc2.load_state_dict(s1_state["encoder"], strict=True)
            enc_sha_before = state_dict_digest(enc2.state_dict())
            probe = ViTLinearProbe(enc2, num_classes=2)
            head_sha_before = state_dict_digest(probe.head.state_dict())

            class TinyClsDS(torch.utils.data.Dataset):
                def __init__(self, part: str):
                    self.items = [
                        {"image": torch.randn(3, 16, 16), "label": i % 2, "partition": part}
                        for i in range(4)
                    ]

                def __len__(self):
                    return len(self.items)

                def __getitem__(self, idx):
                    return self.items[idx]

            torch.manual_seed(11)
            train_ds = TinyClsDS("known_train")
            val_ds = TinyClsDS("known_validation")
            run_s2 = {"paired_run": "vit_supcon:scratch:trial-0", "stage": "stage2_linear_probe", "recipe": cfg}
            parent = {"checkpoint_sha256": s1_sha, "encoder_tensor_sha256": enc_sha_before}
            hist_s2 = fit_stage2(probe, train_ds, val_ds, cfg, device, run_s2, parent, root / "s2")
            self.assertEqual(len(hist_s2), 2)
            self.assertTrue(all(r["encoder_frozen_verified"] for r in hist_s2))
            verify_encoder_frozen(probe, enc_sha_before)
            self.assertEqual(state_dict_digest(probe.encoder.state_dict()), enc_sha_before)
            self.assertNotEqual(state_dict_digest(probe.head.state_dict()), head_sha_before)

            # Verify Stage 2 forward_with_features returns (logits[B, K], cls[B, D]) with no projection head.
            logits, cls_feats = probe.forward_with_features(torch.randn(3, 3, 16, 16))
            self.assertEqual(logits.shape, (3, 2))
            self.assertEqual(cls_feats.shape, (3, 8))
            self.assertFalse(hasattr(probe, "projection_head"))

            # Verify shared OSR/COSTARR adapter extracts linear probe head weights and matches raw logits.
            from osr.adapters import check_logits, classifier_parameters

            params = classifier_parameters(probe, "vit_base_patch16_224")
            self.assertEqual(params["weight"].shape, (2, 8))
            self.assertEqual(params["bias"].shape, (2,))
            max_err = check_logits(
                cls_feats.detach().double().numpy(),
                logits.detach().double().numpy(),
                params,
                atol=1e-5,
                rtol=1e-5,
            )
            self.assertLess(max_err, 1e-5)

    def test_diagnostics_helpers(self):
        feats = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
        labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        stats = cosine_similarity_statistics(feats, labels)
        self.assertGreater(stats["intra_class_cosine"]["mean"], stats["inter_class_cosine"]["mean"])
        self.assertGreater(stats["mean_cosine_margin"], 0.0)
        summary = summarize_contrastive_history(
            [{"loss": 2.0}, {"loss": 1.2, "mean_positive_cosine": 0.8, "mean_negative_cosine": -0.1,
                                "physical_contrastive_batch_size": 32, "physical_contrastive_views": 64,
                                "effective_optimizer_batch_size": 64}]
        )
        self.assertFalse(summary["accumulation_expands_similarity_matrix"])


if __name__ == "__main__":
    unittest.main()
