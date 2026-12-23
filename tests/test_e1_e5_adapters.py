"""Focused CPU-only verification for the 15 E2/E3/E5 adapters, rectangular support, and orchestrators.

Verifies all 10 criteria from the adapter completion task without running synthetic
model training or touching live GPU / extraction resources.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for entry in (str(SCRIPTS), str(SRC)):
    if entry in sys.path:
        sys.path.remove(entry)
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))

from convnextv2.config import PENDING_ADAPTER_PROFILES as CNX_PENDING, load_config as load_cnx_config
from convnextv2.fcmae import weighted_reconstruction_terms
from dinov3.config import PENDING_ADAPTER_PROFILES as DINO_PENDING, load_config as load_dino_config
from dinov3.data import DynamicMultiCrop
from evaluate_study import build_common_evaluation_plan
from experiments.adapters import (
    ARCHITECTURE_ALIGNMENT,
    SharedDynamicDataset,
    render_architecture_view,
    validate_architecture_buckets,
    verify_e3_e4_e5_alignment,
)
from experiments.atlas import build_atlases
from experiments.dynamic import Augmentation
from experiments.noise import ClassNoiseConfig, ClassNoiseGenerator
from experiments.study_registry import (
    ARCHITECTURES,
    CONDITIONS,
    REGISTRY_PATH,
    export_registry,
    load_registry,
    plan_study,
    validate_registry,
)
from hiera_mae.config import PENDING_ADAPTER_PROFILES as HIERA_PENDING
from hiera_mae.masking import compute_padding_aware_mae_loss, generate_mask_unit_mask
from hiera_mae.model import build_hiera_mae, transfer_encoder_to_classifier
from models.dinov3 import build_dinov3
from models.hiera import build_hiera_base_224
from models.siglip2 import build_siglip2
from osr.config import METHODS as OSR_METHODS
from run_study import (
    _execute_experiment,
    build_experiment_stage_plan,
    experiment_root_dir,
    preflight_selection,
    validate_all_pipelines,
)
from siglip2.config import PENDING_ADAPTER_PROFILES as SIGLIP_PENDING
from standard_vit.data import Sample
from storage import pack_mask
from vit_supcon.config import PENDING_ADAPTER_PROFILES as VIT_PENDING
from vit_supcon.data import ClassBalancedBucketBatchSampler
from vit_supcon.model import build_stage1_model


def _make_sample_and_geometry(root: Path, *, genuine_black_fg: bool = True):
    """Create one tiny synthetic native tight-rect instance + frozen bucket bank + noise atlas."""
    rng = np.random.default_rng(7)
    orig_h, orig_w = 160, 200
    y0, x0, ch, cw = 20, 30, 120, 140
    source = rng.integers(30, 220, size=(orig_h, orig_w, 3), dtype=np.uint8)
    mask = np.zeros((ch, cw), dtype=bool)
    mask[20:100, 20:120] = True
    if genuine_black_fg:
        # Deliberate [0, 0, 0] foreground pixels to confirm mask membership (never RGB==0) controls noise.
        mask_patch = source[y0:y0 + ch, x0:x0 + cw]
        mask_patch[40:60, 40:60] = 0
        source[y0:y0 + ch, x0:x0 + cw] = mask_patch
    fg_rgb = np.where(mask[..., None], source[y0:y0 + ch, x0:x0 + cw], np.uint8(0))

    orig_path = root / "orig.png"
    fg_path = root / "fg.png"
    Image.fromarray(source).save(orig_path)
    Image.fromarray(fg_rgb).save(fg_path)

    pm = pack_mask(mask)
    packed = pm["mask_packed"]
    bit_order = pm["mask_bit_order"]
    ver = pm["mask_encoding_version"]
    packed_sha = pm["mask_packed_sha256"]
    fg_count = pm["foreground_pixel_count"]
    manifest = root / "metadata.parquet"
    tbl = pa.table({
        "instance_id": ["s1__box_00"],
        "source_image_id": ["s1"],
        "source_split": ["train"],
        "box_idx": [0],
        "wnid": ["n02085620"],
        "orig_height": [orig_h],
        "orig_width": [orig_w],
        "crop_x0": [x0],
        "crop_y0": [y0],
        "crop_x1": [x0 + cw],
        "crop_y1": [y0 + ch],
        "crop_h": [ch],
        "crop_w": [cw],
        "storage_layout": ["native_tight_rect_v1"],
        "stored_height": [ch],
        "stored_width": [cw],
        "mask_packed": [packed],
        "mask_height": [ch],
        "mask_width": [cw],
        "mask_bit_order": [bit_order],
        "mask_encoding_version": [ver],
        "mask_packed_sha256": [packed_sha],
        "foreground_pixel_count": [fg_count],
        "canvas_size": pa.array([None], type=pa.int64()),
        "pad_top": pa.array([None], type=pa.int64()),
        "pad_bottom": pa.array([None], type=pa.int64()),
        "pad_left": pa.array([None], type=pa.int64()),
        "pad_right": pa.array([None], type=pa.int64()),
        "dx": pa.array([None], type=pa.int64()),
        "dy": pa.array([None], type=pa.int64()),
    })
    pq.write_table(tbl, manifest)

    bank = {
        "buckets": [[192, 256], [256, 192]],
        "governance": {"frozen": True},
    }
    bank_path = root / "bank.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")

    wnids = ["n02085620", "n02085782"]
    class_map = root / "class_mapping.json"
    class_map.write_text(json.dumps({"n02085620": "chihuahua", "n02085782": "spaniel"}), encoding="utf-8")
    atlas_manifest = build_atlases(
        root / "atlas",
        bank_path,
        bank,
        class_map,
        wnids[:1],
        expected_count=2,
    )
    from experiments.atlas import Atlas

    atlas = Atlas(atlas_manifest, bank_path, bank, wnids[:1], wnids, expected_count=2)
    sample = Sample(
        instance_id="s1__box_00",
        source_id="s1",
        source_split="train",
        box_idx=0,
        wnid="n02085620",
        label=0,
        partition="known_train",
        original=orig_path,
        foreground=fg_path,
        annotation=root / "ann.xml",
        difficulty="",
        source_digest="",
        foreground_digest="",
        annotation_digest="",
    )
    geometry = {
        "s1__box_00": {
            "orig_height": orig_h,
            "orig_width": orig_w,
            "crop_x0": x0,
            "crop_y0": y0,
            "crop_x1": x0 + cw,
            "crop_y1": y0 + ch,
            "crop_h": ch,
            "crop_w": cw,
        }
    }
    return sample, source, fg_rgb, mask, geometry, manifest, bank, atlas


class E1E5AdapterTests(unittest.TestCase):
    def test_01_all_30_experiments_and_adapters_registered_no_pending(self):
        self.assertEqual(VIT_PENDING, frozenset())
        self.assertEqual(HIERA_PENDING, frozenset())
        self.assertEqual(DINO_PENDING, frozenset())
        self.assertEqual(CNX_PENDING, frozenset())
        self.assertEqual(SIGLIP_PENDING, frozenset())

        reg = load_registry(REGISTRY_PATH)
        self.assertEqual(reg, export_registry())
        check = validate_registry(reg)
        self.assertEqual(check["total_primary_runs"], 30)
        self.assertEqual(check["pending_e1_e5_adapter_experiments"], [])
        self.assertEqual(set(check["fully_e1_e5_ready_architectures"]), set(ARCHITECTURES))

        val = validate_all_pipelines()
        self.assertTrue(val["valid"])
        plan = plan_study(repeat=1)
        self.assertEqual(plan["planned_runs"], 30)
        for entry in plan["runs"]:
            self.assertEqual(entry["preprocessing_status"], "implemented_ready_pending_production_data")
            self.assertEqual(entry["gpu_verification_status"], "pending")
            self.assertTrue(entry["preprocessing_adapter"])

    def test_02_alignment_validation_and_e1_distinct_from_e2(self):
        for arch, spec in ARCHITECTURE_ALIGNMENT.items():
            validate_architecture_buckets(arch, [[256, 192], [192, 256]])
            if spec["stride"] > 1:
                with self.assertRaises(ValueError):
                    validate_architecture_buckets(arch, [[200, 256]])
        with self.assertRaises(ValueError):
            validate_architecture_buckets("convnextv2", [[32, 64]])
        with self.assertRaises(ValueError):
            validate_architecture_buckets("hiera", [[32, 32]])

        with TemporaryDirectory() as tmp:
            sample, source, fg_rgb, mask, geometry, _manifest, _bank, _atlas = _make_sample_and_geometry(Path(tmp))
            e1 = render_architecture_view("E1", (224, 224), arch_key="vit", source=source, draw=Augmentation())
            e2 = render_architecture_view("E2", (192, 256), arch_key="vit", source=source, draw=Augmentation())
            self.assertEqual(e1.rgb_uint8.shape, (224, 224, 3))
            self.assertEqual(e2.rgb_uint8.shape, (192, 256, 3))
            self.assertTrue(e1.metadata["distinct_from_e2"])
            self.assertEqual(e1.metadata["e1_mode"], "letterbox_224")
            e1_r = render_architecture_view("E1", (224, 224), arch_key="resnet50", source=source, draw=Augmentation())
            self.assertEqual(e1_r.metadata["e1_mode"], "conventional_crop")
            # Avoid unused-variable noise.
            self.assertEqual(fg_rgb.shape[:2], mask.shape)
            self.assertIn(sample.instance_id, geometry)

    def test_03_rectangular_forward_shapes_all_five_architectures(self):
        # 1) ViT-B/16 dynamic_img_size=True + ClassBalancedBucketBatchSampler.
        vit_s1 = build_stage1_model(projection_hidden_dim=768, projection_dim=128, dynamic_img_size=True).eval()
        self.assertEqual(tuple(vit_s1.encoder.pos_embed.shape), (1, 197, 768))
        with torch.inference_mode():
            out_vit = vit_s1(torch.randn(2, 3, 192, 256))
        self.assertEqual(tuple(out_vit["cls_features"].shape), (2, 768))
        self.assertEqual(tuple(out_vit["projection"].shape), (2, 128))

        rows = [
            Sample(
                instance_id=f"i{k}", source_id=f"s{k}", source_split="train", box_idx=0,
                wnid=f"n{k % 2}", label=k % 2, partition="known_train",
                original=Path("a"), foreground=Path("b"), annotation=Path("c"),
                difficulty="", source_digest="", foreground_digest="", annotation_digest="",
            )
            for k in range(8)
        ]
        buckets = [(192, 256)] * 4 + [(256, 192)] * 4
        sampler = ClassBalancedBucketBatchSampler(rows, buckets, classes_per_batch=2, samples_per_class=2, run="r1")
        tel = sampler.last_telemetry
        self.assertTrue(tel["homogeneous_buckets_verified"])
        self.assertFalse(tel["accumulation_expands_similarity_matrix"])
        self.assertEqual(tel["dropped_sample_count"], 0)
        self.assertEqual(tel["total_sample_exposures"], 8)
        # Single-class bucket fails closed under report_and_fail.
        with self.assertRaisesRegex(ValueError, "only 1 known class"):
            ClassBalancedBucketBatchSampler(
                [
                    Sample(
                        instance_id=f"i{k}", source_id=f"s{k}", source_split="train", box_idx=0,
                        wnid="n0", label=0, partition="known_train",
                        original=Path("a"), foreground=Path("b"), annotation=Path("c"),
                        difficulty="", source_digest="", foreground_digest="", annotation_digest="",
                    )
                    for k in range(2)
                ],
                [(192, 256), (192, 256)], classes_per_batch=2, samples_per_class=1, run="r1",
            )

        # 2) Hiera-Base exact 224x224 parity + rectangular sparse MAE + 1:1 encoder transfer.
        h_stock = build_hiera_base_224(4, allow_rectangular=False).eval()
        h_rect = build_hiera_base_224(4, allow_rectangular=True).eval()
        h_rect.load_state_dict(h_stock.state_dict(), strict=True)
        x224 = torch.randn(1, 3, 224, 224)
        with torch.inference_mode():
            self.assertTrue(torch.allclose(h_stock(x224), h_rect(x224), atol=0.0))
            logits_r, feat_r = h_rect.forward_with_features(torch.randn(1, 3, 192, 256))
            self.assertEqual((tuple(logits_r.shape), tuple(feat_r.shape)), ((1, 4), (1, 768)))
        mae = build_hiera_mae(q_pool=3, decoder_embed_dim=64, decoder_depth=1, decoder_num_heads=4).eval()
        for hw in ((192, 256), (256, 192)):
            num_units = (hw[0] // 32) * (hw[1] // 32)
            km = torch.stack([
                generate_mask_unit_mask(num_units=num_units, mask_ratio=0.60, source_id="s1", instance_id="i1", run="r", epoch=1)
            ])
            imgs = torch.randn(1, 3, *hw)
            valid = torch.ones((1, *hw), dtype=torch.bool)
            with torch.inference_mode():
                out_m = mae(imgs, km)
                loss, diag = compute_padding_aware_mae_loss(
                    imgs, out_m["pred"], out_m["pred_keep_mask"], valid, pred_stride=32, normalize_targets=True
                )
            self.assertEqual(tuple(out_m["pred"].shape[1:]), (num_units, 3072))
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(diag["eligible_hidden_units"], 0)
        clf_t, rep_t = transfer_encoder_to_classifier(
            mae.encoder_state_dict(), 4,
            encoder_norm_state={"encoder_norm.weight": mae.encoder_norm.weight.detach().cpu(),
                                "encoder_norm.bias": mae.encoder_norm.bias.detach().cpu()},
            transfer_encoder_norm=True, head_seed=42, allow_rectangular=True,
        )
        self.assertEqual(rep_t.get("missing_keys", []), [])
        self.assertEqual(rep_t.get("unexpected_keys", []), [])
        with torch.inference_mode():
            self.assertEqual(tuple(clf_t(torch.randn(1, 3, 192, 256)).shape), (1, 4))

        # 3) DINOv3 axial RoPE rectangular forward + DynamicMultiCrop.
        dino_cfg = load_dino_config(ROOT / "configs" / "dinov3.json")
        dino = build_dinov3(**dino_cfg["model"]).eval()
        with torch.inference_mode():
            out_d = dino.forward_features(torch.randn(1, 3, 192, 256))
        self.assertEqual(tuple(out_d.global_embedding.shape), (1, 768))
        self.assertEqual(tuple(out_d.grid), (12, 16))
        mc = DynamicMultiCrop(dino_cfg["crops"], anchor_size=dino_cfg["gram"]["crop_size"])
        rgb = np.full((192, 256, 3), 120, dtype=np.uint8)
        rgb[60:80, 60:80] = 0  # genuine black foreground patch
        val_m = np.ones((192, 256), dtype=bool)
        fg_m = np.zeros((192, 256), dtype=bool)
        fg_m[40:150, 50:200] = True
        noise = np.full((192, 256, 3), 255, dtype=np.uint8)
        d_e4 = mc(rgb, val_m, fg_m, 99)
        d_e5 = mc(rgb, val_m, fg_m, 99, bg_noise=noise, fg_only_rgb=rgb)
        self.assertEqual(tuple(d_e4["global"].shape[-2:]), (192, 256))
        self.assertEqual(d_e4["local"].shape[-1] % 16, 0)
        self.assertEqual(d_e4["local"].shape[-2] % 16, 0)
        self.assertEqual(d_e4["anchor"].shape[-1] % 16, 0)
        self.assertEqual(d_e4["anchor"].shape[-2] % 16, 0)
        self.assertFalse(torch.equal(d_e4["global"], d_e5["global"]))
        # Re-check exact fg pixel equality on the unflipped global view check via identical mask:
        # Compare normalized pixels using the flipped/unflipped mask isn't returned, so call with flip_prob=0.
        mc_noflip = DynamicMultiCrop({**dino_cfg["crops"], "flip_probability": 0.0, "jitter_probability": 0.0,
                                      "grayscale_probability": 0.0, "global_blur_probability": [0.0, 0.0],
                                      "solarize_probability": 0.0})
        nf4 = mc_noflip(rgb, val_m, fg_m, 123)
        nf5 = mc_noflip(rgb, val_m, fg_m, 123, bg_noise=noise, fg_only_rgb=rgb)
        mt = torch.from_numpy(fg_m)
        self.assertTrue(torch.equal(nf4["global"][0, :, mt], nf5["global"][0, :, mt]))
        self.assertTrue(torch.equal(nf4["global"][0, :, 70, 70], nf5["global"][0, :, 70, 70]))

        # 4) ConvNeXt V2 stride-32 FG-FCMAE with 3 separate aligned masks.
        cnx_cfg = load_cnx_config(ROOT / "configs" / "convnextv2.json")
        self.assertEqual(cnx_cfg["fcmae"]["reconstruction_loss"], "foreground_weighted")
        self.assertEqual(cnx_cfg["fcmae"]["background_weight"], 0.0)
        self.assertEqual(cnx_cfg["fcmae"]["target_normalization"], "foreground")
        from convnextv2.trainer import build_model as build_cnx_model

        cnx = build_cnx_model(cnx_cfg, 4, "pretrain").eval()
        imgs_c = torch.randn(1, 3, 192, 256)
        valid_c = torch.ones((1, 1, 192, 256), dtype=torch.bool)
        fg_c = torch.zeros((1, 1, 192, 256), dtype=torch.bool)
        fg_c[:, :, 32:160, 32:224] = True
        hidden_c = torch.zeros((1, 192 // 32, 256 // 32), dtype=torch.bool)
        hidden_c[:, 2:4, 2:5] = True
        with torch.inference_mode():
            pred_c, used_h = cnx(imgs_c, hidden=hidden_c, valid=valid_c)
            num_c, den_c = weighted_reconstruction_terms(
                imgs_c, pred_c, used_h, valid_c, fg_c, True,
                background_weight=0.0, target_normalization="foreground",
            )
        self.assertTrue(torch.isfinite(num_c))
        self.assertGreater(float(den_c), 0.0)
        del cnx

        # 5) SigLIP 2 tiny VisionModel rectangular interpolate_pos_encoding vs strict-224 default.
        from transformers import SiglipVisionConfig, SiglipVisionModel

        v_cfg = SiglipVisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
            image_size=224, patch_size=16,
        )
        vis = SiglipVisionModel(v_cfg).eval()
        txt = torch.nn.functional.normalize(torch.randn(3, 32), dim=-1)
        sig_strict = build_siglip2(3, vision=vis, text_embeddings=txt, logit_scale=torch.tensor(0.0), logit_bias=torch.tensor(0.0), allow_rectangular=False)
        sig_rect = build_siglip2(3, vision=vis, text_embeddings=txt, logit_scale=torch.tensor(0.0), logit_bias=torch.tensor(0.0), allow_rectangular=True)
        with self.assertRaises(ValueError):
            sig_strict(torch.randn(1, 3, 192, 256))
        with torch.inference_mode():
            l_sig, f_sig = sig_rect.forward_with_features(torch.randn(1, 3, 192, 256))
        self.assertEqual((tuple(l_sig.shape), tuple(f_sig.shape)), ((1, 3), (1, 32)))

    def test_04_05_06_07_e3_e4_e5_parity_black_fg_and_no_eval_leakage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample, source, fg_rgb, mask, geometry, manifest, bank, atlas = _make_sample_and_geometry(root, genuine_black_fg=True)
            rec = {**geometry["s1__box_00"], "storage_layout": "native_tight_rect_v1", "crop_height": 120, "crop_width": 140}
            draw = Augmentation(flip=True, jitter=(("brightness", 1.1),), grayscale=False)

            e3 = render_architecture_view("E3", (192, 256), arch_key="vit", source=source, foreground=fg_rgb, mask=mask, record=rec, draw=draw)
            e4 = render_architecture_view("E4", (192, 256), arch_key="vit", foreground=fg_rgb, mask=mask, record=rec, draw=draw)
            e5 = render_architecture_view(
                "E5", (192, 256), arch_key="vit", foreground=fg_rgb, mask=mask, record=rec, draw=draw,
                noise=atlas, known_training_wnid="n02085620",
            )
            aligned = verify_e3_e4_e5_alignment(e3, e4, e5)
            self.assertTrue(aligned["aligned"])
            self.assertTrue(np.array_equal(e4.rgb_uint8[e4.mask], e5.rgb_uint8[e5.mask]))

            # Genuine black [0,0,0] foreground pixels must remain [0,0,0] under both E4 and E5 (never replaced by noise).
            black_fg = e4.mask & np.all(e4.rgb_uint8 == 0, axis=-1)
            self.assertGreater(int(black_fg.sum()), 0)
            self.assertTrue(np.all(e5.rgb_uint8[black_fg] == 0))

            # E5 background strictly follows explicit mask membership (~e5.mask).
            self.assertTrue(np.any(e5.rgb_uint8[~e5.mask] != 0))

            # SharedDynamicDataset forbids E5 during evaluation (zero eval-label leakage).
            with self.assertRaisesRegex(ValueError, "strictly forbidden during evaluation"):
                SharedDynamicDataset(
                    [sample], {"known_train"}, "E5", manifest, geometry, bank,
                    arch_key="vit", mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                    training=False, atlas=atlas, known=("n02085620",),
                )

    def test_08_shared_seed_and_init_group_across_e1_to_e5(self):
        plan = plan_study(repeat=1)
        for arch_key in ARCHITECTURES:
            entries = [e for e in plan["runs"] if e["architecture"] == arch_key]
            self.assertEqual(len(entries), 5)
            self.assertEqual(len({e["seed_policy"]["derived_global_seed"] for e in entries}), 1)
            self.assertEqual(len({e["shared_initialization_group"] for e in entries}), 1)
            self.assertEqual({e["master_seed"] for e in entries}, {42})
            self.assertEqual({tuple(e["seed_policy"]["reserved_additional_repeat_seeds"]) for e in entries}, {(43, 44)})

    def test_09_orchestrator_stage_plans_preflight_and_post_verification(self):
        plan = plan_study(repeat=1)
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs"
            for entry in plan["runs"]:
                sp = build_experiment_stage_plan(entry, run_dir=run_dir)
                if entry["architecture"] in {"vit", "hiera"}:
                    init_cmd = sp["stage_commands"][0]["command"]
                    self.assertNotIn("--bucket-bank", init_cmd)
                    self.assertNotIn("--noise-atlas", init_cmd)
                if entry["architecture"] == "resnet50":
                    self.assertIn(str(run_dir / "resnet50"), sp["stage_commands"][0]["command"])
                self.assertTrue(str(experiment_root_dir(entry, run_dir)).startswith(str(run_dir)))

            # Preflight fails closed when prerequisites are missing (including E4 bucket bank).
            bad_args = SimpleNamespace(
                run_dir=run_dir, data=None, receipt=None, approval_map=None,
                bucket_bank=None, noise_atlas=None, resource_report=None, annotation_policy=None, cache_dir=None,
            )
            pf = preflight_selection(bad_args, plan["runs"])
            self.assertFalse(pf["passed"])
            self.assertTrue(any("VIT-E4: missing --bucket-bank" in b for b in pf["blockers"]))
            self.assertTrue(any("VIT-E5: missing --noise-atlas" in b for b in pf["blockers"]))

            # Mocked _execute_experiment MUST refuse completion if checkpoint post-verification fails even on exit 0.
            dino_entry = next(e for e in plan["runs"] if e["experiment_id"] == "DINOV3-E2")
            exec_args = SimpleNamespace(
                run_dir=run_dir, config=None, data=Path("d.json"), receipt=Path("r.json"),
                bucket_bank=Path("b.json"), noise_atlas=None, resource_report=None, annotation_policy=None,
                approval_map=None, cache_dir=None, class_split=None, class_mapping=None, device="cpu", repeat=1,
            )
            with patch("run_study._run_subprocess", return_value=0.01):
                with self.assertRaisesRegex(RuntimeError, "final checkpoint failed verification"):
                    _execute_experiment(exec_args, dino_entry)

    def test_10_common_evaluation_plan_has_exactly_60_primary_cells(self):
        ev = build_common_evaluation_plan(repeat=1)
        self.assertEqual(ev["architecture_count"], 6)
        self.assertEqual(ev["checkpoint_count"], 30)
        self.assertEqual(ev["primary_combinations"], 60)
        self.assertEqual(ev["expected_primary_combinations"], 60)
        self.assertEqual(len(ev["primary_evaluations"]), 60)
        self.assertEqual(len(ev["feature_exports"]), 30 * 6)
        self.assertEqual(len(ev["osr_detector_pipeline"]), 30 * len(OSR_METHODS))
        self.assertTrue(ev["reuses_existing_checkpoints"])
        self.assertFalse(ev["trains_separate_backbones_for_detectors"])
        self.assertIn("SIGLIP2-PRETRAINED", ev["inference_only_references"])
        self.assertFalse(ev["inference_only_counted_in_60"])
        for diag in ev["diagnostics"]:
            self.assertTrue(diag["oracle_requires_explicit_gate"])
            self.assertTrue(diag["oracle_excluded_from_primary"])
            self.assertEqual(diag["oracle_mode_id"], "DIAGNOSTIC_ORACLE_KNOWN_NOISE")


if __name__ == "__main__":
    unittest.main()
