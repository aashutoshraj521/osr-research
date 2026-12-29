"""Comprehensive tests for E1-E5 preprocessing, class noise, resampling, diagnostics, and exposure."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ablation import fit  # noqa: E402
from experiments import conditions, diagnostics, exposure, noise, resampling  # noqa: E402
from storage import decode, load_instance_rgb_and_mask  # noqa: E402
from vision import seed as vision_seed  # noqa: E402


def _synthetic_wnids(n: int = 1000) -> list[str]:
    return [f"n{10000000 + i:08d}" for i in range(n)]


def _make_centred_square_record(
    source_rgb: np.ndarray,
    native_mask: np.ndarray,
    *,
    wnid: str = "n01440764",
    instance_id: str = "src001__box_00",
    source_image_id: str = "src001",
    source_split: str = "train",
) -> tuple[np.ndarray, np.ndarray, dict]:
    ys, xs = np.where(native_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    ch, cw = y1 - y0, x1 - x0
    s = max(ch, cw)
    pad_top = (s - ch) // 2
    pad_bottom = s - ch - pad_top
    pad_left = (s - cw) // 2
    pad_right = s - cw - pad_left

    rect_rgb = source_rgb[y0:y1, x0:x1].copy()
    rect_mask = native_mask[y0:y1, x0:x1].copy()
    rect_rgb[~rect_mask] = 0

    canvas_rgb = np.zeros((s, s, 3), dtype=np.uint8)
    canvas_mask = np.zeros((s, s), dtype=bool)
    canvas_rgb[pad_top : pad_top + ch, pad_left : pad_left + cw] = rect_rgb
    canvas_mask[pad_top : pad_top + ch, pad_left : pad_left + cw] = rect_mask

    record = {
        "instance_id": instance_id,
        "source_image_id": source_image_id,
        "source_split": source_split,
        "wnid": wnid,
        "crop_bbox_xyxy": [x0, y0, x1, y1],
        "crop_x0": x0,
        "crop_y0": y0,
        "crop_w": cw,
        "crop_h": ch,
        "canvas_size": s,
        "pad_top": pad_top,
        "pad_bottom": pad_bottom,
        "pad_left": pad_left,
        "pad_right": pad_right,
        "corrected_bbox_xyxy": [x0, y0, x1, y1],
    }
    return canvas_rgb, canvas_mask, record


class NoiseTests(unittest.TestCase):
    def test_1000_wnid_uniqueness_and_seed_v1_parity(self):
        devkit_meta = Path("C:/OSR-Training/acquisition/devkit/data/meta.mat")
        source = devkit_meta if devkit_meta.is_file() else _synthetic_wnids(1000)
        wnids = noise.load_canonical_wnids(source, expected_count=1000)
        self.assertEqual(len(wnids), 1000)

        gen = noise.ClassNoiseGenerator(wnids)
        manifest = gen.build_manifest(reference_shape=(64, 64), strict=True)
        self.assertTrue(manifest["duplicate_check_passed"])
        self.assertEqual(manifest["seed_collision_count"], 0)
        self.assertEqual(manifest["pattern_collision_count"], 0)
        self.assertEqual(manifest["canonical_class_count"], 1000)
        self.assertEqual(manifest["active_known_count"], 1000)
        self.assertEqual(manifest["review_status"], "PENDING_RESEARCH_REVIEW")

        # Verify exact parity with vision.seed convention
        w0 = wnids[0]
        expected_seed = vision_seed(
            f"e5_class_noise:{noise.DEFAULT_ALGORITHM}",
            source=w0,
            instance="",
            run=noise.DEFAULT_NOISE_VERSION,
            epoch=None,
            stream="class_noise",
        )
        self.assertEqual(gen.seed_for_wnid(w0), expected_seed)
        self.assertEqual(manifest["per_wnid_seed"][w0], expected_seed)

        # Distribution & channel policy invariants on sample
        p = gen.sample(w0, 224, 224)
        self.assertEqual(p.shape, (224, 224, 3))
        self.assertEqual(p.dtype, np.uint8)
        self.assertTrue(np.isin(p, (0, 255)).all())
        np.testing.assert_array_equal(p[:, :, 0], p[:, :, 1])
        np.testing.assert_array_equal(p[:, :, 0], p[:, :, 2])
        frac_255 = float((p[:, :, 0] == 255).mean())
        self.assertGreater(frac_255, 0.45)
        self.assertLess(frac_255, 0.55)

        # Save & reload manifest
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "noise_manifest.json"
            saved = gen.save_manifest(mpath, reference_shape=(64, 64))
            self.assertTrue(mpath.is_file())
            self.assertEqual(saved["per_wnid_seed"], manifest["per_wnid_seed"])

    def test_variable_dimension_consistency_without_interpolation(self):
        wnids = _synthetic_wnids(1000)
        gen = noise.ClassNoiseGenerator(wnids)
        w = wnids[42]
        p224 = gen.sample(w, 224, 224)
        p192_256 = gen.sample(w, 192, 256)
        p320_160 = gen.sample(w, 320, 160)
        p2100 = gen.sample(w, 2100, 2100)

        np.testing.assert_array_equal(p224[:192, :224], p192_256[:192, :224])
        np.testing.assert_array_equal(p224[:224, :160], p320_160[:224, :160])
        np.testing.assert_array_equal(p192_256[:192, :160], p320_160[:192, :160])
        np.testing.assert_array_equal(p2100[:224, :224], p224)

        # Centered-origin crop rule preserves center overlap identically across sizes
        gen_center = noise.ClassNoiseGenerator(
            wnids,
            config=noise.ClassNoiseConfig(crop_rule="centered_origin"),
        )
        c224 = gen_center.sample(w, 224, 224)
        c192_256 = gen_center.sample(w, 192, 256)
        # Centered y=[-96..96) inside [-112..112) => rows [16:208], x=[-112..112) inside [-128..128) => cols [16:240]
        np.testing.assert_array_equal(c224[16:208, :], c192_256[:, 16:240])

    def test_osr_partition_activation_preserves_underlying_seeds(self):
        wnids = _synthetic_wnids(1000)
        full_gen = noise.ClassNoiseGenerator(wnids)
        active = wnids[:600]
        osr_gen = noise.ClassNoiseGenerator(wnids, active_known_wnids=active)

        for w in wnids:
            self.assertEqual(osr_gen.seed_for_wnid(w), full_gen.seed_for_wnid(w))
        np.testing.assert_array_equal(
            osr_gen.sample(wnids[750], 128, 128, require_active=False),
            full_gen.sample(wnids[750], 128, 128),
        )
        with self.assertRaises(ValueError):
            osr_gen.sample(wnids[750], 128, 128, require_active=True)

    def test_cross_process_determinism_independent_of_pythonhashseed(self):
        code = (
            "import sys; sys.path.insert(0, 'src'); "
            "from experiments.noise import ClassNoiseGenerator; "
            "wnids = [f'n{10000000+i:08d}' for i in range(1000)]; "
            "g = ClassNoiseGenerator(wnids); "
            "print(g.seed_for_wnid('n10000123'), g.pattern_sha256('n10000123', shape=(192, 256)))"
        )
        outs = []
        for hseed in ("1", "999"):
            env = dict(os.environ, PYTHONHASHSEED=hseed)
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outs.append(proc.stdout.strip())
        self.assertEqual(outs[0], outs[1])

    def test_configurable_distributions_and_channel_policies(self):
        wnids = _synthetic_wnids(10)
        for dist in noise.ALLOWED_DISTRIBUTIONS:
            for pol in noise.ALLOWED_CHANNEL_POLICIES:
                cfg = noise.ClassNoiseConfig(distribution=dist, channel_policy=pol)
                gen = noise.ClassNoiseGenerator(wnids, config=cfg, expected_canonical_count=10)
                arr = gen.sample(wnids[0], 64, 80)
                self.assertEqual(arr.shape, (64, 80, 3))
                self.assertEqual(arr.dtype, np.uint8)
                if pol == "identical_rgb":
                    np.testing.assert_array_equal(arr[:, :, 0], arr[:, :, 1])
                else:
                    self.assertFalse(np.array_equal(arr[:, :, 0], arr[:, :, 1]))


class ResamplingTests(unittest.TestCase):
    def test_tight_rectangle_recovery_and_fit_parity(self):
        src = np.full((80, 120, 3), 90, dtype=np.uint8)
        m = np.zeros((80, 120), dtype=bool)
        m[10:70, 20:50] = True  # height=60, width=30 -> square S=60, pad_left=15, pad_right=15
        src[15:20, 25:30] = 0  # genuine black foreground pixels

        canvas_rgb, canvas_mask, rec = _make_centred_square_record(src, m)
        self.assertEqual(canvas_rgb.shape, (60, 60, 3))
        rect_rgb, rect_mask = resampling.recover_tight_rectangle(canvas_rgb, canvas_mask, rec)
        self.assertEqual(rect_rgb.shape, (60, 30, 3))
        self.assertEqual(rect_mask.shape, (60, 30))
        self.assertEqual(int(rect_mask.sum()), int(canvas_mask.sum()))
        np.testing.assert_array_equal(rect_rgb[rect_mask], canvas_rgb[canvas_mask])

        # Also accepts crop_height/crop_width alias
        rec_alias = {
            "crop_height": rec["crop_h"],
            "crop_width": rec["crop_w"],
            "pad_top": rec["pad_top"],
            "pad_left": rec["pad_left"],
        }
        rect_rgb2, rect_mask2 = resampling.recover_tight_rectangle(canvas_rgb, canvas_mask, rec_alias)
        np.testing.assert_array_equal(rect_rgb2, rect_rgb)
        np.testing.assert_array_equal(rect_mask2, rect_mask)

        # Corrupted padding foreground raises ValueError
        bad_mask = canvas_mask.copy()
        bad_mask[0, 0] = True
        with self.assertRaises(ValueError):
            resampling.recover_tight_rectangle(canvas_rgb, bad_mask, rec)

        # Parity with ablation.fit across irregular shapes
        for h, w in ((60, 30), (19, 100), (100, 19), (224, 224)):
            for H, W in ((224, 224), (192, 256), (320, 160)):
                geom = resampling.compute_aspect_preserving_geometry((h, w), (H, W))
                fw, fh = fit((w, h), (W, H))
                self.assertEqual((geom.new_w, geom.new_h), (fw, fh))
                self.assertEqual(geom.pad_top + geom.new_h + geom.pad_bottom, H)
                self.assertEqual(geom.pad_left + geom.new_w + geom.pad_right, W)

    def test_resampling_audit_all_four_variants(self):
        # 128x128 synthetic object with non-4-aligned solid block (w=0.5 along perimeter under 4x downscale),
        # genuine [0,0,0] interior patch, 1px thin line, and 2x2 small object.
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        mask = np.zeros((128, 128), dtype=bool)
        # Solid red object [18:54, 18:54] -> boundary cells [16:20) and [52:56) have w=0.5 in 32x32
        mask[18:54, 18:54] = True
        rgb[18:54, 18:54] = np.array([220, 40, 20], dtype=np.uint8)
        # Genuine black interior pixel
        rgb[30:34, 30:34] = 0
        # 1-pixel thin horizontal blue line (40 px long)
        mask[80, 20:60] = True
        rgb[80, 20:60] = np.array([20, 60, 240], dtype=np.uint8)
        # 2x2 small yellow object
        mask[100:102, 100:102] = True
        rgb[100:102, 100:102] = np.array([240, 240, 0], dtype=np.uint8)

        audit = resampling.audit_resampling(rgb, mask, (32, 32))
        self.assertEqual(audit["review_status"], "PENDING_RESEARCH_REVIEW")
        v = audit["variants"]
        self.assertEqual(set(v), set(resampling.RESAMPLE_MODES))

        # standard_rgb_interp leaks background & breaks E4/E5 parity
        self.assertGreater(v["standard_rgb_interp"]["boundary_bg_bleed_mae"], 0.0)
        self.assertFalse(v["standard_rgb_interp"]["e4_e5_foreground_equal"])

        # shared_foreground_resampling preserves E4/E5 parity and blocks bg bleed, but darkens boundaries
        self.assertEqual(v["shared_foreground_resampling"]["boundary_bg_bleed_mae"], 0.0)
        self.assertTrue(v["shared_foreground_resampling"]["e4_e5_foreground_equal"])
        self.assertGreater(v["shared_foreground_resampling"]["boundary_fg_error_mae"], 0.0)
        # Thin 1px line (w=0.25 < 0.5) is lost under shared w>=0.5 downscaling
        self.assertLess(v["shared_foreground_resampling"]["thin_component_survival"], 1.0)

        # mask_aware_foreground_resampling eliminates both bg bleed and black attenuation, and preserves thin & small
        ma = v["mask_aware_foreground_resampling"]
        self.assertEqual(ma["boundary_bg_bleed_mae"], 0.0)
        self.assertLess(ma["boundary_fg_error_mae"], v["shared_foreground_resampling"]["boundary_fg_error_mae"])
        self.assertEqual(ma["thin_component_survival"], 1.0)
        self.assertEqual(ma["small_object_retention"], 1.0)
        self.assertTrue(ma["mask_image_aligned"])
        self.assertTrue(ma["e4_e5_foreground_equal"])

        # Also check rectangular upscale + bicubic guard + tiny 1x1 component preservation
        tiny_rgb = np.zeros((32, 48, 3), dtype=np.uint8)
        tiny_mask = np.zeros((32, 48), dtype=bool)
        tiny_mask[5, 7] = True
        tiny_rgb[5, 7] = [200, 100, 50]
        tiny_mask[14:26, 20:40] = True
        tiny_rgb[14:26, 20:40] = [10, 200, 220]
        down_res = resampling.resample_foreground(
            tiny_rgb, tiny_mask, (12, 16), resample_mode="mask_aware_foreground_resampling"
        )
        self.assertEqual(down_res.rgb.shape, (12, 16, 3))
        self.assertTrue(down_res.mask.any())
        up_res = resampling.resample_foreground(
            tiny_rgb, tiny_mask, (64, 96), resample_mode="mask_aware_foreground_resampling", interpolation="bicubic"
        )
        self.assertEqual(up_res.rgb.shape, (64, 96, 3))
        self.assertTrue(up_res.mask.any())

    def test_native_tight_rect_v13_recovery_and_e1_to_e5_parity(self):
        src = np.full((80, 120, 3), 90, dtype=np.uint8)
        m = np.zeros((80, 120), dtype=bool)
        m[10:70, 20:50] = True
        src[15:20, 25:30] = 0  # genuine black foreground pixels
        rect_mask = m[10:70, 20:50].copy()
        rect_rgb = np.where(rect_mask[..., None], src[10:70, 20:50], np.uint8(0))
        v13_rec = {
            "instance_id": "img_v13__box_00",
            "source_image_id": "img_v13",
            "source_split": "train",
            "wnid": "n01440764",
            "storage_layout": "native_tight_rect_v1",
            "crop_bbox_xyxy": [20, 10, 50, 70],
            "crop_x0": 20,
            "crop_y0": 10,
            "crop_w": 30,
            "crop_h": 60,
            "stored_height": 60,
            "stored_width": 30,
            "canvas_size": None,
            "pad_top": None,
            "pad_bottom": None,
            "pad_left": None,
            "pad_right": None,
            "dx": None,
            "dy": None,
            "corrected_bbox_xyxy": [20, 10, 50, 70],
        }
        got_rgb, got_mask = resampling.recover_tight_rectangle(rect_rgb, rect_mask, v13_rec, require_black_outside=True)
        np.testing.assert_array_equal(got_rgb, rect_rgb)
        np.testing.assert_array_equal(got_mask, rect_mask)
        # Reject fake non-null square padding fields under native_tight_rect_v1
        with self.assertRaises(ValueError):
            resampling.recover_tight_rectangle(rect_rgb, rect_mask, {**v13_rec, "canvas_size": 60})
        with self.assertRaises(ValueError):
            resampling.recover_tight_rectangle(rect_rgb, rect_mask, {**v13_rec, "pad_top": 0})

        # Exact E1-E5 parity between v1.3.0 native tight rect and v1.2.0 centered square
        sq_rgb, sq_mask, sq_rec = _make_centred_square_record(src, m)
        wnids = _synthetic_wnids(10)
        gen = noise.ClassNoiseGenerator(wnids, active_known_wnids=wnids[:5], expected_canonical_count=10)
        v13_rec["wnid"] = sq_rec["wnid"] = wnids[0]
        v13_views = conditions.build_matched_e1_to_e5(
            src, rect_rgb, rect_mask, v13_rec,
            noise_generator=gen, e5_mode=diagnostics.PreprocessMode.TRAIN_CLASS_CONDITIONED,
            split_role="train", target_hw=(192, 256), flip=True,
        )
        v12_views = conditions.build_matched_e1_to_e5(
            src, sq_rgb, sq_mask, sq_rec,
            noise_generator=gen, e5_mode=diagnostics.PreprocessMode.TRAIN_CLASS_CONDITIONED,
            split_role="train", target_hw=(192, 256), flip=True,
        )
        for cond in ("E1", "E2", "E3", "E4", "E5"):
            np.testing.assert_array_equal(v13_views[cond].rgb_uint8, v12_views[cond].rgb_uint8)
            if v12_views[cond].mask is not None:
                np.testing.assert_array_equal(v13_views[cond].mask, v12_views[cond].mask)



class ConditionsAndDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.wnids = _synthetic_wnids(1000)
        self.known = self.wnids[:600]
        self.unknown = self.wnids[600:]
        self.gen = noise.ClassNoiseGenerator(self.wnids, active_known_wnids=self.known)

        self.src = np.full((90, 140, 3), 110, dtype=np.uint8)
        self.src[:40, :70] = [50, 160, 80]
        self.native_mask = np.zeros((90, 140), dtype=bool)
        self.native_mask[20:70, 30:110] = True
        self.native_mask[25:35, 45:60] = False  # internal background hole
        # Genuine [0, 0, 0] pixels inside foreground object
        self.src[40:48, 70:82] = 0

        self.canvas_rgb, self.canvas_mask, self.record = _make_centred_square_record(
            self.src,
            self.native_mask,
            wnid=self.known[5],
            instance_id="img01__box_00",
            source_image_id="img01",
            source_split="train",
        )

    def test_e1_to_e5_invariants_and_black_pixel_preservation(self):
        for target_hw in ((224, 224), (192, 256), (320, 160)):
            for flip in (False, True):
                views = conditions.build_matched_e1_to_e5(
                    self.src,
                    self.canvas_rgb,
                    self.canvas_mask,
                    self.record,
                    noise_generator=self.gen,
                    e5_mode=diagnostics.PreprocessMode.TRAIN_CLASS_CONDITIONED,
                    split_role="train",
                    target_hw=target_hw,
                    flip=flip,
                )
                e1, e2, e3, e4, e5 = (views[k] for k in ("E1", "E2", "E3", "E4", "E5"))
                for k, sample in views.items():
                    self.assertEqual(sample.rgb_uint8.shape, (*target_hw, 3), msg=k)
                    self.assertEqual(sample.rgb_uint8.dtype, np.uint8, msg=k)

                assert e4.mask is not None and e5.mask is not None and e3.mask is not None
                np.testing.assert_array_equal(e4.mask, e5.mask)
                np.testing.assert_array_equal(e3.mask, e4.mask)
                # Foreground pixels strictly bit-identical across E3, E4, E5
                np.testing.assert_array_equal(e4.rgb_uint8[e4.mask], e5.rgb_uint8[e5.mask])
                np.testing.assert_array_equal(e3.rgb_uint8[e3.mask], e4.rgb_uint8[e4.mask])

                # Elementwise normalization keeps foreground pixels bit-identical
                norm_e4 = conditions.normalize_uint8_to_chw_float32(e4.rgb_uint8)
                norm_e5 = conditions.normalize_uint8_to_chw_float32(e5.rgb_uint8)
                np.testing.assert_array_equal(norm_e4[:, e4.mask], norm_e5[:, e5.mask])

                # Genuine black foreground pixels inside mask remain [0,0,0] in E4 and E5 (never replaced by noise)
                black_fg_positions = e4.mask & np.all(e4.rgb_uint8 == 0, axis=-1)
                self.assertTrue(black_fg_positions.any())
                self.assertTrue(np.all(e5.rgb_uint8[black_fg_positions] == 0))

                # Outside mask: E4 is pure black, E5 equals exact un-interpolated N_c[~M]
                self.assertFalse(e4.rgb_uint8[~e4.mask].any())
                expected_nc = self.gen.sample(self.known[5], *target_hw, require_active=True)
                np.testing.assert_array_equal(e5.rgb_uint8[~e5.mask], expected_nc[~e5.mask])

        # E1 rejects forced rectangular bucketing
        with self.assertRaises(ValueError):
            conditions.preprocess_e1(self.src, force_rectangular_bucket=True)

    def test_strict_train_eval_leakage_guards_and_oracle_separation(self):
        e4 = conditions.preprocess_e4(self.canvas_rgb, self.canvas_mask, self.record, target_hw=(192, 256))
        e3 = conditions.preprocess_e3(self.src, self.record, target_hw=(192, 256))
        assert e4.mask is not None

        # 1. TRAIN_CLASS_CONDITIONED blocked on eval/val/test splits
        for split in ("validation", "known_validation", "unknown_validation", "test", "known_test", "unknown_test"):
            with self.assertRaises(diagnostics.LeakageViolationError):
                diagnostics.apply_diagnostic_mode(
                    diagnostics.PreprocessMode.TRAIN_CLASS_CONDITIONED,
                    e4.rgb_uint8,
                    e4.mask,
                    split_role=split,
                    true_wnid=self.known[5],
                    noise_generator=self.gen,
                )

        # 2. Primary eval modes reject attempts to condition background on true WNID or known status
        for mode in (
            diagnostics.PreprocessMode.EVAL_ORIGINAL,
            diagnostics.PreprocessMode.EVAL_BLACK_BG,
            diagnostics.PreprocessMode.EVAL_INDEPENDENT_NOISE,
            diagnostics.PreprocessMode.EVAL_UNSEEN_NOISE,
        ):
            with self.assertRaises(diagnostics.LeakageViolationError):
                diagnostics.apply_diagnostic_mode(
                    mode,
                    e4.rgb_uint8,
                    e4.mask,
                    natural_rgb=e3.rgb_uint8,
                    split_role="test",
                    use_true_wnid_for_bg=True,
                )
            with self.assertRaises(diagnostics.LeakageViolationError):
                diagnostics.apply_diagnostic_mode(
                    mode,
                    e4.rgb_uint8,
                    e4.mask,
                    natural_rgb=e3.rgb_uint8,
                    split_role="test",
                    use_known_status_for_bg=True,
                )

        # 3. Oracle mode requires allow_oracle=True and NEVER allows primary_metric=True
        with self.assertRaises(diagnostics.LeakageViolationError):
            diagnostics.apply_diagnostic_mode(
                diagnostics.PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE,
                e4.rgb_uint8,
                e4.mask,
                split_role="known_test",
                true_wnid=self.known[5],
                noise_generator=self.gen,
                allow_oracle=False,
            )
        with self.assertRaises(diagnostics.LeakageViolationError):
            diagnostics.apply_diagnostic_mode(
                diagnostics.PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE,
                e4.rgb_uint8,
                e4.mask,
                split_role="known_test",
                true_wnid=self.known[5],
                noise_generator=self.gen,
                allow_oracle=True,
                primary_metric=True,
            )
        # Unknown WNID rejected even in oracle known-noise probe
        with self.assertRaises(diagnostics.LeakageViolationError):
            diagnostics.apply_diagnostic_mode(
                diagnostics.PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE,
                e4.rgb_uint8,
                e4.mask,
                split_role="unknown_test",
                true_wnid=self.unknown[0],
                noise_generator=self.gen,
                allow_oracle=True,
            )

        oracle_res = diagnostics.apply_diagnostic_mode(
            diagnostics.PreprocessMode.DIAGNOSTIC_ORACLE_KNOWN_NOISE,
            e4.rgb_uint8,
            e4.mask,
            split_role="known_test",
            true_wnid=self.known[5],
            noise_generator=self.gen,
            allow_oracle=True,
            primary_metric=False,
        )
        self.assertFalse(oracle_res.primary_metric_allowed)
        self.assertTrue(oracle_res.is_oracle)

    def test_all_8_eval_and_diagnostic_modes(self):
        e4 = conditions.preprocess_e4(self.canvas_rgb, self.canvas_mask, self.record, target_hw=(192, 256))
        e3 = conditions.preprocess_e3(self.src, self.record, target_hw=(192, 256))
        assert e4.mask is not None

        # Check all 8 non-oracle evaluation/diagnostic modes run cleanly
        seen_modes = set()
        for mode in diagnostics.EVAL_DIAGNOSTIC_MODES:
            seen_modes.add(mode)
            res = diagnostics.apply_diagnostic_mode(
                mode,
                e4.rgb_uint8,
                e4.mask,
                natural_rgb=e3.rgb_uint8,
                valid_content_mask=e4.valid_content_mask,
                split_role="test",
                instance_id="img01__box_00",
                true_wnid=self.known[5],
                noise_generator=self.gen,
            )
            self.assertEqual(res.image.shape, (192, 256, 3))
            self.assertFalse(res.is_oracle)
            if mode in (
                diagnostics.PreprocessMode.EVAL_BACKGROUND_ONLY,
                diagnostics.PreprocessMode.EVAL_SWAPPED_NOISE,
                diagnostics.PreprocessMode.EVAL_OCCLUDED,
                diagnostics.PreprocessMode.EVAL_PADDING_SILHOUETTE,
            ):
                self.assertFalse(res.primary_metric_allowed)
                with self.assertRaises(diagnostics.LeakageViolationError):
                    diagnostics.validate_mode_usage(mode, split_role="test", primary_metric=True)
            else:
                self.assertTrue(res.primary_metric_allowed)

        self.assertEqual(len(seen_modes), 8)

        # EVAL_INDEPENDENT_NOISE & EVAL_UNSEEN_NOISE ignore true_wnid completely and differ from any WNID pattern
        ind_a = diagnostics.apply_diagnostic_mode(
            diagnostics.PreprocessMode.EVAL_INDEPENDENT_NOISE,
            e4.rgb_uint8,
            e4.mask,
            split_role="test",
            instance_id="img01__box_00",
            true_wnid=self.known[0],
        )
        ind_b = diagnostics.apply_diagnostic_mode(
            diagnostics.PreprocessMode.EVAL_INDEPENDENT_NOISE,
            e4.rgb_uint8,
            e4.mask,
            split_role="test",
            instance_id="img01__box_00",
            true_wnid=self.unknown[0],
        )
        np.testing.assert_array_equal(ind_a.image, ind_b.image)
        uns = diagnostics.apply_diagnostic_mode(
            diagnostics.PreprocessMode.EVAL_UNSEEN_NOISE,
            e4.rgb_uint8,
            e4.mask,
            split_role="test",
            instance_id="img01__box_00",
        )
        self.assertFalse(np.array_equal(ind_a.image[~e4.mask], uns.image[~e4.mask]))
        self.assertFalse(
            np.array_equal(
                ind_a.image[~e4.mask],
                self.gen.sample(self.known[5], 192, 256)[~e4.mask],
            )
        )

        # EVAL_BACKGROUND_ONLY strips foreground completely
        bg_only = diagnostics.apply_diagnostic_mode(
            diagnostics.PreprocessMode.EVAL_BACKGROUND_ONLY,
            e4.rgb_uint8,
            e4.mask,
            natural_rgb=e3.rgb_uint8,
            split_role="test",
        )
        self.assertFalse(bg_only.image[e4.mask].any())
        np.testing.assert_array_equal(bg_only.image[~e4.mask], e3.rgb_uint8[~e4.mask])

        # EVAL_SWAPPED_NOISE never picks true_wnid
        swapped = diagnostics.apply_diagnostic_mode(
            diagnostics.PreprocessMode.EVAL_SWAPPED_NOISE,
            e4.rgb_uint8,
            e4.mask,
            split_role="test",
            instance_id="img01__box_00",
            true_wnid=self.known[5],
            noise_generator=self.gen,
        )
        self.assertNotEqual(swapped.metadata["donor_wnid"], self.known[5])
        np.testing.assert_array_equal(swapped.image[e4.mask], e4.rgb_uint8[e4.mask])

        # EVAL_PADDING_SILHOUETTE strips RGB texture across all 3 variants and keeps (H, W, 3)
        for sil_var in ("binary_mask_white", "canvas_padding_only", "three_level"):
            sil = diagnostics.apply_diagnostic_mode(
                diagnostics.PreprocessMode.EVAL_PADDING_SILHOUETTE,
                e4.rgb_uint8,
                e4.mask,
                valid_content_mask=e4.valid_content_mask,
                split_role="test",
                silhouette_variant=sil_var,
            )
            self.assertEqual(sil.image.shape, (192, 256, 3))
            self.assertEqual(sil.image.dtype, np.uint8)
            if sil_var == "binary_mask_white":
                self.assertTrue((sil.image[e4.mask] == 255).all())
                self.assertTrue((sil.image[~e4.mask] == 0).all())
            elif sil_var == "canvas_padding_only":
                self.assertTrue((sil.image[e4.valid_content_mask] == 255).all())
                self.assertTrue((sil.image[~e4.valid_content_mask] == 0).all())
            else:
                self.assertTrue((sil.image[e4.mask] == 255).all())
                self.assertTrue((sil.image[e4.valid_content_mask & ~e4.mask] == 128).all())
                self.assertTrue((sil.image[~e4.valid_content_mask] == 0).all())

        # EVAL_OCCLUDED deterministic occlusion over foreground/background/both
        for occ_target in ("foreground", "background", "both"):
            occ = diagnostics.apply_diagnostic_mode(
                diagnostics.PreprocessMode.EVAL_OCCLUDED,
                e4.rgb_uint8,
                e4.mask,
                natural_rgb=e3.rgb_uint8,
                valid_content_mask=e4.valid_content_mask,
                split_role="test",
                instance_id="img01__box_00",
                occlusion_target=occ_target,
                occlusion_fraction=0.25,
            )
            self.assertEqual(occ.image.shape, (192, 256, 3))
            self.assertGreater(occ.metadata["occluded_pixels"], 0)


class ExposureTests(unittest.TestCase):
    def _sample_records(self) -> list[dict]:
        return [
            {
                "instance_id": "s1__box_00",
                "source_image_id": "s1",
                "source_split": "train",
                "wnid": "n01440764",
                "source_image_sha256": "a" * 64,
                "disposition": "PASS",
                "active_membership": True,
            },
            {
                "instance_id": "s1__box_01",
                "source_image_id": "s1",
                "source_split": "train",
                "wnid": "n01440764",
                "source_image_sha256": "a" * 64,
                "disposition": "PASS",
                "active_membership": True,
            },
            {
                "instance_id": "s1__box_02",
                "source_image_id": "s1",
                "source_split": "train",
                "wnid": "n01440764",
                "source_image_sha256": "a" * 64,
                "disposition": "PASS",
                "active_membership": True,
            },
            {
                "instance_id": "s2__box_00",
                "source_image_id": "s2",
                "source_split": "train",
                "wnid": "n01443537",
                "source_image_sha256": "b" * 64,
                "disposition": "PASS",
                "active_membership": True,
            },
            {
                "instance_id": "s3__box_00",
                "source_image_id": "s3",
                "source_split": "train",
                "wnid": "n01443537",
                "source_image_sha256": "c" * 64,
                "disposition": "FLAGGED_FOR_REVIEW",
                "active_membership": True,
            },
        ]

    def test_exposure_comparison_and_rotation_coverage(self):
        recs = self._sample_records()
        cmp_res = exposure.compare_exposure_policies(recs, epochs=3)
        self.assertIsNone(cmp_res["selected_policy"])
        self.assertEqual(cmp_res["review_status"], "PENDING_RESEARCH_REVIEW")

        rep = cmp_res["policies"]["repeat_per_instance"]
        rot = cmp_res["policies"]["source_balanced_rotation"]

        self.assertEqual(rep["exposures_per_epoch"], 5)
        self.assertEqual(rep["cumulative_exposures"], 15)
        self.assertEqual(rep["source_weight_per_epoch"]["max"], 3.0)
        self.assertEqual(rep["source_weight_per_epoch"]["min"], 1.0)

        self.assertEqual(rot["exposures_per_epoch"], 3)
        self.assertEqual(rot["cumulative_exposures"], 9)
        self.assertEqual(rot["source_weight_per_epoch"]["min"], 1.0)
        self.assertEqual(rot["source_weight_per_epoch"]["max"], 1.0)
        # After 3 epochs, all 3 boxes of s1 have been covered exactly once each
        self.assertEqual(rot["instance_coverage_fraction"], 1.0)
        self.assertEqual(rot["cumulative_class_counts"]["n01440764"], 3)
        self.assertEqual(rot["cumulative_class_counts"]["n01443537"], 6)

    def test_split_and_duplicate_leakage_guards(self):
        recs = self._sample_records()
        # Source crossing train/validation splits
        bad_split = [dict(recs[0]), dict(recs[1], source_split="validation")]
        with self.assertRaisesRegex(ValueError, "Split leakage"):
            exposure.group_by_source(bad_split)

        # Identical SHA-256 crossing train/validation splits
        bad_sha = [
            dict(recs[0]),
            dict(recs[3], source_split="validation", source_image_sha256="a" * 64),
        ]
        with self.assertRaisesRegex(ValueError, "Cross-split duplicate leakage"):
            exposure.group_by_source(bad_sha)

        # Partition leakage
        bad_part = [
            dict(recs[0], partition="known_train"),
            dict(recs[1], partition="known_test"),
        ]
        with self.assertRaisesRegex(ValueError, "Partition leakage"):
            exposure.group_by_source(bad_part)

        # Mismatched E1-E5 cohort parity raises ValueError
        with self.assertRaises(ValueError):
            exposure.verify_matched_cohort_exposures(
                {
                    "E1": recs,
                    "E2": recs,
                    "E3": recs,
                    "E4": recs,
                    "E5": list(reversed(recs)),
                }
            )


class SmokeIntegrationTests(unittest.TestCase):
    def test_smoke_v12_instances_end_to_end(self):
        smoke_root = Path("C:/OSR-Training/acquisition/smoke-v1.2")
        if not (smoke_root / "ImageNet-Instance-Foreground/annotations/metadata.parquet").is_file():
            self.skipTest("C:/OSR-Training/acquisition/smoke-v1.2 not present")

        import pyarrow.parquet as pq

        bbox_dir = smoke_root / "ImageNet-BBox"
        fg_dir = smoke_root / "ImageNet-Instance-Foreground"
        rows = pq.read_table(fg_dir / "annotations/metadata.parquet").to_pylist()
        self.assertEqual(len(rows), 7)

        wnids = noise.load_canonical_wnids(Path("C:/OSR-Training/acquisition/devkit/data/meta.mat"), expected_count=1000)
        gen = noise.ClassNoiseGenerator(wnids)

        for r in rows:
            src_path = bbox_dir / r["bbox_image_path"]
            source_rgb = decode(src_path.read_bytes())[0]
            canvas_rgb, canvas_mask = load_instance_rgb_and_mask(fg_dir, r, verify_hashes=True)

            # Tight rect recovery strips square padding cleanly
            rect_rgb, rect_mask = resampling.recover_tight_rectangle(canvas_rgb, canvas_mask, r)
            self.assertEqual(rect_rgb.shape, (r["crop_h"], r["crop_w"], 3))
            self.assertEqual(int(rect_mask.sum()), int(canvas_mask.sum()))

            for target_hw in ((224, 224), (192, 256)):
                views = conditions.build_matched_e1_to_e5(
                    source_rgb,
                    canvas_rgb,
                    canvas_mask,
                    r,
                    noise_generator=gen,
                    e5_mode=diagnostics.PreprocessMode.TRAIN_CLASS_CONDITIONED,
                    split_role="train",
                    target_hw=target_hw,
                )
                e4, e5 = views["E4"], views["E5"]
                assert e4.mask is not None and e5.mask is not None
                np.testing.assert_array_equal(e4.rgb_uint8[e4.mask], e5.rgb_uint8[e5.mask])

        # Exposure policy comparison on real smoke records (7 instances across 5 sources, 2 multi-box sources)
        cmp_res = exposure.compare_exposure_policies(rows, epochs=3)
        self.assertEqual(cmp_res["policies"]["repeat_per_instance"]["exposures_per_epoch"], 7)
        self.assertEqual(cmp_res["policies"]["source_balanced_rotation"]["exposures_per_epoch"], 5)
        self.assertEqual(cmp_res["policies"]["source_balanced_rotation"]["multi_instance_sources"], 2)
        self.assertEqual(cmp_res["policies"]["source_balanced_rotation"]["instance_coverage_fraction"], 1.0)


class EdgeCasesAndErrorPathsTests(unittest.TestCase):
    def test_noise_inventory_loaders_and_boundary_sizes(self):
        train_json = Path("C:/OSR-Training/acquisition/inventory/train.json")
        if train_json.is_file():
            w_inv = noise.load_canonical_wnids(train_json, expected_count=1000)
            self.assertEqual(len(w_inv), 1000)
        cmap = Path("C:/OSR-Training/acquisition/smoke-v1.2/ImageNet-BBox/metadata/class_mapping.json")
        if cmap.is_file():
            w_cmap = noise.load_canonical_wnids(cmap, expected_count=1000)
            self.assertEqual(len(w_cmap), 1000)

        wnids = _synthetic_wnids(10)
        gen = noise.ClassNoiseGenerator(wnids, expected_canonical_count=10)
        # Boundary tile crossings: 1x1, 63x65, 128x129
        p1 = gen.sample(wnids[0], 1, 1)
        p65 = gen.sample(wnids[0], 63, 65)
        p129 = gen.sample(wnids[0], 128, 129)
        np.testing.assert_array_equal(p1, p129[:1, :1])
        np.testing.assert_array_equal(p65, p129[:63, :65])

        # Invalid WNID / dimensions / active set errors
        with self.assertRaises(ValueError):
            noise.load_canonical_wnids(["bad_wnid"], expected_count=None)
        with self.assertRaises(ValueError):
            noise.ClassNoiseGenerator(wnids, active_known_wnids=[], expected_canonical_count=10)
        with self.assertRaises(ValueError):
            gen.sample(wnids[0], 0, 10)
        with self.assertRaises(ValueError):
            gen.sample(wnids[0], True, 10)

    def test_black_boundary_resampling_photometric_and_empty_exposure(self):
        # Genuine [0,0,0] boundary pixel inside mask remains True under mask_aware_foreground_resampling
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=bool)
        mask[8:24, 8:24] = True
        rgb[8:24, 8:24] = [100, 150, 200]
        rgb[8:12, 8:12] = 0  # black corner inside foreground mask!
        res = resampling.resample_foreground(rgb, mask, (16, 16), resample_mode="mask_aware_foreground_resampling")
        self.assertTrue(res.mask[4:6, 4:6].all())

        # Empty mask rejected by audit_resampling
        with self.assertRaises(ValueError):
            resampling.audit_resampling(rgb, np.zeros_like(mask), (16, 16))

        # Photometric pre-composite jitter preserves E4[M] == E5[M]; none rejects fn
        src = np.full((60, 80, 3), 120, dtype=np.uint8)
        m = np.zeros((60, 80), dtype=bool)
        m[10:50, 15:65] = True
        canvas_rgb, canvas_mask, rec = _make_centred_square_record(src, m, wnid="n10000000")
        gen = noise.ClassNoiseGenerator(_synthetic_wnids(5), expected_canonical_count=5)

        with self.assertRaises(ValueError):
            conditions.preprocess_e4(
                canvas_rgb, canvas_mask, rec, fg_photometric_fn=lambda f, mm: f
            )

        cfg_jitter = conditions.ConditionConfig(
            photometric=conditions.PhotometricPolicy(jitter_scope="foreground_pre_composite")
        )
        jitter_fn = lambda f, mm: np.where(mm[..., None], np.clip(f.astype(np.int16) + 10, 0, 255).astype(np.uint8), 0)
        e4j = conditions.preprocess_e4(canvas_rgb, canvas_mask, rec, config=cfg_jitter, fg_photometric_fn=jitter_fn)
        e5j = conditions.preprocess_e5(
            canvas_rgb,
            canvas_mask,
            rec,
            mode=diagnostics.PreprocessMode.TRAIN_CLASS_CONDITIONED,
            split_role="train",
            noise_generator=gen,
            config=cfg_jitter,
            fg_photometric_fn=jitter_fn,
        )
        assert e4j.mask is not None
        np.testing.assert_array_equal(e4j.rgb_uint8[e4j.mask], e5j.rgb_uint8[e4j.mask])

        # build_matched_e1_to_e5 supports all 4 resample modes cleanly
        for rmode in resampling.RESAMPLE_MODES:
            cfg_m = conditions.ConditionConfig(resample_mode=rmode, target_hw=(48, 64))
            views = conditions.build_matched_e1_to_e5(
                src,
                canvas_rgb,
                canvas_mask,
                rec,
                noise_generator=gen,
                config=cfg_m,
            )
            assert views["E4"].mask is not None
            np.testing.assert_array_equal(
                views["E4"].rgb_uint8[views["E4"].mask],
                views["E5"].rgb_uint8[views["E4"].mask],
            )

        # Empty and quarantined exposure edge cases
        empty_cmp = exposure.compare_exposure_policies([], epochs=2)
        self.assertEqual(empty_cmp["policies"]["repeat_per_instance"]["exposures_per_epoch"], 0)
        self.assertEqual(empty_cmp["policies"]["source_balanced_rotation"]["instance_coverage_fraction"], 0.0)
        recs = [
            {
                "instance_id": "q1__box_00",
                "source_image_id": "q1",
                "source_split": "train",
                "wnid": "n01440764",
                "disposition": "quarantine",
                "active_membership": False,
            },
            {
                "instance_id": "ok__box_00",
                "source_image_id": "ok",
                "source_split": "train",
                "wnid": "n01440764",
                "disposition": "PASS",
                "active_membership": True,
            },
        ]
        groups = exposure.group_by_source(recs, require_active=True, quarantined_source_ids=["q1"])
        self.assertEqual([g.source_id for g in groups], ["ok"])
        with self.assertRaises(ValueError):
            exposure.group_by_source(recs, require_active=False, quarantined_source_ids=["q1"])

        # Non-background-compositing diagnostic modes reject preprocess_e5 cleanly
        for bad_mode in (
            diagnostics.PreprocessMode.EVAL_BACKGROUND_ONLY,
            diagnostics.PreprocessMode.EVAL_OCCLUDED,
            diagnostics.PreprocessMode.EVAL_PADDING_SILHOUETTE,
        ):
            with self.assertRaises(ValueError):
                conditions.preprocess_e5(canvas_rgb, canvas_mask, rec, mode=bad_mode, split_role="test")

    def test_package_import_and_smoke_bucket_sampler_pipeline(self):
        # Verify fresh-process `import experiments` does not trigger Windows torch/pyarrow DLL init failure
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, 'src'); import experiments; print(len(experiments.__all__))",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "9")

        smoke_root = Path("C:/OSR-Training/acquisition/smoke-v1.2")
        if not (smoke_root / "ImageNet-Instance-Foreground/annotations/metadata.parquet").is_file():
            self.skipTest("C:/OSR-Training/acquisition/smoke-v1.2 not present")

        import pyarrow.parquet as pq
        from experiments import bucketing, sampler

        rows = pq.read_table(smoke_root / "ImageNet-Instance-Foreground/annotations/metadata.parquet").to_pylist()
        bbox_dir = smoke_root / "ImageNet-BBox"
        fg_dir = smoke_root / "ImageNet-Instance-Foreground"
        wnids = noise.load_canonical_wnids(Path("C:/OSR-Training/acquisition/devkit/data/meta.mat"), expected_count=1000)
        gen = noise.ClassNoiseGenerator(wnids)

        buckets_model = {
            "method": "exploratory_demo",
            "assignment_rule": "min_padding",
            "buckets": [[224, 224], [192, 256], [160, 304], [128, 384]],
        }
        assigned = bucketing.assign_buckets(
            [int(r["crop_h"]) for r in rows],
            [int(r["crop_w"]) for r in rows],
            buckets_model,
        )["assigned_buckets"]
        bsampler = sampler.BucketBatchSampler(assigned, batch_size=2, training=True, epoch=0)
        batches = list(bsampler)
        self.assertEqual(sum(len(b) for b in batches), len(rows))
        for b in batches:
            targets = {assigned[idx] for idx in b}
            self.assertEqual(len(targets), 1)
            tgt = next(iter(targets))
            for idx in b:
                r = rows[idx]
                src_rgb = decode((bbox_dir / r["bbox_image_path"]).read_bytes())[0]
                c_rgb, c_mask = load_instance_rgb_and_mask(fg_dir, r, verify_hashes=True)
                views = conditions.build_matched_e1_to_e5(
                    src_rgb,
                    c_rgb,
                    c_mask,
                    r,
                    noise_generator=gen,
                    e5_mode=diagnostics.PreprocessMode.TRAIN_CLASS_CONDITIONED,
                    split_role="train",
                    target_hw=tgt,
                )
                assert views["E4"].mask is not None and views["E5"].mask is not None
                self.assertEqual(views["E4"].rgb_uint8.shape[:2], tgt)
                np.testing.assert_array_equal(
                    views["E4"].rgb_uint8[views["E4"].mask],
                    views["E5"].rgb_uint8[views["E5"].mask],
                )

        smoke_v13 = Path("C:/OSR-Training/acquisition/smoke-v1.3")
        if (smoke_v13 / "ImageNet-Instance-Foreground/annotations/metadata.parquet").is_file():
            rows13 = pq.read_table(smoke_v13 / "ImageNet-Instance-Foreground/annotations/metadata.parquet").to_pylist()
            for r in rows13:
                self.assertEqual(r["storage_layout"], "native_tight_rect_v1")
                self.assertIsNone(r["canvas_size"])
                src_rgb = decode((smoke_v13 / "ImageNet-BBox" / r["bbox_image_path"]).read_bytes())[0]
                c_rgb, c_mask = load_instance_rgb_and_mask(smoke_v13 / "ImageNet-Instance-Foreground", r, verify_hashes=True)
                views = conditions.build_matched_e1_to_e5(
                    src_rgb, c_rgb, c_mask, r,
                    noise_generator=gen,
                    e5_mode=diagnostics.PreprocessMode.TRAIN_CLASS_CONDITIONED,
                    split_role="train", target_hw=(224, 224),
                )
                np.testing.assert_array_equal(
                    views["E4"].rgb_uint8[views["E4"].mask],
                    views["E5"].rgb_uint8[views["E5"].mask],
                )



if __name__ == "__main__":
    unittest.main()
