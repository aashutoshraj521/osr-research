import csv
import hashlib
import io
import json
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision import (  # noqa: E402
    ARCH,
    DINO,
    HASH,
    SAM,
    SAM_HASH,
    Models,
    centre,
    crop,
    expand,
    expected_hashes,
    filter_mask,
    np,
    prepare,
    seed,
)
import vision  # noqa: E402
import cv2  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
import build  # noqa: E402
from build import duplicate_index  # noqa: E402
from instance import (  # noqa: E402
    META,
    META_V12,
    diagnose_instance,
    extract,
    load_schema,
    review,
    verify,
)
from reports import audit, check_pixels  # noqa: E402
from storage import (  # noqa: E402
    decode,
    estimate_storage,
    ingest,
    inventory_annotations,
    load_instance_rgb_and_mask,
    pack_mask,
    parse,
    project,
    reconstruct_native_mask,
    unpack_mask,
)

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.io import savemat  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402


OBSOLETE_V11_FIELDS = (
    "raw_mask_path",
    "filtered_mask_path",
    "expanded_mask_path",
    "raw_fg_path",
    "filtered_fg_path",
    "expanded_fg_path",
    "component_embeddings_path",
)

EXPECTED_STORAGE_COMPONENTS = (
    "existing_source_data_bytes",
    "required_downloads_bytes",
    "eligible_source_images_bytes",
    "xml_annotations_bytes",
    "final_rgb_pngs_bytes",
    "compressed_final_mask_metadata_bytes",
    "other_metadata_qc_records_bytes",
    "temporary_processing_extraction_bytes",
    "resume_db_and_filesystem_overhead_bytes",
    "safety_allowance_bytes",
)


class Fixture:
    def predict(self, box):
        mask = np.zeros((12, 12), bool)
        mask[2:9, 3:6] = True
        return mask, 0.8, 0.8

    def features(self, *args):
        raise AssertionError("single component must bypass DINO")


class FixtureEmpty:
    def predict(self, box):
        return np.zeros((12, 12), bool), 0.1, 0.2

    def features(self, *args):
        raise AssertionError("empty mask must bypass DINO")


class FixtureMulti:
    """Two disconnected components: ref inside box and one dissimilar noise component."""

    def predict(self, box):
        mask = np.zeros((16, 16), bool)
        x0, y0, x1, y1 = box
        mask[y0:y1, x0:x1] = True
        mask[0:2, 13:15] = True
        return mask, 0.9, 0.9

    def features(self, rgb, lab, order):
        v = np.zeros((len(order), 1536), np.float16)
        v[0, 0] = 1.0
        for i in range(1, len(order)):
            v[i, 1] = 1.0
        return v


def _make_prov(root: Path, run_id: str = "run_smoke_0123456789ab", smoke: bool = True):
    return dict(
        smoke=smoke,
        run_id=run_id,
        schema_version="1.2.0",
        preprocessing_version="1.2",
        parquet_compression="zstd",
        config_sha256="a" * 64,
        git="0" * 40,
        source={},
        hq_revision="e696978d60352dc9a26b12631cd91781502c6546",
        weights=HASH,
        python="3.12.10",
        gpu="test",
        cuda="12.8",
        packages={},
        master_seed=42,
        rng="Python MT19937, NumPy MT19937, torch CPU MT19937 / CUDA Philox",
        derived_seeds=[],
        seed_v1="SHA256 compact UTF8 JSON [42,operation,source,instance,run,epoch,stream], first 32 bits unsigned big endian",
        determinism="cuDNN deterministic, benchmark off, warn_only; see runtime log for kernel warnings",
        decoder="Pillow EXIF transpose RGB",
        peer_gt="unavailable",
        root=str(root),
    )


def _init_state_db(db_path: Path, signature: str = "sig_test"):
    db = sqlite3.connect(db_path)
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS signature(value text);
        CREATE TABLE IF NOT EXISTS sources(id text primary key, data text);
        CREATE TABLE IF NOT EXISTS instances(id text primary key, sid text, data text, mask_packed blob);
        CREATE INDEX IF NOT EXISTS source_instances ON instances(sid);
        CREATE TABLE IF NOT EXISTS errors(id text, error text);
        CREATE TABLE IF NOT EXISTS pairs(a text, b text, d integer, exact integer, crossing integer);
        """
    )
    if not db.execute("SELECT * FROM signature").fetchone():
        db.execute("INSERT INTO signature VALUES(?)", (signature,))
    db.commit()
    return db


def _write_test_jpeg_and_xml(
    img_path: Path,
    xml_path: Path,
    sid: str,
    wnid: str,
    rgb: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
):
    img_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8)).save(img_path, format="JPEG", quality=95)
    h, w = rgb.shape[:2]
    objs = "".join(
        f"<object><name>{wnid}</name><truncated>0</truncated>"
        f"<bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin><xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>"
        for x0, y0, x1, y1 in boxes
    )
    xml = (
        f"<annotation><filename>{sid}.JPEG</filename>"
        f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>{objs}</annotation>"
    )
    xml_path.write_text(xml, encoding="utf8")


class Tests(unittest.TestCase):
    # ------------------------------------------------------------------
    # Preserved v1.1 scientific tests
    # ------------------------------------------------------------------
    def test_padding_and_black(self):
        for h, w in ((9, 4), (3, 10), (5, 5), (2, 9), (1, 1)):
            rgb = np.full((h + 4, w + 5, 3), 103, np.uint8)
            m = np.zeros(rgb.shape[:2], bool)
            m[1 : 1 + h, 2 : 2 + w] = True
            rgb[1, 2] = 0
            if min(h, w) > 2:
                m[2, 3] = False
            box, rgba = crop(rgb, m)
            self.assertEqual(box, [2, 1, 2 + w, 1 + h])
            im, mask, (t, b, l, r) = centre(rgba)
            self.assertEqual(mask.shape, (max(h, w),) * 2)
            self.assertEqual((t, l), ((max(h, w) - h) // 2, (max(h, w) - w) // 2))
            self.assertIn(b - t, (0, 1))
            self.assertIn(r - l, (0, 1))
            self.assertTrue(mask[t, l])
            self.assertFalse(im[~mask].any())
            np.testing.assert_array_equal(im[mask], rgb[m])
            np.testing.assert_array_equal(mask[t : t + h, l : l + w], m[1 : 1 + h, 2 : 2 + w])

    def test_dilation(self):
        for n, r in [(1, 0), (4095, 0), (4096, 1), (32767, 1), (32768, 2)]:
            m = np.zeros((132, 260), bool)
            m[2:130, 2:258] = (np.arange(32768) < n).reshape(128, 256)
            rejected = np.zeros_like(m)
            rejected[2, 0] = True
            e, radius = expand(m, rejected)
            self.assertEqual(radius, r)
            self.assertFalse(e[2, 0])
            self.assertFalse(e[0, 0])
            self.assertEqual(e[1, 1], r == 2)
            self.assertTrue(e[m].all())

    def test_parts(self):
        m = np.zeros((10, 12), bool)
        m[1, 1] = m[2, 2] = True
        m[5:9, 5:9] = True
        m[0, 10] = True

        def vectors(rgb, lab, order):
            v = np.zeros((3, 1536), np.float16)
            v[0, 0] = 1
            v[1, :2] = [0.31, 0.9507]
            v[2, 1] = 1
            return v

        rgb = np.zeros((*m.shape, 3), np.uint8)
        flags = []
        f, rows, archive = filter_mask(rgb, m, [0, 0, 3, 3], [], "id", vectors, flags)
        self.assertEqual([a["area"] for a in rows], [2, 16, 1])
        self.assertEqual(f.sum(), 18)
        self.assertIn("SIMILARITY_UNCERTAIN", flags)
        self.assertEqual(len(archive), 3)
        x, w = prepare(rgb, f)
        self.assertEqual(x.shape, (3, 518, 518))
        self.assertEqual(w.shape, (1369,))
        self.assertGreater(w.sum(), 0)

    def test_xml(self):
        obj = "<object><name>n00000001</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>4</xmax><ymax>5</ymax></bndbox></object>"
        xml = "<annotation><size><width>10</width><height>8</height></size>" + obj.replace("4", "1") + obj + obj.replace("n0", "n1") + "</annotation>"
        boxes, issues = parse(xml, "id", "n00000001", (20, 16), 6)
        self.assertEqual(boxes[0]["xy"], [6, 2, 12, 8])
        self.assertEqual(boxes[0]["ordinal"], 1)
        self.assertEqual(len(issues), 2)
        with self.assertRaises(ValueError):
            project([1, 1, 3, 3], (5, 7), (7, 5), 6)
        for raw in ([10, 2, 10, 4], [2, 8, 4, 8], [10, 2, 9, 4]):
            with self.assertRaisesRegex(ValueError, "NONPOSITIVE_BOX"):
                project(raw, (10, 8), (10, 8), 1)
        with self.assertRaises(OSError):
            decode(b"corrupt")

    def test_seed(self):
        def key(i):
            return seed("op", instance=str(i), run="a", epoch=5, stream="cpu")

        self.assertEqual(list(map(key, range(10))), list(map(key, reversed(range(10))))[::-1])
        self.assertNotEqual(seed("op", epoch=1), seed("op", epoch=2))

    def test_integrity_and_duplicates(self):
        self.assertEqual(len(META), 85)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            boxes = [
                dict(
                    instance_id=f"s__box_{i:02d}",
                    idx=i,
                    raw=[1, 1, 10, 10],
                    xy=[1, 1, 10, 10],
                    corrected=False,
                    truncated=False,
                )
                for i in range(2)
            ]
            src = dict(
                source_image_id="s",
                split="train",
                wnid="n00000001",
                boxes=boxes,
                sha="0" * 64,
                dhash="0" * 16,
                warning=False,
                corrected=False,
            )
            rows = [
                extract(
                    Fixture(),
                    root,
                    np.zeros((12, 12, 3), np.uint8),
                    src,
                    b,
                    {"n00000001": [1, "test"]},
                    run_id="run_test",
                )
                for b in boxes
            ]
            pairs = review(rows, True, True)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0][-1], "confirmed")
            self.assertEqual([r["meta"]["disposition"] for r, _ in rows], ["quarantine", "duplicate"])
            verify(root, rows[0][0], rows[0][1])
            (root / rows[0][0]["meta"]["final_image_path"]).write_bytes(b"invalid")
            with self.assertRaises((IOError, OSError)):
                verify(root, rows[0][0], rows[0][1])

    def test_hamming(self):
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE sources(id text,data text)")
        for i, h in enumerate((0, 0, 15, 511)):
            db.execute(
                "INSERT INTO sources VALUES(?,?)",
                (str(i), json.dumps(dict(error="", split="train" if i else "validation", sha=str(h), dhash=f"{h:016x}"))),
            )
        duplicate_index(db)
        self.assertEqual(db.execute("SELECT count(*),sum(crossing) FROM pairs").fetchone(), (3, 1))

    # ------------------------------------------------------------------
    # New v1.2 acceptance tests
    # ------------------------------------------------------------------
    def test_pack_unpack_mask_roundtrip_and_corruption(self):
        rng = np.random.default_rng(42)
        shapes = [(1, 1), (7, 7), (13, 13), (37, 37), (101, 101), (9, 4), (15, 23), (16, 16)]
        for h, w in shapes:
            for pattern in (
                np.zeros((h, w), bool),
                np.ones((h, w), bool),
                rng.random((h, w)) > 0.45,
            ):
                packed = pack_mask(pattern)
                self.assertEqual(packed["mask_height"], h)
                self.assertEqual(packed["mask_width"], w)
                self.assertEqual(packed["mask_encoding_version"], "packbits_v1")
                self.assertEqual(packed["mask_bit_order"], "big")
                self.assertEqual(packed["foreground_pixel_count"], int(pattern.sum()))
                raw_bytes = packed["mask_packed"]
                self.assertIsInstance(raw_bytes, bytes)
                self.assertEqual(len(raw_bytes), (h * w + 7) // 8)
                self.assertEqual(
                    packed["mask_packed_sha256"],
                    hashlib.sha256(raw_bytes).hexdigest(),
                )
                rem = (h * w) % 8
                if rem:
                    unused_mask = (1 << (8 - rem)) - 1
                    self.assertEqual(raw_bytes[-1] & unused_mask, 0)

                unpacked = unpack_mask(
                    raw_bytes,
                    h,
                    w,
                    expected_sha256=packed["mask_packed_sha256"],
                    expected_fg_count=packed["foreground_pixel_count"],
                )
                self.assertEqual(unpacked.dtype, bool)
                np.testing.assert_array_equal(unpacked, pattern)

        # Invalid input shapes to pack_mask
        with self.assertRaises(ValueError):
            pack_mask(np.zeros((4,), bool))
        with self.assertRaises(ValueError):
            pack_mask(np.zeros((0, 4), bool))

        # Trailing padding-bit corruption detection on non-div-by-8 shape (7x7 => 49 bits => rem=1)
        m7 = np.ones((7, 7), bool)
        p7 = pack_mask(m7)
        corrupt_tail = bytearray(p7["mask_packed"])
        corrupt_tail[-1] |= 0x01  # flip lowest unused padding bit
        with self.assertRaises(ValueError):
            unpack_mask(bytes(corrupt_tail), 7, 7)

        # SHA-256 mismatch detection
        with self.assertRaises(ValueError):
            unpack_mask(p7["mask_packed"], 7, 7, expected_sha256="f" * 64)

        # Pixel-count mismatch detection
        with self.assertRaises(ValueError):
            unpack_mask(p7["mask_packed"], 7, 7, expected_fg_count=48)

        # Wrong byte length, bit order, encoding version
        with self.assertRaises(ValueError):
            unpack_mask(p7["mask_packed"][:-1], 7, 7)
        with self.assertRaises(ValueError):
            unpack_mask(p7["mask_packed"], 7, 7, bit_order="little")
        with self.assertRaises(ValueError):
            unpack_mask(p7["mask_packed"], 7, 7, encoding_version="packbits_v0")

    def test_black_foreground_preservation_and_loader(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rgb = np.full((12, 12, 3), 180, np.uint8)
            # Inside Fixture mask (2:9, 3:6), place genuine (0, 0, 0) pixels
            rgb[3:6, 4:5] = 0
            rgb[2, 3] = 0
            box = dict(
                instance_id="blk__box_00",
                idx=0,
                raw=[3, 2, 6, 9],
                xy=[3, 2, 6, 9],
                corrected=False,
                truncated=False,
            )
            src = dict(
                source_image_id="blk",
                split="validation",
                wnid="n01440764",
                boxes=[box],
                sha="1" * 64,
                dhash="2" * 16,
                warning=False,
                corrected=False,
            )
            rec, mask_packed = extract(
                Fixture(), root, rgb, src, box, {"n01440764": [0, "tench"]}, run_id="run_blk"
            )
            self.assertIsNotNone(mask_packed)
            m = rec["meta"]
            self.assertEqual(m["schema_version"], "1.3.0")
            self.assertEqual(m["storage_layout"], "native_tight_rect_v1")
            self.assertEqual(m["foreground_pixel_count"], 21)
            self.assertEqual(m["expanded_mask_area_px"], 21)
            self.assertEqual((m["stored_height"], m["stored_width"]), (m["crop_h"], m["crop_w"]))
            self.assertIsNone(m["canvas_size"])

            record_for_loader = {**m, "mask_packed": mask_packed}
            loaded_rgb, loaded_mask = load_instance_rgb_and_mask(root, record_for_loader, verify_hashes=True)
            self.assertEqual(loaded_rgb.shape, (m["crop_h"], m["crop_w"], 3))
            self.assertEqual(loaded_mask.shape, (m["crop_h"], m["crop_w"]))
            self.assertEqual(int(loaded_mask.sum()), 21)
            # Background outside mask is strictly zero
            self.assertFalse(loaded_rgb[~loaded_mask].any())

            # Reconstruct native mask and verify exact foreground RGB match including (0, 0, 0)
            native = reconstruct_native_mask(
                loaded_mask,
                m["orig_height"],
                m["orig_width"],
                m["crop_y0"],
                m["crop_x0"],
                m["crop_h"],
                m["crop_w"],
                m["pad_top"],
                m["pad_left"],
            )
            np.testing.assert_array_equal(loaded_rgb[loaded_mask], rgb[native])
            # Explicitly confirm genuine black pixels remained True in loaded_mask
            self.assertTrue(native[3:6, 4:5].all())
            self.assertTrue(native[2, 3])

            # Hash tampering caught by loader
            (root / m["final_image_path"]).write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                load_instance_rgb_and_mask(root, record_for_loader, verify_hashes=True)

            # Empty record rejected by loader
            with self.assertRaises(ValueError):
                load_instance_rgb_and_mask(root, {**m, "mask_packed": None})

    def test_reconstruct_native_mask_and_empty_handling(self):
        # Asymmetric mask with disconnected components in non-square source image
        orig_h, orig_w = 19, 25
        rng = np.random.default_rng(7)
        source_rgb = rng.integers(1, 255, size=(orig_h, orig_w, 3), dtype=np.uint8)
        source_rgb[5, 8] = 0  # genuine black pixel
        expected_native = np.zeros((orig_h, orig_w), bool)
        expected_native[3:7, 6:10] = True
        expected_native[10:15, 18:22] = True
        expected_native[4, 7] = False  # internal hole

        (cx0, cy0, cx1, cy1), rgba = crop(source_rgb, expected_native)
        centred_rgb, centred_mask, (pad_top, pad_bot, pad_left, pad_right) = centre(rgba)
        packed = pack_mask(centred_mask)
        unpacked = unpack_mask(
            packed["mask_packed"],
            packed["mask_height"],
            packed["mask_width"],
            expected_sha256=packed["mask_packed_sha256"],
            expected_fg_count=packed["foreground_pixel_count"],
        )
        reconstructed = reconstruct_native_mask(
            unpacked,
            orig_h,
            orig_w,
            cy0,
            cx0,
            cy1 - cy0,
            cx1 - cx0,
            pad_top,
            pad_left,
        )
        np.testing.assert_array_equal(reconstructed, expected_native)
        np.testing.assert_array_equal(source_rgb[reconstructed], centred_rgb[unpacked])

        # Padding corruption detection in reconstruct_native_mask
        bad_centred = unpacked.copy()
        if pad_left > 0:
            bad_centred[0, 0] = True
            with self.assertRaises(ValueError):
                reconstruct_native_mask(
                    bad_centred, orig_h, orig_w, cy0, cx0, cy1 - cy0, cx1 - cx0, pad_top, pad_left
                )

        # Out-of-bounds crop detection
        with self.assertRaises(ValueError):
            reconstruct_native_mask(unpacked, orig_h, orig_w, cy0, cx0 + 100, cy1 - cy0, cx1 - cx0, pad_top, pad_left)

        # Empty mask handling in extract & verify
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            box = dict(
                instance_id="emp__box_00",
                idx=0,
                raw=[2, 2, 8, 8],
                xy=[2, 2, 8, 8],
                corrected=False,
                truncated=False,
            )
            src = dict(
                source_image_id="emp",
                split="validation",
                wnid="n01440764",
                boxes=[box],
                sha="3" * 64,
                dhash="4" * 16,
                warning=False,
                corrected=False,
            )
            rec, mask_packed = extract(
                FixtureEmpty(), root, np.zeros((12, 12, 3), np.uint8), src, box, {"n01440764": [0, "tench"]}, run_id="run_emp"
            )
            self.assertIsNone(mask_packed)
            m = rec["meta"]
            self.assertEqual(m["expanded_mask_area_px"], 0)
            self.assertEqual(m["foreground_pixel_count"], 0)
            self.assertEqual(m["background_pixel_count"], 0)
            self.assertEqual(m["qc_status"], "REJECTED")
            self.assertEqual(m["disposition"], "REJECTED")
            for k in (
                "crop_bbox_xyxy",
                "crop_x0",
                "crop_y0",
                "crop_w",
                "crop_h",
                "canvas_size",
                "pad_top",
                "pad_bottom",
                "pad_left",
                "pad_right",
                "dx",
                "dy",
                "final_image_path",
                "final_image_sha256",
                "mask_height",
                "mask_width",
                "mask_packed_sha256",
            ):
                self.assertIsNone(m[k], f"Expected {k} to be None for empty mask")
            self.assertEqual(rec["files"], {})
            self.assertFalse((root / "images").exists())
            verify(root, rec, None)

            # Bidirectional empty-vs-nonempty consistency
            with self.assertRaises(ValueError):
                verify(root, rec, b"\x00")

    def test_c2_and_dilation_invariants_in_extract(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rgb = np.full((16, 16, 3), 120, np.uint8)
            box = dict(
                instance_id="mul__box_00",
                idx=0,
                raw=[4, 4, 10, 12],
                xy=[4, 4, 10, 12],
                corrected=False,
                truncated=False,
            )
            src = dict(
                source_image_id="mul",
                split="train",
                wnid="n01440764",
                boxes=[box],
                sha="5" * 64,
                dhash="6" * 16,
                warning=False,
                corrected=False,
            )
            rec, mask_packed = extract(
                FixtureMulti(),
                root,
                rgb,
                src,
                box,
                {"n01440764": [0, "tench"]},
                run_id="run_mul",
                filtering_strategy="C2",
            )
            m = rec["meta"]
            self.assertEqual(m["connected_component_count"], 2)
            self.assertEqual(len(m["accepted_component_ids"]), 1)
            self.assertEqual(len(m["rejected_component_ids"]), 1)
            self.assertEqual(m["raw_mask_area_px"], 48 + 4)
            self.assertEqual(m["component_filtered_mask_area_px"], 48)
            self.assertEqual(m["expanded_mask_area_px"], 48)
            self.assertEqual(m["boundary_expansion_radius_px"], 0)
            self.assertEqual(m["crop_w"], 6)
            self.assertEqual(m["crop_h"], 8)
            self.assertEqual(m["schema_version"], "1.3.0")
            self.assertEqual(m["storage_layout"], "native_tight_rect_v1")
            self.assertEqual(m["stored_height"], 8)
            self.assertEqual(m["stored_width"], 6)
            self.assertEqual(m["mask_height"], 8)
            self.assertEqual(m["mask_width"], 6)
            for sq_key in ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right", "dx", "dy"):
                self.assertIsNone(m[sq_key])
            self.assertEqual(m["foreground_pixel_count"], 48)
            self.assertEqual(m["background_pixel_count"], 0)
            self.assertIsNotNone(mask_packed)
            verify(root, rec, mask_packed)

            # Explicit schema_version="1.2.0" legacy compatibility in extract & verify
            rec12, mask12 = extract(
                FixtureMulti(), root / "v12", rgb, src, box, {"n01440764": [0, "tench"]},
                run_id="run_mul12", schema_version="1.2.0", filtering_strategy="C2",
            )
            m12 = rec12["meta"]
            self.assertEqual(m12["schema_version"], "1.2.0")
            self.assertEqual(m12["canvas_size"], 8)
            self.assertEqual((m12["pad_top"], m12["pad_left"]), (0, 1))
            self.assertEqual(m12["background_pixel_count"], 64 - 48)
            verify(root / "v12", rec12, mask12)
            # No forbidden intermediate files created
            for forbidden in ("masks", "foregrounds", "components"):
                self.assertFalse((root / forbidden).exists())

            # Non-empty rec must reject None mask_packed in verify
            with self.assertRaises(ValueError):
                verify(root, rec, None)

    def test_review_reconstructed_masks_and_empty_preservation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rgb = np.full((12, 12, 3), 200, np.uint8)
            b0 = dict(instance_id="r__box_00", idx=0, raw=[3, 2, 6, 9], xy=[3, 2, 6, 9], corrected=False, truncated=False)
            b1 = dict(instance_id="r__box_01", idx=1, raw=[3, 2, 6, 9], xy=[3, 2, 6, 9], corrected=False, truncated=False)
            b2 = dict(instance_id="r__box_02", idx=2, raw=[3, 2, 6, 8], xy=[3, 2, 6, 9], corrected=False, truncated=False)
            b3 = dict(instance_id="r__box_03", idx=3, raw=[3, 2, 6, 9], xy=[3, 2, 6, 9], corrected=False, truncated=False)
            src = dict(
                source_image_id="r",
                split="validation",
                wnid="n01440764",
                boxes=[b0, b1, b2, b3],
                sha="7" * 64,
                dhash="8" * 16,
                warning=False,
                corrected=False,
            )
            classes = {"n01440764": [0, "tench"]}
            r0 = extract(Fixture(), root, rgb, src, b0, classes, run_id="run_r")
            r1 = extract(Fixture(), root, rgb, src, b1, classes, run_id="run_r")
            r2 = extract(Fixture(), root, rgb, src, b2, classes, run_id="run_r")
            r3 = extract(FixtureEmpty(), root, rgb, src, b3, classes, run_id="run_r")

            # Remove all disk PNGs temporarily? No — review() must work strictly from memory + packed masks
            pairs = review([r0, r1, r2, r3], near=False, quarantine=False)
            decisions = {(p[0], p[1]): p[-1] for p in pairs}
            self.assertEqual(decisions[("r__box_01", "r__box_00")], "confirmed")
            self.assertEqual(decisions[("r__box_02", "r__box_00")], "unresolved")
            self.assertEqual(decisions[("r__box_03", "r__box_00")], "unresolved")
            self.assertEqual(r0[0]["meta"]["disposition"], "FLAGGED_FOR_REVIEW")
            self.assertEqual(r1[0]["meta"]["disposition"], "duplicate")
            self.assertEqual(r2[0]["meta"]["disposition"], "FLAGGED_FOR_REVIEW")
            # Empty-mask instance strictly preserves REJECTED despite overlapping box and duplicate candidacy
            self.assertEqual(r3[0]["meta"]["qc_status"], "REJECTED")
            self.assertEqual(r3[0]["meta"]["disposition"], "REJECTED")

            # Even with near=True, quarantine=True, empty-mask remains REJECTED
            r3_solo = extract(FixtureEmpty(), root, rgb, src, b3, classes, run_id="run_r2")
            review([r3_solo], near=True, quarantine=True)
            self.assertEqual(r3_solo[0]["meta"]["qc_status"], "REJECTED")
            self.assertEqual(r3_solo[0]["meta"]["disposition"], "REJECTED")

    def test_metadata_schema_v1_3_and_v1_2(self):
        schema_path = REPO_ROOT / "configs" / "METADATA_SCHEMA.json"
        self.assertTrue(schema_path.is_file(), f"Missing {schema_path}")
        raw = json.loads(schema_path.read_text(encoding="utf8"))
        self.assertEqual(raw["schema_version"], "1.3.0")
        self.assertEqual(raw["tables"]["metadata"]["field_count"], 85)
        tables, loaded = load_schema()
        self.assertEqual(loaded, raw)
        self.assertEqual(set(tables), {"metadata", "bbox_source_manifest", "bbox_bounding_box_manifest"})
        for name, schema in tables.items():
            self.assertEqual(len(schema), raw["tables"][name]["field_count"])
            self.assertEqual(len(schema.names), len(set(schema.names)))
        self.assertEqual(META.field("storage_layout").type, pa.string())
        self.assertFalse(META.field("storage_layout").nullable)
        self.assertTrue(META.field("stored_height").nullable)
        self.assertTrue(META.field("stored_width").nullable)
        self.assertTrue(META.field("canvas_size").nullable)
        self.assertEqual(META.field("mask_packed").type, pa.binary())
        self.assertTrue(META.field("mask_packed").nullable)
        self.assertFalse(META.field("active_membership").nullable)
        for key in OBSOLETE_V11_FIELDS:
            self.assertNotIn(key, META.names)
        # Backward-compatible schema 1.2.0 retains 82 fields
        tables_12, spec_12 = load_schema(schema_version="1.2.0")
        self.assertEqual(spec_12["schema_version"], "1.2.0")
        self.assertEqual(len(tables_12["metadata"]), 82)
        self.assertNotIn("storage_layout", tables_12["metadata"].names)

    def test_audit_compaction_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            src_img_dir = tmp / "src_imgs"
            src_xml_dir = tmp / "src_xml"
            smoke_labels = tmp / "labels.csv"
            dest = tmp / "out"
            smoke_root = dest / "smoke-v1.2"
            a = smoke_root / "ImageNet-BBox"
            b = smoke_root / "ImageNet-Instance-Foreground"

            wnid = "n01440764"
            sids = ["ILSVRC2012_val_00000001", "ILSVRC2012_val_00000002"]
            rgb1 = np.full((16, 16, 3), 150, np.uint8)
            rgb1[5:9, 5:9] = 0  # genuine black pixels inside box [4, 4, 10, 12]
            rgb2 = np.full((16, 16, 3), 200, np.uint8)
            _write_test_jpeg_and_xml(src_img_dir / f"{sids[0]}.JPEG", src_xml_dir / f"{sids[0]}.xml", sids[0], wnid, rgb1, [(4, 4, 10, 12)])
            _write_test_jpeg_and_xml(src_img_dir / f"{sids[1]}.JPEG", src_xml_dir / f"{sids[1]}.xml", sids[1], wnid, rgb2, [(4, 4, 10, 12)])
            with smoke_labels.open("w", newline="", encoding="utf8") as f:
                w = csv.writer(f)
                w.writerow(["image_id", "wnid"])
                for sid in sids:
                    w.writerow([sid, wnid])

            cfg = {
                "destination": str(dest),
                "train_images": str(tmp / "unused_tr_img"),
                "train_xml": str(tmp / "unused_tr_xml"),
                "validation_images": str(tmp / "unused_val_img"),
                "validation_xml": str(src_xml_dir),
                "devkit": str(tmp / "unused_devkit"),
                "weights": str(tmp / "unused_weights"),
                "repo": str(tmp / "unused_repo"),
                "smoke_images": str(src_img_dir),
                "smoke_labels": str(smoke_labels),
                "smoke_ids": sids,
                "schema_version": "1.2.0",
                "preprocessing_version": "1.2",
                "schema_path": str(REPO_ROOT / "configs" / "METADATA_SCHEMA.json"),
                "parquet_compression": "zstd",
                "diagnostic_mode": False,
                "reproducibility": {"master_seed": 42},
            }

            class MockModels:
                def __init__(self, *args, **kwargs):
                    self.calls = 0

                def encode(self, rgb):
                    pass

                def predict(self, box):
                    self.calls += 1
                    return FixtureMulti().predict(box)

                def features(self, rgb, lab, order):
                    return FixtureMulti().features(rgb, lab, order)

            smoke_root.mkdir(parents=True, exist_ok=True)
            db = _init_state_db(smoke_root / "state.sqlite")
            try:
                prov = _make_prov(smoke_root, run_id="run_smoke_deadbeef1234", smoke=True)

                # 1) Run full pipeline with MockModels
                mock_instances = []

                def make_mock(*args, **kwargs):
                    m = MockModels(*args, **kwargs)
                    mock_instances.append(m)
                    return m

                with patch.object(build, "Models", side_effect=make_mock):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))

                # Verify JSON serializability, no forbidden files, ZSTD metadata.parquet, schema & splits
                ann = b / "annotations"
                pq_path = ann / "metadata.parquet"
                self.assertTrue(pq_path.is_file())
                self.assertFalse((ann / "final_image_manifest.parquet").exists())
                self.assertTrue((ann / "metadata_schema.json").is_file())
                self.assertTrue((b / "reports/contact.png").is_file())
                self.assertTrue((b / "reports/STORAGE_ESTIMATE.json").is_file())
                with Image.open(b / "reports/contact.png") as cimg:
                    self.assertEqual(cimg.format, "PNG")
                    self.assertEqual(cimg.size[0], 800)

                with pq.ParquetFile(pq_path) as pf:
                    self.assertEqual(pf.metadata.num_rows, 2)
                    self.assertEqual(len(pf.schema_arrow), 82)
                    self.assertEqual(pf.metadata.row_group(0).column(0).compression, "ZSTD")
                    table = pf.read()
                del pf
                self.assertEqual(table.schema.names, META_V12.names)
                for row_dict in table.to_pylist():
                    self.assertEqual(row_dict["run_id"], "run_smoke_deadbeef1234")
                    self.assertEqual(row_dict["schema_version"], "1.2.0")
                    self.assertEqual(row_dict["preprocessing_version"], "1.2")
                    self.assertIsNotNone(row_dict["mask_packed"])
                    loaded_rgb, loaded_mask = load_instance_rgb_and_mask(b, row_dict, verify_hashes=True)
                    self.assertEqual(int(loaded_mask.sum()), row_dict["foreground_pixel_count"])
                    self.assertFalse(loaded_rgb[~loaded_mask].any())

                # Splits drop mask column
                with (b / "splits/validation.csv").open(newline="", encoding="utf8") as f:
                    header = next(csv.reader(f))
                self.assertEqual(header, ["instance_id", "wnid", "image"])

                # Forbidden permanent artifacts absent everywhere
                for forbidden in ("masks", "foregrounds", "components/embeddings"):
                    self.assertFalse((b / forbidden).exists())
                self.assertFalse((smoke_root / "rehydrate_masks.sqlite").exists())
                self.assertEqual(list(smoke_root.rglob("*.part")), [])

                # Post-audit SQLite compaction cleared mask_packed BLOBs
                null_blobs = db.execute("SELECT COUNT(*) FROM instances WHERE mask_packed IS NOT NULL").fetchone()[0]
                self.assertEqual(null_blobs, 0)

                # 2) Post-compaction resume MUST re-hydrate from metadata.parquet with ZERO model inference
                mock_instances.clear()
                with patch.object(build, "Models", side_effect=make_mock):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))
                self.assertEqual(len(mock_instances), 0, "Resume after compaction should reuse all instances without instantiating Models")
                self.assertFalse((smoke_root / "rehydrate_masks.sqlite").exists())
                self.assertEqual(db.execute("SELECT COUNT(*) FROM instances WHERE mask_packed IS NOT NULL").fetchone()[0], 0)

                # 3) Interrupted / missing instance recovery: delete one instance row and verify clean re-extraction + compaction
                db.execute("DELETE FROM instances WHERE id = ?", (f"{sids[1]}__box_00",))
                db.commit()
                with patch.object(build, "Models", side_effect=make_mock):
                    build.run(cfg, True, smoke_root, a, b, db, dict(prov))
                self.assertEqual(len(mock_instances), 1)
                self.assertEqual(mock_instances[0].calls, 1)
                with pq.ParquetFile(pq_path) as pf2:
                    self.assertEqual(pf2.metadata.num_rows, 2)
                del pf2
                self.assertEqual(db.execute("SELECT COUNT(*) FROM instances WHERE mask_packed IS NOT NULL").fetchone()[0], 0)
            finally:
                db.close()

    def test_audit_compaction_and_resume_v13(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            src_img_dir = tmp / "src_imgs"
            src_xml_dir = tmp / "src_xml"
            smoke_labels = tmp / "labels.csv"
            dest = tmp / "out"
            smoke_root = dest / "smoke-v1.3"
            a = smoke_root / "ImageNet-BBox"
            b = smoke_root / "ImageNet-Instance-Foreground"

            wnid = "n01440764"
            sids = ["ILSVRC2012_val_00000001", "ILSVRC2012_val_00000002"]
            rgb1 = np.full((16, 16, 3), 150, np.uint8)
            rgb1[5:9, 5:9] = 0
            rgb2 = np.full((16, 16, 3), 200, np.uint8)
            _write_test_jpeg_and_xml(src_img_dir / f"{sids[0]}.JPEG", src_xml_dir / f"{sids[0]}.xml", sids[0], wnid, rgb1, [(4, 4, 10, 12)])
            _write_test_jpeg_and_xml(src_img_dir / f"{sids[1]}.JPEG", src_xml_dir / f"{sids[1]}.xml", sids[1], wnid, rgb2, [(4, 4, 10, 12)])
            with smoke_labels.open("w", newline="", encoding="utf8") as f:
                w = csv.writer(f)
                w.writerow(["image_id", "wnid"])
                for sid in sids:
                    w.writerow([sid, wnid])

            cfg = {
                "destination": str(dest),
                "train_images": str(tmp / "unused_tr_img"),
                "train_xml": str(tmp / "unused_tr_xml"),
                "validation_images": str(tmp / "unused_val_img"),
                "validation_xml": str(src_xml_dir),
                "devkit": str(tmp / "unused_devkit"),
                "weights": str(tmp / "unused_weights"),
                "repo": str(tmp / "unused_repo"),
                "smoke_images": str(src_img_dir),
                "smoke_labels": str(smoke_labels),
                "smoke_ids": sids,
                "smoke_dir": "smoke-v1.3",
                "schema_version": "1.3.0",
                "preprocessing_version": "1.2",
                "schema_path": str(REPO_ROOT / "configs" / "METADATA_SCHEMA.json"),
                "parquet_compression": "zstd",
                "diagnostic_mode": False,
                "reproducibility": {"master_seed": 42},
            }

            class MockModels:
                def __init__(self, *args, **kwargs):
                    self.calls = 0

                def encode(self, rgb):
                    pass

                def predict(self, box):
                    self.calls += 1
                    return FixtureMulti().predict(box)

                def features(self, rgb, lab, order):
                    return FixtureMulti().features(rgb, lab, order)

            smoke_root.mkdir(parents=True, exist_ok=True)
            db = _init_state_db(smoke_root / "state.sqlite")
            prov = {**_make_prov(smoke_root, run_id="run_smoke_v13deadbeef0", smoke=True), "schema_version": "1.3.0"}

            mock_instances = []

            def make_mock(*args, **kwargs):
                m = MockModels(*args, **kwargs)
                mock_instances.append(m)
                return m

            with patch.object(build, "Models", side_effect=make_mock):
                build.run(cfg, True, smoke_root, a, b, db, dict(prov))

            pq_path = b / "annotations" / "metadata.parquet"
            self.assertTrue((b / "reports" / "RECTANGULAR_CROP_VERIFICATION.csv").is_file())
            with pq.ParquetFile(pq_path) as pf:
                self.assertEqual(pf.metadata.num_rows, 2)
                self.assertEqual(len(pf.schema_arrow), 85)
                table = pf.read()
            del pf
            self.assertEqual(table.schema.names, META.names)
            for row_dict in table.to_pylist():
                self.assertEqual(row_dict["schema_version"], "1.3.0")
                self.assertEqual(row_dict["storage_layout"], "native_tight_rect_v1")
                self.assertEqual((row_dict["stored_height"], row_dict["stored_width"]), (8, 6))
                for sq_key in ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right", "dx", "dy"):
                    self.assertIsNone(row_dict[sq_key])
                loaded_rgb, loaded_mask = load_instance_rgb_and_mask(b, row_dict, verify_hashes=True)
                self.assertEqual(loaded_rgb.shape, (8, 6, 3))
                self.assertEqual(loaded_mask.shape, (8, 6))
                self.assertFalse(loaded_rgb[~loaded_mask].any())
                src_rgb = decode((a / row_dict["bbox_image_path"]).read_bytes())[0]
                payload = row_dict.pop("mask_packed")
                check_pixels(b, src_rgb, {"meta": row_dict}, payload)

            mock_instances.clear()
            with patch.object(build, "Models", side_effect=make_mock):
                build.run(cfg, True, smoke_root, a, b, db, dict(prov))
            self.assertEqual(len(mock_instances), 0)
            db.close()

    def test_diagnose_instance_and_estimate_storage(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            rgb = np.full((16, 16, 3), 100, np.uint8)
            box = dict(instance_id="diag__box_00", idx=0, raw=[4, 4, 10, 12], xy=[4, 4, 10, 12], corrected=False, truncated=False)
            src = dict(source_image_id="diag", split="validation", wnid="n01440764", boxes=[box], sha="9" * 64, dhash="a" * 16, warning=False, corrected=False)
            classes = {"n01440764": [0, "tench"]}

            # Non-empty diagnostic output (default schema 1.3.0 tight rect, explicit C2)
            out_dir = tmp / "diag_out"
            inst_dir = diagnose_instance(
                FixtureMulti(), rgb, src, box, classes, out_dir, filtering_strategy="C2"
            )
            self.assertEqual(inst_dir, out_dir / "diag__box_00")
            for rel in (
                "masks/raw.png",
                "masks/component_filtered.png",
                "masks/boundary_expanded.png",
                "masks/final_mask.png",
                "foregrounds/raw.png",
                "foregrounds/component_filtered.png",
                "foregrounds/boundary_expanded.png",
                "final_rgb.png",
                "components/components.csv",
                "components/embeddings.npz",
                "diagnostic_summary.json",
            ):
                self.assertTrue((inst_dir / rel).is_file(), f"Missing diagnostic file {rel}")
            summary = json.loads((inst_dir / "diagnostic_summary.json").read_text(encoding="utf8"))
            self.assertFalse(summary["empty_mask"])
            self.assertEqual(summary["schema_version"], "1.3.0")
            self.assertEqual(summary["storage_layout"], "native_tight_rect_v1")
            self.assertEqual((summary["stored_height"], summary["stored_width"]), (8, 6))
            with Image.open(inst_dir / "final_rgb.png") as diag_im:
                self.assertEqual(diag_im.size, (6, 8))

            # Empty-mask diagnostic must succeed cleanly without Empty foreground crash
            rgb_empty = np.full((12, 12, 3), 100, np.uint8)
            emp_dir = diagnose_instance(
                FixtureEmpty(), rgb_empty, src, box, classes, tmp / "diag_empty", filtering_strategy="C2"
            )
            for rel in (
                "masks/raw.png",
                "masks/component_filtered.png",
                "masks/boundary_expanded.png",
                "components/components.csv",
                "diagnostic_summary.json",
            ):
                self.assertTrue((emp_dir / rel).is_file(), f"Missing empty diagnostic file {rel}")
            emp_summary = json.loads((emp_dir / "diagnostic_summary.json").read_text(encoding="utf8"))
            self.assertTrue(emp_summary["empty_mask"])
            self.assertFalse((emp_dir / "final_rgb.png").exists())

            # Production config defaults (C0 + D_adapt, v1.3)
            prod_cfg = yaml.safe_load((REPO_ROOT / "configs" / "production.yaml").read_text(encoding="utf8"))
            self.assertFalse(prod_cfg["diagnostic_mode"])
            self.assertEqual(prod_cfg["schema_version"], "1.3.0")
            self.assertEqual(prod_cfg["smoke_dir"], "smoke-v1.3-c0")
            self.assertEqual(prod_cfg["preprocessing_version"], "1.3")
            self.assertEqual(prod_cfg["component_filtering_strategy"], "C0")
            self.assertEqual(prod_cfg["boundary_expansion_strategy"], "D_adapt")
            self.assertEqual(prod_cfg["parquet_compression"], "zstd")

            # Storage estimator works even when destination subdir does not exist yet
            est_cfg = dict(prod_cfg)
            est_cfg["destination"] = str(tmp / "nonexistent_parent" / "osr_out")
            est = estimate_storage(est_cfg, smoke=False)
            comp = est.get("components", est)
            for key in EXPECTED_STORAGE_COMPONENTS:
                self.assertIn(key, comp)
                self.assertGreaterEqual(comp[key], 0)
            self.assertIn("steady_state_permanent_bytes", est)
            self.assertIn("peak_simultaneous_disk_bytes", est)
            self.assertIn("available_disk_bytes", est)
            self.assertIn("fits_on_destination", est)
            self.assertIn("reduction_vs_v1_1", est)
            self.assertGreater(est["available_disk_bytes"], 0)

            # CLI --estimate-storage must run without GPU/weights/repo
            cli_cfg_path = tmp / "cli_cfg.yaml"
            cli_cfg_path.write_text(yaml.safe_dump(est_cfg), encoding="utf8")
            proc = subprocess.run(
                [sys.executable, "src/build.py", "--config", str(cli_cfg_path), "--estimate-storage"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            cli_est = json.loads(proc.stdout)
            cli_comp = cli_est.get("components", cli_est)
            for key in EXPECTED_STORAGE_COMPONENTS:
                self.assertIn(key, cli_comp)

    def test_inventory_annotations_counts_and_tar_safety(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            xml_tar = tmp / "train_xml.tar.gz"
            xml_valid_multi = (
                "<annotation><filename>n01440764_1.JPEG</filename>"
                "<size><width>100</width><height>80</height></size>"
                "<object><name>n01440764</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>60</ymax></bndbox></object>"
                "<object><name>n01440764</name><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>40</xmax><ymax>50</ymax></bndbox></object>"
                "<object><name>n02000001</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>"
                "<object><name>n01440764</name><bndbox><xmin>30</xmin><ymin>10</ymin><xmax>30</xmax><ymax>40</ymax></bndbox></object>"
                "<object><name>n01440764</name><bndbox><xmin>abc</xmin><ymin>10</ymin><xmax>40</xmax><ymax>40</ymax></bndbox></object>"
                "</annotation>"
            )
            xml_excluded_no_valid = (
                "<annotation><filename>n01440764_2.JPEG</filename>"
                "<size><width>100</width><height>80</height></size>"
                "<object><name>n02000001</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>"
                "<object><name>n01440764</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>"
                "</annotation>"
            )
            xml_second_class = (
                "<annotation><filename>n01443537_1.JPEG</filename>"
                "<size><width>50</width><height>50</height></size>"
                "<object><name>n01443537</name><bndbox><xmin>2</xmin><ymin>2</ymin><xmax>25</xmax><ymax>25</ymax></bndbox></object>"
                "</annotation>"
            )
            with tarfile.open(xml_tar, "w:gz") as tf:
                for rel, payload in (
                    ("Annotation/n01440764/n01440764_1.xml", xml_valid_multi.encode("utf8")),
                    ("Annotation/n01440764/n01440764_2.xml", xml_excluded_no_valid.encode("utf8")),
                    ("Annotation/n01443537/n01443537_1.xml", xml_second_class.encode("utf8")),
                ):
                    info = tarfile.TarInfo(rel)
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))

            classes_set = {"n01440764", "n01443537", "n02000001"}
            classes_map = {w: [i, w] for i, w in enumerate(sorted(classes_set), 1)}
            res_set = inventory_annotations(xml_tar, classes_set, "train")
            res_map = inventory_annotations(xml_tar, classes_map, "train")
            self.assertEqual(res_set, res_map)
            self.assertEqual(res_set["total_xml_files"], 3)
            self.assertEqual(res_set["candidate_eligible_images"], 2)
            self.assertEqual(res_set["candidate_excluded_images"], 1)
            self.assertEqual(res_set["candidate_valid_boxes"], 3)
            self.assertEqual(res_set["candidate_mismatched_label_objects"], 2)
            self.assertEqual(res_set["candidate_invalid_box_objects"], 3)
            self.assertEqual(
                res_set["candidate_rejected_objects"],
                res_set["candidate_mismatched_label_objects"] + res_set["candidate_invalid_box_objects"],
            )
            self.assertEqual(res_set["exclusion_reasons"], {"NO_VALID_TARGET": 1})
            self.assertEqual(res_set["candidate_wnid_counts"], {"n01440764": 1, "n01443537": 1})
            self.assertEqual(res_set["candidate_wnid_box_counts"], {"n01440764": 2, "n01443537": 1})

            # Unsafe path traversal and symlink members must be rejected
            bad_path_tar = tmp / "bad_path.tar.gz"
            with tarfile.open(bad_path_tar, "w:gz") as tf:
                payload = xml_second_class.encode("utf8")
                info = tarfile.TarInfo("../evil.xml")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            with self.assertRaises(ValueError):
                inventory_annotations(bad_path_tar, classes_set, "train")

            bad_sym_tar = tmp / "bad_sym.tar.gz"
            with tarfile.open(bad_sym_tar, "w:gz") as tf:
                sym = tarfile.TarInfo("link.xml")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "/etc/passwd"
                tf.addfile(sym)
            with self.assertRaises(ValueError):
                inventory_annotations(bad_sym_tar, classes_set, "train")

    def test_inventory_inputs_devkit_extraction_and_reconciliation(self):
        def make_synsets(wnid_overrides: dict[int, str] | None = None) -> np.ndarray:
            dtype = np.dtype([("ILSVRC2012_ID", "O"), ("WNID", "O"), ("num_children", "O")])
            rows = []
            for idx in range(1, 1001):
                wnid = (wnid_overrides or {}).get(idx, f"n{idx:08d}")
                rows.append((idx, wnid, 0))
            return np.array(rows, dtype=dtype)

        def write_tar_gz(path: Path, members: list[tuple[str, bytes]]) -> str:
            with tarfile.open(path, "w:gz") as tf:
                for name, data in members:
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
            return hashlib.md5(path.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            mat_buf = io.BytesIO()
            savemat(mat_buf, {"synsets": make_synsets()})
            mat_bytes = mat_buf.getvalue()
            gt_lines = [str(1 if i == 1 else (2 if i == 2 else 3)) for i in range(1, 50001)]
            gt_bytes = ("\n".join(gt_lines) + "\n").encode("utf8")

            devkit_tar = tmp / "ILSVRC2012_devkit_t12.tar.gz"
            devkit_md5 = write_tar_gz(
                devkit_tar,
                [
                    ("ILSVRC2012_devkit_t12/data/meta.mat", mat_bytes),
                    ("ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt", gt_bytes),
                ],
            )

            tr_xml_1 = (
                "<annotation><filename>n00000001_10.JPEG</filename>"
                "<size><width>40</width><height>40</height></size>"
                "<object><name>n00000001</name><bndbox><xmin>2</xmin><ymin>2</ymin><xmax>20</xmax><ymax>20</ymax></bndbox></object>"
                "<object><name>n00000002</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>15</xmax><ymax>15</ymax></bndbox></object>"
                "<object><name>n00000001</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>10</xmax><ymax>20</ymax></bndbox></object>"
                "</annotation>"
            ).encode("utf8")
            tr_xml_2 = (
                "<annotation><filename>n00000001_11.JPEG</filename>"
                "<size><width>40</width><height>40</height></size>"
                "<object><name>n00000002</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>"
                "</annotation>"
            ).encode("utf8")
            val_xml_1 = (
                "<annotation><filename>ILSVRC2012_val_00000001.JPEG</filename>"
                "<size><width>50</width><height>50</height></size>"
                "<object><name>n00000001</name><bndbox><xmin>4</xmin><ymin>4</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object>"
                "<object><name>n00000001</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>25</xmax><ymax>25</ymax></bndbox></object>"
                "</annotation>"
            ).encode("utf8")
            val_xml_2 = (
                "<annotation><filename>ILSVRC2012_val_00000002.JPEG</filename>"
                "<size><width>50</width><height>50</height></size>"
                "<object><name>n00000001</name><bndbox><xmin>4</xmin><ymin>4</ymin><xmax>20</xmax><ymax>20</ymax></bndbox></object>"
                "</annotation>"
            ).encode("utf8")

            train_xml_tar = tmp / "ILSVRC2012_bbox_train_v2.tar.gz"
            train_xml_md5 = write_tar_gz(
                train_xml_tar,
                [("n00000001/n00000001_10.xml", tr_xml_1), ("n00000001/n00000001_11.xml", tr_xml_2)],
            )
            val_xml_tar = tmp / "ILSVRC2012_bbox_val_v3.tgz"
            val_xml_md5 = write_tar_gz(
                val_xml_tar,
                [("val/ILSVRC2012_val_00000001.xml", val_xml_1), ("val/ILSVRC2012_val_00000002.xml", val_xml_2)],
            )

            dest = tmp / "out"
            devkit_dir = tmp / "devkit" / "data"
            agg_dir = tmp / "agg"
            cfg = {
                "destination": str(dest),
                "devkit": str(devkit_dir),
                "devkit_archive": str(devkit_tar),
                "devkit_md5": devkit_md5,
                "train_xml": str(train_xml_tar),
                "train_xml_md5": train_xml_md5,
                "validation_xml": str(val_xml_tar),
                "validation_xml_md5": val_xml_md5,
            }
            cfg_path = tmp / "inv_cfg.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf8")

            proc = subprocess.run(
                [sys.executable, "scripts/inventory_inputs.py", "--config", str(cfg_path), "--aggregate-out", str(agg_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual((devkit_dir / "meta.mat").read_bytes(), mat_bytes)
            self.assertEqual((devkit_dir / "ILSVRC2012_validation_ground_truth.txt").read_bytes(), gt_bytes)

            cand = json.loads((dest / "inventory" / "candidates.json").read_text(encoding="utf8"))
            self.assertEqual(cand["official_class_count"], 1000)
            self.assertEqual(cand["validation_ground_truth_count"], 50000)
            self.assertEqual(cand["train_candidate_eligible_images"], 1)
            self.assertEqual(cand["train_candidate_excluded_images"], 1)
            self.assertEqual(cand["train_candidate_valid_boxes"], 1)
            self.assertEqual(cand["train_candidate_mismatched_label_objects"], 2)
            self.assertEqual(cand["train_candidate_invalid_box_objects"], 1)
            self.assertEqual(cand["train_exclusion_reasons"], {"NO_VALID_TARGET": 1})
            self.assertEqual(cand["val_candidate_eligible_images"], 1)
            self.assertEqual(cand["val_candidate_excluded_images"], 1)
            self.assertEqual(cand["val_candidate_valid_boxes"], 2)
            self.assertEqual(cand["val_candidate_mismatched_label_objects"], 1)
            self.assertEqual(cand["val_candidate_invalid_box_objects"], 0)
            self.assertEqual(cand["val_exclusion_reasons"], {"NO_VALID_TARGET": 1})

            with (dest / "inventory" / "class_distribution.csv").open(newline="", encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1000)
            by_wnid = {r["wnid"]: r for r in rows}
            self.assertEqual(by_wnid["n00000001"]["train_images"], "1")
            self.assertEqual(by_wnid["n00000001"]["train_boxes"], "1")
            self.assertEqual(by_wnid["n00000001"]["val_images"], "1")
            self.assertEqual(by_wnid["n00000001"]["val_boxes"], "2")
            self.assertEqual(by_wnid["n00001000"]["train_images"], "0")
            self.assertEqual(by_wnid["n00001000"]["val_boxes"], "0")

            agg_text = (agg_dir / "candidates_summary.json").read_text(encoding="utf8")
            self.assertNotIn("candidate_stems", agg_text)
            self.assertNotIn("C:\\Users\\", agg_text)
            self.assertTrue((agg_dir / "class_distribution.csv").is_file())

            # Outside-repo guard for devkit
            bad_repo_cfg = dict(cfg)
            bad_repo_cfg["devkit"] = str(REPO_ROOT / "results" / "bad_devkit")
            bad_cfg_path = tmp / "bad_repo_cfg.yaml"
            bad_cfg_path.write_text(yaml.safe_dump(bad_repo_cfg), encoding="utf8")
            proc_bad = subprocess.run(
                [sys.executable, "scripts/inventory_inputs.py", "--config", str(bad_cfg_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            self.assertFalse((REPO_ROOT / "results" / "bad_devkit").exists())

            # Unsafe devkit tar member rejected
            bad_devkit_tar = tmp / "bad_devkit.tar.gz"
            with tarfile.open(bad_devkit_tar, "w:gz") as tf:
                sym = tarfile.TarInfo("ILSVRC2012_devkit_t12/data/evil")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "/etc/passwd"
                tf.addfile(sym)
            bad_dk_cfg = dict(cfg)
            bad_dk_cfg["devkit"] = str(tmp / "devkit_unused")
            bad_dk_cfg["devkit_archive"] = str(bad_devkit_tar)
            bad_dk_cfg["devkit_md5"] = hashlib.md5(bad_devkit_tar.read_bytes()).hexdigest()
            bad_dk_path = tmp / "bad_dk_cfg.yaml"
            bad_dk_path.write_text(yaml.safe_dump(bad_dk_cfg), encoding="utf8")
            proc_sym = subprocess.run(
                [sys.executable, "scripts/inventory_inputs.py", "--config", str(bad_dk_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_sym.returncode, 0)

            # Invalid validation ground truth count (!= 50000) rejected
            bad_gt_tar = tmp / "bad_gt.tar.gz"
            bad_gt_md5 = write_tar_gz(
                bad_gt_tar,
                [
                    ("ILSVRC2012_devkit_t12/data/meta.mat", mat_bytes),
                    ("ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt", b"1\n2\n"),
                ],
            )
            bad_gt_cfg = dict(cfg)
            bad_gt_cfg["devkit"] = str(tmp / "devkit_bad_gt")
            bad_gt_cfg["devkit_archive"] = str(bad_gt_tar)
            bad_gt_cfg["devkit_md5"] = bad_gt_md5
            bad_gt_path = tmp / "bad_gt_cfg.yaml"
            bad_gt_path.write_text(yaml.safe_dump(bad_gt_cfg), encoding="utf8")
            proc_gt = subprocess.run(
                [sys.executable, "scripts/inventory_inputs.py", "--config", str(bad_gt_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_gt.returncode, 0)

    def test_storage_reconciliation_with_inventory_and_cli(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            completed = tmp / "downloads" / "completed"
            completed.mkdir(parents=True)
            devkit_arc = completed / "ILSVRC2012_devkit_t12.tar.gz"
            train_bbox_arc = completed / "ILSVRC2012_bbox_train_v2.tar.gz"
            val_xml_arc = tmp / "ILSVRC2012_bbox_val_v3.tgz"
            val_img_arc = tmp / "ILSVRC2012_img_val.tar"
            devkit_arc.write_bytes(b"dk" * 100)
            train_bbox_arc.write_bytes(b"tb" * 200)
            val_xml_arc.write_bytes(b"vx" * 150)
            val_img_arc.write_bytes(b"vi" * 300)

            prod_cfg = yaml.safe_load((REPO_ROOT / "configs" / "production.yaml").read_text(encoding="utf8"))
            cfg = dict(prod_cfg)
            cfg.update(
                {
                    "destination": str(tmp / "dest"),
                    "download_root": str(tmp / "downloads"),
                    "devkit": str(tmp / "devkit"),
                    "devkit_archive": str(devkit_arc),
                    "train_xml": str(train_bbox_arc),
                    "validation_xml": str(val_xml_arc),
                    "validation_xml_archive": str(val_xml_arc),
                    "validation_archive": str(val_img_arc),
                    "validation_archive_requires_replacement": True,
                }
            )
            inv = {
                "train_candidate_eligible_images": 544546,
                "train_candidate_valid_boxes": 640000,
                "val_candidate_eligible_images": 50000,
                "val_candidate_valid_boxes": 80477,
            }
            inv_path = tmp / "candidates.json"
            inv_path.write_text(json.dumps(inv), encoding="utf8")

            est = estimate_storage(cfg, smoke=False, annotation_counts=inv)
            local_inv = est["existing_local_inventory"]
            self.assertEqual(local_inv["train_bbox"], str(train_bbox_arc.resolve()))
            self.assertEqual(local_inv["train_bbox_bytes"], 400)
            self.assertEqual(local_inv["devkit_archive"], str(devkit_arc.resolve()))
            self.assertEqual(local_inv["devkit_archive_bytes"], 200)
            self.assertIn("ILSVRC2012_img_val.tar", local_inv["missing_selective_downloads"])
            self.assertEqual(local_inv["missing_selective_downloads"]["ILSVRC2012_img_val.tar"], 6_744_924_160)
            self.assertNotIn("ILSVRC2012_devkit_t12.tar.gz", local_inv["missing_selective_downloads"])
            self.assertNotIn("ILSVRC2012_bbox_train_v2.tar.gz", local_inv["missing_selective_downloads"])
            self.assertIn("measured train + validation XML inventory", est["scenarios"]["low_localized"]["description"])
            self.assertTrue(est["uncertainty_bounds"]["train_annotations_measured"])
            self.assertEqual(est["uncertainty_bounds"]["train_candidate_valid_boxes"], 640000)
            self.assertEqual(est["uncertainty_bounds"]["low_localized_instances"], 640000 + 80477)

            cfg_path = tmp / "prod_est.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf8")
            out_path = tmp / "inventory" / "STORAGE_ESTIMATE.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "src/build.py",
                    "--config",
                    str(cfg_path),
                    "--estimate-storage",
                    "--inventory",
                    str(inv_path),
                    "--estimate-out",
                    str(out_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(out_path.is_file())
            written_est = json.loads(out_path.read_text(encoding="utf8"))
            stdout_est = json.loads(proc.stdout)
            self.assertEqual(written_est, stdout_est)
            self.assertEqual(written_est["uncertainty_bounds"]["train_candidate_valid_boxes"], 640000)
            self.assertEqual(
                written_est["existing_local_inventory"]["missing_selective_downloads"]["ILSVRC2012_img_val.tar"],
                6_744_924_160,
            )

    # ------------------------------------------------------------------
    # C0 + D_adapt (v1.3) black-box acceptance & regression tests
    # ------------------------------------------------------------------
    def test_models_c0_skips_dinov2_and_hashes(self):
        self.assertEqual(expected_hashes("C0"), SAM_HASH)
        self.assertEqual(set(expected_hashes("C0")), {SAM})
        self.assertEqual(expected_hashes("C2"), HASH)
        with self.assertRaises(ValueError):
            expected_hashes("C1")

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            repo = tmp / "fake_sam_repo"
            pkg = repo / "sam2"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf8")
            (pkg / "build_sam.py").write_text(
                "def build_sam2(cfg, ckpt, device='cuda', mode='eval', apply_postprocessing=True):\n"
                "    return {'cfg': cfg, 'ckpt': ckpt, 'device': device}\n",
                encoding="utf8",
            )
            (pkg / "sam2_image_predictor.py").write_text(
                "class SAM2ImagePredictor:\n"
                "    def __init__(self, model):\n"
                "        self.model = model\n",
                encoding="utf8",
            )
            weights = tmp / "weights"
            weights.mkdir()
            (weights / SAM).write_bytes(b"sam-placeholder")
            # Intentionally do NOT create weights/DINO

            orig_sys_path = list(sys.path)
            try:
                for mod in list(sys.modules):
                    if mod == "sam2" or mod.startswith("sam2."):
                        sys.modules.pop(mod, None)
                with (
                    patch.dict(sys.modules, {"timm": None}),
                    patch.object(vision, "sha", side_effect=lambda p: HASH[SAM] if Path(p).name == SAM else "bad"),
                ):
                    m = Models(repo, weights, filtering_strategy="C0")
                    self.assertEqual(m.filtering_strategy, "C0")
                    self.assertIsNone(m.net)
                    self.assertEqual(m.sam.model["ckpt"], str(weights / SAM))
                    with self.assertRaises(RuntimeError):
                        m.features(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), int), [1])

                    with self.assertRaises(ValueError):
                        Models(repo, weights, filtering_strategy="INVALID")
                    # C2 checks DINO hash and fails because weights/DINO is absent
                    with self.assertRaises(ValueError):
                        Models(repo, weights, filtering_strategy="C2")
                # Without sha patch, C2 hits FileNotFoundError on missing DINO when SAM is bypassed or missing
                (weights / SAM).unlink()
                with self.assertRaises(FileNotFoundError):
                    Models(repo, weights, filtering_strategy="C0")
            finally:
                sys.path[:] = orig_sys_path
                for mod in list(sys.modules):
                    if mod == "sam2" or mod.startswith("sam2."):
                        sys.modules.pop(mod, None)

    def test_filter_mask_c0_passthrough_and_cropped_edt_parity(self):
        # Multi-component mask with peer overlap and disjoint components
        raw = np.zeros((24, 30), bool)
        raw[4:10, 5:12] = True       # ref inside target box [4, 3, 13, 11]
        raw[1:3, 1:4] = True         # small component near top-left
        raw[16:21, 20:26] = True     # component far bottom-right overlapping peer
        raw[12, 15] = True           # 1-pixel component
        rgb = np.full((24, 30, 3), 90, np.uint8)
        box = [4, 3, 13, 11]
        peers = [[18, 15, 28, 22]]

        flags = []
        filtered, rows, archive = filter_mask(rgb, raw, box, peers, "c0_iid", None, flags, filtering_strategy="C0")
        np.testing.assert_array_equal(filtered, raw)
        self.assertEqual(archive, {})
        self.assertEqual(len(rows), 4)
        self.assertNotIn("SIMILARITY_UNCERTAIN", flags)
        self.assertIn("SMALL_COMPONENT", flags)
        for row in rows:
            self.assertTrue(row["keep"])
            self.assertIsNone(row["score"])
            self.assertEqual(row["reason"], "PASS_C0_RAW_MASK_ALL_COMPONENTS")

        # Verify bit-exact parity of bbox-cropped CC diagnostics & cropped EDT vs full-image EDT
        n, lab, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
        ref = rows[0]["label"]
        full_edt = distance_transform_edt(lab != ref)
        peer_mask = np.zeros_like(raw)
        for pb in peers:
            peer_mask[pb[1]:pb[3], pb[0]:pb[2]] = True
        peer_mask[box[1]:box[3], box[0]:box[2]] = False

        for j, row in enumerate(rows):
            k = row["label"]
            comp_full = lab == k
            ys, xs = np.nonzero(comp_full)
            expected_box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            self.assertEqual(row["box"], expected_box)
            self.assertEqual(row["peer"], int((peer_mask & comp_full).sum()))
            expected_dist = float(full_edt[comp_full].min()) if j else 0.0
            self.assertEqual(row["distance"], expected_dist)

        # Single-component mask (n <= 2) skips EDT and returns distance 0.0
        single = np.zeros((16, 16), bool)
        single[3:8, 4:10] = True
        f_single, rows_single, archive_single = filter_mask(
            np.zeros((16, 16, 3), np.uint8), single, [4, 3, 10, 8], [], "single", None, [], filtering_strategy="C0"
        )
        np.testing.assert_array_equal(f_single, single)
        self.assertEqual(archive_single, {})
        self.assertEqual(len(rows_single), 1)
        self.assertEqual(rows_single[0]["distance"], 0.0)
        self.assertEqual(rows_single[0]["reason"], "PASS_C0_RAW_MASK_ALL_COMPONENTS")

        # Passing features under explicit filtering_strategy="C0" must raise ValueError
        with self.assertRaises(ValueError):
            filter_mask(
                rgb,
                raw,
                box,
                peers,
                "bad_c0",
                lambda *args: np.zeros((4, 1536), np.float16),
                [],
                filtering_strategy="C0",
            )

    def test_c0_extract_verify_d_adapt_and_empty_mask(self):
        class C0FixtureMulti:
            filtering_strategy = "C0"
            net = None

            def predict(self, box):
                mask = np.zeros((16, 16), bool)
                x0, y0, x1, y1 = box
                mask[y0:y1, x0:x1] = True
                mask[0:2, 13:15] = True
                return mask, 0.9, 0.9

            def features(self, *args):
                raise AssertionError("C0 extract must never invoke features()")

        class C0FixtureSized:
            filtering_strategy = "C0"
            net = None

            def __init__(self, h, w, area_box):
                self.h = h
                self.w = w
                self.area_box = area_box

            def predict(self, box):
                mask = np.zeros((self.h, self.w), bool)
                x0, y0, x1, y1 = self.area_box
                mask[y0:y1, x0:x1] = True
                return mask, 0.92, 0.95

            def features(self, *args):
                raise AssertionError("C0 extract must never invoke features()")

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rng = np.random.default_rng(123)
            rgb = rng.integers(1, 255, size=(16, 16, 3), dtype=np.uint8)
            rgb[5, 6] = 0  # genuine black pixel preserved in foreground
            box = dict(
                instance_id="c0mul__box_00",
                idx=0,
                raw=[4, 4, 10, 12],
                xy=[4, 4, 10, 12],
                corrected=False,
                truncated=False,
            )
            src = dict(
                source_image_id="c0mul",
                split="validation",
                wnid="n01440764",
                boxes=[box],
                sha="a" * 64,
                dhash="b" * 16,
                warning=False,
                corrected=False,
            )
            rec, mask_packed = extract(
                C0FixtureMulti(),
                root,
                rgb,
                src,
                box,
                {"n01440764": [0, "tench"]},
                run_id="run_c0_test",
                filtering_strategy="C0",
            )
            m = rec["meta"]
            self.assertEqual(m["component_filtering_strategy"], "C0")
            self.assertEqual(m["preprocessing_version"], "1.3")
            self.assertEqual(m["schema_version"], "1.3.0")
            self.assertEqual(m["boundary_expansion_strategy"], "D_adapt")
            self.assertEqual(m["feature_extractor_architecture"], "none")
            self.assertEqual(m["feature_extractor_checkpoint"], "none")
            self.assertIsNone(m["similarity_threshold"])
            self.assertEqual(m["component_similarity_scores"], {})
            self.assertEqual(m["component_rejection_reasons"], {})
            self.assertEqual(m["rejected_component_ids"], [])
            self.assertEqual(m["accepted_component_ids"], ["c0mul__box_00__comp_001", "c0mul__box_00__comp_002"])
            self.assertNotIn("SIMILARITY_UNCERTAIN", m["qc_flags"])
            self.assertEqual(m["raw_mask_area_px"], 48 + 4)
            self.assertEqual(m["component_filtered_mask_area_px"], 48 + 4)
            self.assertEqual(m["expanded_mask_area_px"], 48 + 4)
            self.assertEqual(m["boundary_expansion_radius_px"], 0)
            self.assertTrue(m["is_occluded"])
            self.assertEqual(m["storage_layout"], "native_tight_rect_v1")
            self.assertEqual((m["crop_x0"], m["crop_y0"], m["crop_w"], m["crop_h"]), (4, 0, 11, 12))
            verify(root, rec, mask_packed)

            # Check tight-rect PNG RGB preservation and packbits_v1 mask fidelity
            loaded_rgb, loaded_mask = load_instance_rgb_and_mask(root, {**m, "mask_packed": mask_packed}, verify_hashes=True)
            self.assertEqual(loaded_rgb.shape, (12, 11, 3))
            self.assertFalse(loaded_rgb[~loaded_mask].any())
            native = reconstruct_native_mask(loaded_mask, 16, 16, m["crop_y0"], m["crop_x0"], m["crop_h"], m["crop_w"], None, None)
            np.testing.assert_array_equal(loaded_rgb[loaded_mask], rgb[native])

            # Tampered C0 invariants must fail verify()
            for bad_patch in (
                {"similarity_threshold": 0.3},
                {"feature_extractor_architecture": ARCH},
                {"rejected_component_ids": ["c0mul__box_00__comp_002"]},
                {"component_similarity_scores": {"c0mul__box_00__comp_002": 1.0}},
                {"qc_flags": ["SIMILARITY_UNCERTAIN"]},
                {"component_filtered_mask_area_px": 48},
                {"preprocessing_version": "1.2"},
            ):
                bad_rec = {**rec, "meta": {**m, **bad_patch}}
                with self.assertRaises(ValueError):
                    verify(root, bad_rec, mask_packed)

            # D_adapt radii 0 / 1 / 2 under C0 (Euclidean distance transform)
            for idx, (h, w, area_box, exp_radius, exp_area) in enumerate(
                [
                    (80, 80, (10, 10, 70, 70), 0, 3600),       # 3600 < 4096 -> radius 0
                    (120, 120, (10, 10, 110, 70), 1, 6320),    # 6000 in [4096, 32768) -> radius 1 (EDT <= 1)
                    (220, 220, (10, 10, 210, 180), 2, 35484),  # 34000 >= 32768 -> radius 2 (EDT <= 2)
                ]
            ):
                b_rad = dict(
                    instance_id=f"rad_{idx}__box_00",
                    idx=0,
                    raw=list(area_box),
                    xy=list(area_box),
                    corrected=False,
                    truncated=False,
                )
                s_rad = dict(
                    source_image_id=f"rad_{idx}",
                    split="validation",
                    wnid="n01440764",
                    boxes=[b_rad],
                    sha="c" * 64,
                    dhash="d" * 16,
                    warning=False,
                    corrected=False,
                )
                r_rad, mp_rad = extract(
                    C0FixtureSized(h, w, area_box),
                    root / f"rad_{idx}",
                    np.full((h, w, 3), 55, np.uint8),
                    s_rad,
                    b_rad,
                    {"n01440764": [0, "tench"]},
                    run_id=f"run_rad_{idx}",
                    filtering_strategy="C0",
                )
                self.assertEqual(r_rad["meta"]["boundary_expansion_radius_px"], exp_radius)
                self.assertEqual(r_rad["meta"]["expanded_mask_area_px"], exp_area)
                verify(root / f"rad_{idx}", r_rad, mp_rad)

            # Empty mask under C0
            emp_rec, emp_packed = extract(
                FixtureEmpty(),
                root / "emp_c0",
                np.zeros((12, 12, 3), np.uint8),
                src,
                box,
                {"n01440764": [0, "tench"]},
                run_id="run_emp_c0",
                filtering_strategy="C0",
            )
            self.assertIsNone(emp_packed)
            self.assertEqual(emp_rec["meta"]["component_filtering_strategy"], "C0")
            self.assertEqual(emp_rec["meta"]["preprocessing_version"], "1.3")
            self.assertEqual(emp_rec["meta"]["qc_status"], "REJECTED")
            self.assertEqual(emp_rec["meta"]["disposition"], "REJECTED")
            self.assertFalse(emp_rec["meta"]["active_membership"])
            self.assertEqual(emp_rec["meta"]["extraction_failure_reason"], "EMPTY_MASK")
            verify(root / "emp_c0", emp_rec, None)

            # Incompatible C0 + preprocessing_version="1.2" or Models with net != None rejected
            with self.assertRaises(ValueError):
                extract(
                    C0FixtureMulti(),
                    root,
                    rgb,
                    src,
                    box,
                    {"n01440764": [0, "tench"]},
                    filtering_strategy="C0",
                    preprocessing_version="1.2",
                )

            class BadModelsWithNet(C0FixtureMulti):
                net = object()

            with self.assertRaises(AssertionError):
                extract(BadModelsWithNet(), root, rgb, src, box, {"n01440764": [0, "tench"]}, filtering_strategy="C0")

    def test_c0_diagnose_instance_and_smoke_audit_v13(self):
        class C0MockModels:
            def __init__(self, *args, **kwargs):
                self.calls = 0
                self.net = None
                self.filtering_strategy = kwargs.get("filtering_strategy", "C0")

            def encode(self, rgb):
                pass

            def predict(self, box):
                self.calls += 1
                return FixtureMulti().predict(box)

            def features(self, *args):
                raise AssertionError("C0 build/diagnose must never call features()")

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            rgb = np.full((16, 16, 3), 130, np.uint8)
            box = dict(instance_id="c0diag__box_00", idx=0, raw=[4, 4, 10, 12], xy=[4, 4, 10, 12], corrected=False, truncated=False)
            src = dict(source_image_id="c0diag", split="validation", wnid="n01440764", boxes=[box], sha="e" * 64, dhash="f" * 16, warning=False, corrected=False)
            classes = {"n01440764": [0, "tench"]}

            inst_dir = diagnose_instance(C0MockModels(), rgb, src, box, classes, tmp / "diag_c0", filtering_strategy="C0")
            self.assertFalse((inst_dir / "components" / "embeddings.npz").exists())
            with Image.open(inst_dir / "masks" / "raw.png") as rim, Image.open(inst_dir / "masks" / "component_filtered.png") as fim:
                np.testing.assert_array_equal(np.asarray(rim), np.asarray(fim))
            summary = json.loads((inst_dir / "diagnostic_summary.json").read_text(encoding="utf8"))
            self.assertTrue(summary["zero_dinov2"])
            self.assertEqual(summary["component_filtering_strategy"], "C0")
            self.assertEqual(summary["preprocessing_version"], "1.3")
            self.assertEqual(summary["feature_extractor_architecture"], "none")
            self.assertEqual(summary["feature_extractor_checkpoint"], "none")
            self.assertEqual(summary["raw_mask_area_px"], summary["component_filtered_mask_area_px"])
            with (inst_dir / "components" / "components.csv").open(newline="", encoding="utf8") as f:
                comp_rows = list(csv.DictReader(f))
            self.assertEqual(len(comp_rows), 2)
            self.assertTrue(all(r["score"] == "" and r["reason"] == "PASS_C0_RAW_MASK_ALL_COMPONENTS" for r in comp_rows))

            # Full C0 smoke build.run() & audit verification
            src_img_dir = tmp / "src_imgs"
            src_xml_dir = tmp / "src_xml"
            smoke_labels = tmp / "labels.csv"
            dest = tmp / "out"
            smoke_root = dest / "smoke-v1.3-c0"
            a = smoke_root / "ImageNet-BBox"
            b = smoke_root / "ImageNet-Instance-Foreground"
            wnid = "n01440764"
            sids = ["ILSVRC2012_val_00000001"]
            _write_test_jpeg_and_xml(src_img_dir / f"{sids[0]}.JPEG", src_xml_dir / f"{sids[0]}.xml", sids[0], wnid, rgb, [(4, 4, 10, 12)])
            smoke_labels.write_text(f"image_id,wnid\n{sids[0]},{wnid}\n", encoding="utf8")

            cfg = {
                "destination": str(dest),
                "train_images": str(tmp / "unused_tr_img"),
                "train_xml": str(tmp / "unused_tr_xml"),
                "validation_images": str(tmp / "unused_val_img"),
                "validation_xml": str(src_xml_dir),
                "devkit": str(tmp / "unused_devkit"),
                "weights": str(tmp / "unused_weights"),
                "repo": str(tmp / "unused_repo"),
                "smoke_images": str(src_img_dir),
                "smoke_labels": str(smoke_labels),
                "smoke_ids": sids,
                "smoke_dir": "smoke-v1.3-c0",
                "schema_version": "1.3.0",
                "preprocessing_version": "1.3",
                "component_filtering_strategy": "C0",
                "boundary_expansion_strategy": "D_adapt",
                "schema_path": str(REPO_ROOT / "configs" / "METADATA_SCHEMA.json"),
                "parquet_compression": "zstd",
                "diagnostic_mode": False,
                "reproducibility": {"master_seed": 42},
            }
            smoke_root.mkdir(parents=True, exist_ok=True)
            db = _init_state_db(smoke_root / "state.sqlite")
            try:
                prov = {
                    **_make_prov(smoke_root, run_id="run_smoke_c0_test", smoke=True),
                    "schema_version": "1.3.0",
                    "preprocessing_version": "1.3",
                    "weights": SAM_HASH,
                }
                with patch.object(build, "Models", side_effect=lambda *args, **kwargs: C0MockModels(*args, **kwargs)):
                    build.run(cfg, True, smoke_root, a, b, db, prov)

                proof = json.loads((smoke_root / "passed.json").read_text(encoding="utf8"))
                self.assertEqual(proof["component_filtering_strategy"], "C0")
                self.assertEqual(proof["boundary_expansion_strategy"], "D_adapt")
                self.assertEqual(proof["preprocessing_version"], "1.3")
                self.assertEqual(proof["feature_extractor_architecture"], "none")
                self.assertEqual(proof["feature_extractor_checkpoint"], "none")
                self.assertEqual(proof["weights"], SAM_HASH)
                self.assertTrue(proof["methodology_sha256"])

                with (b / "quality_control" / "rejected_components.csv").open(newline="", encoding="utf8") as f:
                    self.assertEqual(len(list(csv.reader(f))), 1)  # header only
                with (b / "components" / "metadata" / "components.csv").open(newline="", encoding="utf8") as f:
                    crows = list(csv.DictReader(f))
                self.assertEqual(len(crows), 2)
                self.assertTrue(all(r["reason"] == "PASS_C0_RAW_MASK_ALL_COMPONENTS" for r in crows))
                self.assertIn("C0 pass-through", (b / "DATASET_CARD.md").read_text(encoding="utf8"))
            finally:
                db.close()

    def test_storage_load_schema_supports_v12_and_v13(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            base_raw = json.loads((REPO_ROOT / "configs" / "METADATA_SCHEMA.json").read_text(encoding="utf8"))
            self.assertEqual(base_raw["preprocessing_version"], "1.3")

            for pv in ("1.2", "1.3"):
                spec_path = tmp / f"schema_{pv}.json"
                spec = json.loads(json.dumps(base_raw))
                spec["preprocessing_version"] = pv
                spec_path.write_text(json.dumps(spec), encoding="utf8")

                t13, s13 = load_schema(spec_path, schema_version="1.3.0")
                self.assertEqual(s13["schema_version"], "1.3.0")
                self.assertEqual(len(t13["metadata"]), 85)

                t12, s12 = load_schema(spec_path, schema_version="1.2.0")
                self.assertEqual(s12["schema_version"], "1.2.0")
                self.assertEqual(len(t12["metadata"]), 82)

            bad_path = tmp / "schema_bad.json"
            bad_spec = json.loads(json.dumps(base_raw))
            bad_spec["preprocessing_version"] = "1.4"
            bad_path.write_text(json.dumps(bad_spec), encoding="utf8")
            with self.assertRaises(ValueError):
                load_schema(bad_path)


if __name__ == "__main__":
    unittest.main()
