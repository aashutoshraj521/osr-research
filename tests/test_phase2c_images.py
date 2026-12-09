"""Focused tests for Phase 2C image acquisition plan contract and validation archive verification."""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from storage import verify_validation_archive  # noqa: E402

TORRENT_SCRIPT = SCRIPTS_DIR / "download_torrent.py"
INVENTORY_SCRIPT = SCRIPTS_DIR / "inventory_inputs.py"


def _make_jpeg_bytes(seed: int, size: tuple[int, int] = (48, 48)) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_png_bytes(seed: int, size: tuple[int, int] = (32, 32)) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_tar_bytes(members: list[tuple[str, bytes, int | None, str | None]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
        for name, payload, mtype, linkname in members:
            info = tarfile.TarInfo(name=name)
            if mtype is not None:
                info.type = mtype
                if linkname is not None:
                    info.linkname = linkname
                info.size = 0
                tf.addfile(info)
            else:
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _bencode(obj) -> bytes:
    if isinstance(obj, int) and not isinstance(obj, bool):
        return f"i{obj}e".encode("ascii")
    if isinstance(obj, bytes):
        return f"{len(obj)}:".encode("ascii") + obj
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        return f"{len(raw)}:".encode("ascii") + raw
    if isinstance(obj, list):
        return b"l" + b"".join(_bencode(x) for x in obj) + b"e"
    if isinstance(obj, dict):
        items = sorted((k.encode("utf-8") if isinstance(k, str) else k, v) for k, v in obj.items())
        return b"d" + b"".join(_bencode(k) + _bencode(v) for k, v in items) + b"e"
    raise TypeError(type(obj))


def _make_torrent(filename: str, payload: bytes, url_list: list[str], piece_length: int = 4096) -> tuple[bytes, str]:
    pieces = b"".join(
        hashlib.sha1(payload[i : i + piece_length]).digest()
        for i in range(0, len(payload), piece_length)
    )
    info = {
        b"length": len(payload),
        b"name": filename.encode("utf-8"),
        b"piece length": piece_length,
        b"pieces": pieces,
    }
    info_hash = hashlib.sha1(_bencode(info)).hexdigest()
    root_dict = {
        b"info": info,
        b"url-list": [u.encode("utf-8") for u in url_list],
    }
    return _bencode(root_dict), info_hash


class _WebSeedHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        rng = self.headers.get("Range", "")
        if not rng.startswith("bytes="):
            self.send_error(400)
            return
        start_s, end_s = rng[len("bytes=") :].split("-", 1)
        start, end = int(start_s), int(end_s)
        chunk = self.server.payload[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.server.payload)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)


class ImagesPlanContractTests(unittest.TestCase):
    def test_images_plan_contract_and_annotations_preserved(self):
        plan_path = REPO_ROOT / "configs" / "images.plan.json"
        plan_text = plan_path.read_text(encoding="utf-8")
        for forbidden in ("?", "token=", "sig=", "AWSAccessKeyId", "http://", "@"):
            self.assertNotIn(forbidden, plan_text)

        plan = json.loads(plan_text)
        self.assertEqual(plan["plan_version"], "1.0")
        self.assertEqual(plan["dataset_version"], "ILSVRC2012 CLS-LOC")
        by_name = {r["filename"]: r for r in plan["resources"]}
        self.assertEqual(set(by_name), {"ILSVRC2012_img_train.tar", "ILSVRC2012_img_val.tar"})

        train = by_name["ILSVRC2012_img_train.tar"]
        self.assertEqual(train["expected_bytes"], 147897477120)
        self.assertEqual(train["maximum_bytes"], 147897477120)
        self.assertEqual(train["md5"], "1d675b47d978889d74fa0da5fadfb00e")
        self.assertEqual(train["torrent_info_hash"], "a306397ccf9c2ead27155983c254227c0fd938e2")
        self.assertEqual(train["url_env"], "OSR_TRAIN_IMG_URL")
        self.assertEqual(train["archive_layout"], "nested_tar_1000_wnids")
        self.assertIs(train["allow_peer_wire"], False)

        val = by_name["ILSVRC2012_img_val.tar"]
        self.assertEqual(val["expected_bytes"], 6744924160)
        self.assertEqual(val["maximum_bytes"], 6744924160)
        self.assertEqual(val["md5"], "29b22e2961454d5413ddabcf34fc5622")
        self.assertEqual(val["torrent_info_hash"], "5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5")
        self.assertEqual(val["url_env"], "OSR_VAL_IMG_URL")
        self.assertEqual(val["archive_layout"], "flat_jpeg_50000")
        self.assertEqual(val["expected_image_count"], 50000)
        self.assertIs(val["verify_jpegs"], True)
        self.assertIs(val["allow_peer_wire"], True)
        self.assertNotIn("s3.amazonaws.com", val["allowed_webseed_hosts"])
        self.assertNotIn("s3.amazonaws.com", val["allowed_webseed_redirect_hosts"])

        for entry in (train, val):
            self.assertNotIn("url", entry)
            self.assertEqual(entry["provider"], "image-net.org")
            self.assertEqual(entry["approved_providers"], ["image-net.org", "academictorrents.com"])
            self.assertTrue(entry["official_url"].startswith("https://"))
            self.assertTrue(entry["torrent_details_url"].startswith("https://"))
            self.assertIs(entry["allow_small_whole"], False)
            self.assertIs(entry["require_range_resume"], True)
            self.assertIs(entry["require_tls"], True)
            self.assertTrue(entry["url_env"])
            for list_key in (
                "allowed_hosts",
                "allowed_redirect_hosts",
                "allowed_webseed_hosts",
                "allowed_webseed_redirect_hosts",
            ):
                hosts = entry[list_key]
                self.assertIsInstance(hosts, list)
                self.assertGreater(len(hosts), 0)
                for h in hosts:
                    self.assertNotEqual(h, "*")
                    self.assertNotIn("127.0.0.1", h)
                    self.assertNotIn("://", h)

        # Verify configs/annotations.plan.json remained untouched
        ann_plan = json.loads((REPO_ROOT / "configs" / "annotations.plan.json").read_text(encoding="utf-8"))
        ann_by_name = {r["filename"]: r for r in ann_plan["resources"]}
        self.assertEqual(set(ann_by_name), {"ILSVRC2012_bbox_train_v2.tar.gz", "ILSVRC2012_devkit_t12.tar.gz"})
        self.assertEqual(ann_by_name["ILSVRC2012_bbox_train_v2.tar.gz"]["md5"], "9271167e2176350e65cfe4e546f14b17")
        self.assertEqual(ann_by_name["ILSVRC2012_devkit_t12.tar.gz"]["md5"], "fa75699e90414af021442c21a62c3abf")
        self.assertIs(ann_by_name["ILSVRC2012_bbox_train_v2.tar.gz"]["allow_small_whole"], True)
        self.assertIs(ann_by_name["ILSVRC2012_devkit_t12.tar.gz"]["allow_small_whole"], True)


class VerifyValidationArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.valid_members = [
            (f"ILSVRC2012_val_{i:08d}.JPEG", _make_jpeg_bytes(i), None, None)
            for i in range(1, 4)
        ]
        self.valid_tar_bytes = _make_tar_bytes(self.valid_members)
        self.valid_md5 = hashlib.md5(self.valid_tar_bytes).hexdigest()
        self.valid_sha256 = hashlib.sha256(self.valid_tar_bytes).hexdigest()
        self.valid_tar_path = self.base / "ILSVRC2012_img_val.tar"
        self.valid_tar_path.write_bytes(self.valid_tar_bytes)

    def _run_torrent_with_payload(self, payload: bytes, expected_count: int, fail: bool = False):
        root = self.base / ("downloads_fail" if fail else "downloads_ok")
        server = ThreadingHTTPServer(("127.0.0.1", 0), _WebSeedHandler)
        server.payload = payload
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/ILSVRC2012_img_val.tar"
            torrent_bytes, info_hash = _make_torrent(
                "ILSVRC2012_img_val.tar",
                payload,
                [url],
                piece_length=4096,
            )
            torrent_path = self.base / f"{root.name}.torrent"
            torrent_path.write_bytes(torrent_bytes)
            plan_path = self.base / f"{root.name}.plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "resources": [
                            {
                                "filename": "ILSVRC2012_img_val.tar",
                                "provider": "127.0.0.1",
                                "url_env": "OSR_VAL_IMG_URL",
                                "expected_bytes": len(payload),
                                "maximum_bytes": len(payload),
                                "md5": hashlib.md5(payload).hexdigest(),
                                "torrent_info_hash": info_hash,
                                "allowed_webseed_hosts": ["127.0.0.1"],
                                "allowed_webseed_redirect_hosts": ["127.0.0.1"],
                                "require_tls": True,
                                "require_range_resume": True,
                                "allow_small_whole": False,
                                "expected_image_count": expected_count,
                                "verify_jpegs": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            res_start = subprocess.run(
                [
                    sys.executable,
                    str(TORRENT_SCRIPT),
                    "start",
                    "--root",
                    str(root),
                    "--torrent",
                    str(torrent_path),
                    "--plan",
                    str(plan_path),
                    "--expected-info-hash",
                    info_hash,
                    "--skip-tracker-probe",
                    "--retries",
                    "0",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res_start.returncode != 0, fail, res_start.stdout + res_start.stderr)
            if not fail:
                res_verify = subprocess.run(
                    [
                        sys.executable,
                        str(TORRENT_SCRIPT),
                        "verify",
                        "--root",
                        str(root),
                        "--torrent",
                        str(torrent_path),
                        "--plan",
                        str(plan_path),
                        "--expected-info-hash",
                        info_hash,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(res_verify.returncode, 0, res_verify.stdout + res_verify.stderr)
            return root, res_start
        finally:
            server.shutdown()
            server.server_close()

    def test_valid_synthetic_validation_tar_and_torrent_promotion(self):
        summary = verify_validation_archive(
            self.valid_tar_path,
            expected_filename="ILSVRC2012_img_val.tar",
            expected_bytes=len(self.valid_tar_bytes),
            expected_md5=self.valid_md5,
            expected_sha256=self.valid_sha256,
            expected_count=3,
            strict_filename=True,
        )
        self.assertEqual(summary["filename"], "ILSVRC2012_img_val.tar")
        self.assertEqual(summary["bytes"], len(self.valid_tar_bytes))
        self.assertEqual(summary["md5"], self.valid_md5)
        self.assertEqual(summary["sha256"], self.valid_sha256)
        self.assertEqual(summary["tar_member_files"], 3)
        self.assertEqual(summary["unique_ids"], 3)
        self.assertEqual(summary["verified_jpeg_count"], 3)
        self.assertEqual(summary["decode_failures"], [])

        # download_torrent.py start + verify promotes tpart to completed/ when verify_jpegs=True
        root, _ = self._run_torrent_with_payload(self.valid_tar_bytes, expected_count=3, fail=False)
        final = root / "completed" / "ILSVRC2012_img_val.tar"
        tpart = root / "partial" / "ILSVRC2012_img_val.tar.torrent.part"
        self.assertTrue(final.is_file())
        self.assertEqual(final.read_bytes(), self.valid_tar_bytes)
        self.assertFalse(tpart.exists())
        manifest = json.loads((root / "download_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["ILSVRC2012_img_val.tar"]["status"], "complete")
        self.assertIs(manifest["ILSVRC2012_img_val.tar"]["verify_jpegs"], True)
        self.assertEqual(manifest["ILSVRC2012_img_val.tar"]["expected_image_count"], 3)

    def test_corrupt_jpeg_fails_loudly_and_blocks_torrent_promotion(self):
        corrupt_members = list(self.valid_members)
        corrupt_members[1] = ("ILSVRC2012_val_00000002.JPEG", b"NOT_A_VALID_JPEG_STREAM", None, None)
        corrupt_bytes = _make_tar_bytes(corrupt_members)
        corrupt_path = self.base / "corrupt.tar"
        corrupt_path.write_bytes(corrupt_bytes)

        with self.assertRaises(ValueError) as ctx:
            verify_validation_archive(
                corrupt_path,
                expected_filename="ILSVRC2012_img_val.tar",
                expected_bytes=len(corrupt_bytes),
                expected_md5=hashlib.md5(corrupt_bytes).hexdigest(),
                expected_count=3,
                strict_filename=False,
            )
        self.assertIn("decode_failures=1", str(ctx.exception))

        # download_torrent.py must NOT promote tpart to completed/ and must mark status="blocked"
        root, _ = self._run_torrent_with_payload(corrupt_bytes, expected_count=3, fail=True)
        final = root / "completed" / "ILSVRC2012_img_val.tar"
        tpart = root / "partial" / "ILSVRC2012_img_val.tar.torrent.part"
        tstate_path = root / "partial" / "ILSVRC2012_img_val.tar.torrent_state.json"
        self.assertFalse(final.exists())
        self.assertTrue(tpart.is_file())
        manifest = json.loads((root / "download_manifest.json").read_text(encoding="utf-8"))
        tstate = json.loads(tstate_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["ILSVRC2012_img_val.tar"]["status"], "blocked")
        self.assertEqual(tstate["status"], "blocked")

    def test_structural_and_identity_failures_fail_loudly(self):
        bad_cases = [
            # Missing ID (only 1..2 when expected_count=3)
            self.valid_members[:2],
            # Duplicate ID (1, 1, 2)
            [
                self.valid_members[0],
                ("ILSVRC2012_val_00000001.JPEG", _make_jpeg_bytes(10), None, None),
                self.valid_members[1],
            ],
            # PNG disguised as .JPEG
            [
                self.valid_members[0],
                ("ILSVRC2012_val_00000002.JPEG", _make_png_bytes(20), None, None),
                self.valid_members[2],
            ],
            # Nested directory layout
            [
                ("val/ILSVRC2012_val_00000001.JPEG", _make_jpeg_bytes(1), None, None),
                self.valid_members[1],
                self.valid_members[2],
            ],
            # Path traversal
            [
                ("../ILSVRC2012_val_00000001.JPEG", _make_jpeg_bytes(1), None, None),
                self.valid_members[1],
                self.valid_members[2],
            ],
            # Symlink member
            [
                ("ILSVRC2012_val_00000001.JPEG", b"", tarfile.SYMTYPE, "ILSVRC2012_val_00000002.JPEG"),
                self.valid_members[1],
                self.valid_members[2],
            ],
        ]
        for idx, members in enumerate(bad_cases):
            bad_bytes = _make_tar_bytes(members)
            bad_path = self.base / f"bad_{idx}.tar"
            bad_path.write_bytes(bad_bytes)
            with self.subTest(case=idx):
                with self.assertRaises(ValueError):
                    verify_validation_archive(
                        bad_path,
                        expected_filename="ILSVRC2012_img_val.tar",
                        expected_bytes=len(bad_bytes),
                        expected_md5=hashlib.md5(bad_bytes).hexdigest(),
                        expected_count=3,
                        strict_filename=False,
                    )

    def test_inventory_inputs_cli_verify_validation_archive(self):
        # Canonical filename passes without --allow-noncanonical-filename
        res_ok = subprocess.run(
            [
                sys.executable,
                str(INVENTORY_SCRIPT),
                "--verify-validation-archive",
                str(self.valid_tar_path),
                "--expected-count",
                "3",
                "--expected-bytes",
                str(len(self.valid_tar_bytes)),
                "--expected-md5",
                self.valid_md5,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res_ok.returncode, 0, res_ok.stdout + res_ok.stderr)
        report = json.loads(res_ok.stdout)
        self.assertEqual(report["verified_jpeg_count"], 3)
        self.assertEqual(report["unique_ids"], 3)
        self.assertEqual(report["decode_failures"], [])

        # Non-canonical filename fails without flag, passes with --allow-noncanonical-filename
        alt_path = self.base / "staged_val.tar"
        alt_path.write_bytes(self.valid_tar_bytes)
        res_strict = subprocess.run(
            [
                sys.executable,
                str(INVENTORY_SCRIPT),
                "--verify-validation-archive",
                str(alt_path),
                "--expected-count",
                "3",
                "--expected-bytes",
                str(len(self.valid_tar_bytes)),
                "--expected-md5",
                self.valid_md5,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(res_strict.returncode, 0)

        res_noncanon = subprocess.run(
            [
                sys.executable,
                str(INVENTORY_SCRIPT),
                "--verify-validation-archive",
                str(alt_path),
                "--expected-count",
                "3",
                "--expected-bytes",
                str(len(self.valid_tar_bytes)),
                "--expected-md5",
                self.valid_md5,
                "--allow-noncanonical-filename",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res_noncanon.returncode, 0, res_noncanon.stdout + res_noncanon.stderr)

        # Corrupt .tar fails non-zero
        corrupt_members = list(self.valid_members)
        corrupt_members[0] = ("ILSVRC2012_val_00000001.JPEG", b"CORRUPT", None, None)
        corrupt_bytes = _make_tar_bytes(corrupt_members)
        corrupt_path = self.base / "ILSVRC2012_img_val.corrupt.tar"
        corrupt_path.write_bytes(corrupt_bytes)
        res_bad = subprocess.run(
            [
                sys.executable,
                str(INVENTORY_SCRIPT),
                "--verify-validation-archive",
                str(corrupt_path),
                "--expected-count",
                "3",
                "--expected-bytes",
                str(len(corrupt_bytes)),
                "--expected-md5",
                hashlib.md5(corrupt_bytes).hexdigest(),
                "--allow-noncanonical-filename",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(res_bad.returncode, 0)
        err_json = json.loads(res_bad.stderr)
        self.assertIn("decode_failures=1", err_json["error"])


if __name__ == "__main__":
    unittest.main()
