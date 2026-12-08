"""Black-box CLI acceptance tests for Phase 1 acquisition, inventory, and storage reconciliation."""
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from scipy.io import savemat
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_SCRIPT = REPO_ROOT / "scripts" / "download_imagenet.py"
TORRENT_SCRIPT = REPO_ROOT / "scripts" / "download_torrent.py"
INVENTORY_SCRIPT = REPO_ROOT / "scripts" / "inventory_inputs.py"
BUILD_SCRIPT = REPO_ROOT / "src" / "build.py"


def _incompressible_bytes(size: int) -> bytes:
    blocks = []
    cur = b"phase1-acceptance-seed"
    total = 0
    while total < size:
        cur = hashlib.sha256(cur).digest()
        blocks.append(cur)
        total += len(cur)
    return b"".join(blocks)[:size]


def _make_targz_bytes(members: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, payload in members:
            info = tarfile.TarInfo(name=name)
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


def _make_torrent(filename: str, payload: bytes, url_list: list[str], announce: str, piece_length: int = 32768) -> tuple[bytes, str]:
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
        b"announce": announce.encode("utf-8"),
        b"info": info,
        b"url-list": [u.encode("utf-8") for u in url_list],
    }
    return _bencode(root_dict), info_hash


class _AcceptanceHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_HEAD(self):
        if self.server.error_code:
            self.send_error(self.server.error_code)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.server.payload)))
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("/announce"):
            resp = _bencode({b"complete": 4, b"incomplete": 1, b"interval": 60})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
            return

        if self.server.error_code:
            self.send_error(self.server.error_code)
            return

        rng = self.headers.get("Range", "")
        if not rng.startswith("bytes="):
            self.send_error(400)
            return
        start_s, end_s = rng[len("bytes=") :].split("-", 1)
        start = int(start_s)
        end = int(end_s) if end_s else len(self.server.payload) - 1
        chunk = self.server.payload[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.server.payload)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)


class Phase1AcceptanceTests(unittest.TestCase):
    def _assert_no_secret_anywhere(self, secret: str, root: Path, proc: subprocess.CompletedProcess):
        self.assertNotIn(secret, (proc.stdout or "") + (proc.stderr or ""))
        if root.exists():
            for path in root.rglob("*"):
                if path.is_file() and path.suffix in {".json", ".log", ".out", ".err", ".txt"}:
                    self.assertNotIn(secret, path.read_text(encoding="utf-8", errors="ignore"), str(path))

    def test_phase1_cli_end_to_end_acquisition_inventory_and_storage_estimate(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            downloads = tmp / "downloads"
            staging = tmp / "staging"
            staging.mkdir()

            # Build synthetic ILSVRC2012_devkit_t12.tar.gz
            dtype = np.dtype([("ILSVRC2012_ID", "O"), ("WNID", "O"), ("num_children", "O")])
            synsets = np.array([(i, f"n{i:08d}", 0) for i in range(1, 1001)], dtype=dtype)
            mat_buf = io.BytesIO()
            savemat(mat_buf, {"synsets": synsets})
            gt_bytes = ("\n".join(["1" if i % 2 else "2" for i in range(1, 50001)]) + "\n").encode("utf-8")
            devkit_bytes = _make_targz_bytes(
                [
                    ("ILSVRC2012_devkit_t12/data/meta.mat", mat_buf.getvalue()),
                    ("ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt", gt_bytes),
                ]
            )
            devkit_md5 = hashlib.md5(devkit_bytes).hexdigest()
            devkit_staged = staging / "ILSVRC2012_devkit_t12.tar.gz"
            devkit_staged.write_bytes(devkit_bytes)

            # Build synthetic ILSVRC2012_bbox_train_v2.tar.gz (> 64 KiB so multiple 32 KiB pieces)
            pad_comment = "<!-- " + ("x" * 1000) + " -->"
            tr_xml_1 = (
                "<annotation><filename>n00000001_1.JPEG</filename>"
                "<size><width>100</width><height>100</height></size>"
                "<object><name>n00000001</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>45</xmax><ymax>45</ymax></bndbox></object>"
                "<object><name>n00000001</name><bndbox><xmin>50</xmin><ymin>50</ymin><xmax>80</xmax><ymax>80</ymax></bndbox></object>"
                f"{pad_comment}</annotation>"
            ).encode("utf-8")
            tr_xml_2 = (
                "<annotation><filename>n00000002_1.JPEG</filename>"
                "<size><width>80</width><height>80</height></size>"
                "<object><name>n00000001</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>25</xmax><ymax>25</ymax></bndbox></object>"
                "</annotation>"
            ).encode("utf-8")
            # Incompressible blob member inside archive alongside XMLs won't be parsed by _iter_xml_sources (.xml only)
            # so use incompressible comment-free binary file with non-.xml name to span > 2 pieces cleanly
            train_bbox_bytes = _make_targz_bytes(
                [
                    ("Annotation/n00000001/n00000001_1.xml", tr_xml_1),
                    ("Annotation/n00000002/n00000002_1.xml", tr_xml_2),
                    ("Annotation/README.bin", _incompressible_bytes(80000)),
                ]
            )
            self.assertGreater(len(train_bbox_bytes), 32768)
            train_bbox_md5 = hashlib.md5(train_bbox_bytes).hexdigest()

            val_xml_1 = (
                "<annotation><filename>ILSVRC2012_val_00000001.JPEG</filename>"
                "<size><width>64</width><height>64</height></size>"
                "<object><name>n00000001</name><bndbox><xmin>4</xmin><ymin>4</ymin><xmax>40</xmax><ymax>40</ymax></bndbox></object>"
                "</annotation>"
            ).encode("utf-8")
            val_xml_tar = tmp / "ILSVRC2012_bbox_val_v3.tgz"
            val_xml_bytes = _make_targz_bytes([("val/ILSVRC2012_val_00000001.xml", val_xml_1)])
            val_xml_tar.write_bytes(val_xml_bytes)
            val_xml_md5 = hashlib.md5(val_xml_bytes).hexdigest()

            # Start loopback HTTP server for torrent webseed + announce
            server = ThreadingHTTPServer(("127.0.0.1", 0), _AcceptanceHandler)
            server.payload = train_bbox_bytes
            server.error_code = 0
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)

            secret = "PHASE1_SECRET_TOKEN"
            webseed_url = f"http://127.0.0.1:{server.server_port}/ILSVRC2012_bbox_train_v2.tar.gz?token={secret}"
            announce_url = f"http://127.0.0.1:{server.server_port}/announce"
            torrent_bytes, info_hash = _make_torrent(
                filename="ILSVRC2012_bbox_train_v2.tar.gz",
                payload=train_bbox_bytes,
                url_list=[
                    "http://www.image-net.org/challenges/LSVRC/2012/nonpub/ILSVRC2012_bbox_train_v2.tar.gz",
                    webseed_url,
                ],
                announce=announce_url,
            )
            torrent_path = tmp / "ILSVRC2012_bbox_train_v2.tar.gz.torrent"
            torrent_path.write_bytes(torrent_bytes)

            plan_path = tmp / "annotations.plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "resources": [
                            {
                                "filename": "ILSVRC2012_bbox_train_v2.tar.gz",
                                "provider": "image-net.org",
                                "url_env": "OSR_TRAIN_XML_URL",
                                "maximum_bytes": len(train_bbox_bytes) + 4096,
                                "md5": train_bbox_md5,
                                "allow_small_whole": True,
                            },
                            {
                                "filename": "ILSVRC2012_devkit_t12.tar.gz",
                                "provider": "image-net.org",
                                "url_env": "OSR_DEVKIT_URL",
                                "maximum_bytes": len(devkit_bytes) + 4096,
                                "md5": devkit_md5,
                                "allow_small_whole": True,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # 1) Register & move devkit locally
            p_reg = subprocess.run(
                [
                    sys.executable,
                    str(DOWNLOAD_SCRIPT),
                    "register",
                    "--root",
                    str(downloads),
                    "--plan",
                    str(plan_path),
                    "--file",
                    str(devkit_staged),
                    "--move",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_reg.returncode, 0, p_reg.stdout + p_reg.stderr)
            self.assertFalse(devkit_staged.exists())
            self.assertTrue((downloads / "completed" / "ILSVRC2012_devkit_t12.tar.gz").is_file())

            # 2) Exercise download_torrent.py stop on existing root, then start clears STOP and completes
            p_stop = subprocess.run(
                [sys.executable, str(TORRENT_SCRIPT), "stop", "--root", str(downloads)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_stop.returncode, 0, p_stop.stdout + p_stop.stderr)
            self.assertTrue((downloads / "STOP").exists())

            p_start = subprocess.run(
                [
                    sys.executable,
                    str(TORRENT_SCRIPT),
                    "start",
                    "--root",
                    str(downloads),
                    "--torrent",
                    str(torrent_path),
                    "--plan",
                    str(plan_path),
                    "--expected-info-hash",
                    info_hash,
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_start.returncode, 0, p_start.stdout + p_start.stderr)
            self._assert_no_secret_anywhere(secret, downloads, p_start)
            self.assertFalse((downloads / "STOP").exists())

            # 3) Verify both download_torrent.py and download_imagenet.py verify/status/run succeed together
            for cmd in (
                [str(TORRENT_SCRIPT), "verify", "--root", str(downloads), "--torrent", str(torrent_path), "--plan", str(plan_path)],
                [str(TORRENT_SCRIPT), "status", "--root", str(downloads)],
                [str(DOWNLOAD_SCRIPT), "verify", "--root", str(downloads)],
                [str(DOWNLOAD_SCRIPT), "status", "--root", str(downloads)],
                [str(DOWNLOAD_SCRIPT), "run", "--root", str(downloads), "--plan", str(plan_path), "--approved"],
            ):
                p = subprocess.run(
                    [sys.executable, *cmd],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(p.returncode, 0, f"{cmd}: {p.stdout}\n{p.stderr}")
                self._assert_no_secret_anywhere(secret, downloads, p)

            manifest = json.loads((downloads / "download_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["ILSVRC2012_devkit_t12.tar.gz"]["status"], "complete")
            self.assertEqual(manifest["ILSVRC2012_bbox_train_v2.tar.gz"]["status"], "complete")

            # 4) Run inventory_inputs.py -> src/build.py --estimate-storage end-to-end
            dest = tmp / "osr_out"
            agg_dir = tmp / "agg"
            prod_cfg = yaml.safe_load((REPO_ROOT / "configs" / "production.yaml").read_text(encoding="utf-8"))
            cfg = dict(prod_cfg)
            cfg.update(
                {
                    "destination": str(dest),
                    "download_root": str(downloads),
                    "devkit": str(tmp / "devkit" / "data"),
                    "devkit_archive": str(downloads / "completed" / "ILSVRC2012_devkit_t12.tar.gz"),
                    "devkit_md5": devkit_md5,
                    "train_xml": str(downloads / "completed" / "ILSVRC2012_bbox_train_v2.tar.gz"),
                    "train_xml_md5": train_bbox_md5,
                    "validation_xml": str(val_xml_tar),
                    "validation_xml_archive": str(val_xml_tar),
                    "validation_xml_md5": val_xml_md5,
                    "validation_archive": str(tmp / "missing_val.tar"),
                    "validation_archive_requires_replacement": True,
                }
            )
            cfg_path = tmp / "phase1_cfg.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            p_inv = subprocess.run(
                [
                    sys.executable,
                    str(INVENTORY_SCRIPT),
                    "--config",
                    str(cfg_path),
                    "--aggregate-out",
                    str(agg_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_inv.returncode, 0, p_inv.stdout + p_inv.stderr)

            cand_path = dest / "inventory" / "candidates.json"
            self.assertTrue(cand_path.is_file())
            cand = json.loads(cand_path.read_text(encoding="utf-8"))
            self.assertEqual(cand["train_candidate_eligible_images"], 1)
            self.assertEqual(cand["train_candidate_excluded_images"], 1)
            self.assertEqual(cand["train_candidate_valid_boxes"], 2)
            self.assertEqual(cand["val_candidate_eligible_images"], 1)
            self.assertEqual(cand["val_candidate_valid_boxes"], 1)

            agg_summary = (agg_dir / "candidates_summary.json").read_text(encoding="utf-8")
            self.assertNotIn("candidate_stems", agg_summary)
            self.assertNotIn("C:\\Users\\", agg_summary)
            with (agg_dir / "class_distribution.csv").open(newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1000)

            est_out = dest / "inventory" / "STORAGE_ESTIMATE.json"
            p_est = subprocess.run(
                [
                    sys.executable,
                    str(BUILD_SCRIPT),
                    "--config",
                    str(cfg_path),
                    "--estimate-storage",
                    "--inventory",
                    str(cand_path),
                    "--estimate-out",
                    str(est_out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_est.returncode, 0, p_est.stdout + p_est.stderr)
            est = json.loads(est_out.read_text(encoding="utf-8"))
            self.assertEqual(est, json.loads(p_est.stdout))
            self.assertEqual(est["uncertainty_bounds"]["train_candidate_valid_boxes"], 2)
            self.assertEqual(est["uncertainty_bounds"]["low_localized_instances"], 3)
            self.assertTrue(est["uncertainty_bounds"]["train_annotations_measured"])
            self.assertEqual(
                est["existing_local_inventory"]["devkit_archive"],
                str((downloads / "completed" / "ILSVRC2012_devkit_t12.tar.gz").resolve()),
            )
            self.assertEqual(
                est["existing_local_inventory"]["train_bbox"],
                str((downloads / "completed" / "ILSVRC2012_bbox_train_v2.tar.gz").resolve()),
            )
            self.assertIn("ILSVRC2012_img_val.tar", est["existing_local_inventory"]["missing_selective_downloads"])

    def test_credential_and_url_token_non_leakage_on_errors(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            downloads = tmp / "downloads"
            payload = _make_targz_bytes([("a.xml", b"<annotation/>")])
            server = ThreadingHTTPServer(("127.0.0.1", 0), _AcceptanceHandler)
            server.payload = payload
            server.error_code = 403
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)

            secret = "SUPER_SECRET_CREDENTIAL"
            url = f"http://127.0.0.1:{server.server_port}/fixture.tar.gz?token={secret}"
            torrent_bytes, _ = _make_torrent(
                filename="fixture.tar.gz",
                payload=payload,
                url_list=[url],
                announce=f"http://127.0.0.1:{server.server_port}/announce",
            )
            torrent_path = tmp / "fixture.torrent"
            torrent_path.write_bytes(torrent_bytes)
            plan_path = tmp / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "resources": [
                            {
                                "filename": "fixture.tar.gz",
                                "provider": "127.0.0.1",
                                "url_env": "OSR_TEST_URL",
                                "maximum_bytes": len(payload) + 1024,
                                "md5": hashlib.md5(payload).hexdigest(),
                                "allow_small_whole": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            p_http = subprocess.run(
                [
                    sys.executable,
                    str(DOWNLOAD_SCRIPT),
                    "run",
                    "--root",
                    str(downloads),
                    "--plan",
                    str(plan_path),
                    "--approved",
                    "--retries",
                    "0",
                ],
                cwd=str(REPO_ROOT),
                env=dict(os.environ, OSR_TEST_URL=url),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(p_http.returncode, 0)
            self._assert_no_secret_anywhere(secret, downloads, p_http)

            p_tor = subprocess.run(
                [
                    sys.executable,
                    str(TORRENT_SCRIPT),
                    "start",
                    "--root",
                    str(downloads),
                    "--torrent",
                    str(torrent_path),
                    "--plan",
                    str(plan_path),
                    "--retries",
                    "0",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(p_tor.returncode, 0)
            self._assert_no_secret_anywhere(secret, downloads, p_tor)

    def test_phase1_plan_contract_and_gitignore_hygiene(self):
        plan_text = (REPO_ROOT / "configs" / "annotations.plan.json").read_text(encoding="utf-8")
        self.assertNotIn("http://", plan_text)
        self.assertNotIn("https://", plan_text)
        self.assertNotIn("token=", plan_text)
        plan = json.loads(plan_text)
        by_name = {r["filename"]: r for r in plan["resources"]}
        self.assertEqual(
            set(by_name),
            {"ILSVRC2012_bbox_train_v2.tar.gz", "ILSVRC2012_devkit_t12.tar.gz"},
        )
        self.assertEqual(by_name["ILSVRC2012_bbox_train_v2.tar.gz"]["md5"], "9271167e2176350e65cfe4e546f14b17")
        self.assertEqual(by_name["ILSVRC2012_devkit_t12.tar.gz"]["md5"], "fa75699e90414af021442c21a62c3abf")

        for ignored_name in ("sample.torrent", "sample.tgz", "sample.tar.gz"):
            proc = subprocess.run(
                ["git", "check-ignore", "-q", ignored_name],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, f"Expected .gitignore to ignore {ignored_name}")


if __name__ == "__main__":
    unittest.main()
