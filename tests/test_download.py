"""Loopback only. Exercise real process exits, retries and validator failures."""
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT/"scripts/download_imagenet.py"
TORRENT_SCRIPT = REPO_ROOT/"scripts/download_torrent.py"
if str(REPO_ROOT/"scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT/"scripts"))
import download_imagenet  # noqa: E402
import download_torrent  # noqa: E402
DATA = bytes(range(256))*18000
CHUNK = 4*1024*1024
CHECKPOINT_BYTES = download_imagenet.CHECKPOINT_BYTES


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _payload(self):
        return getattr(self.server, "payload", DATA)

    def do_HEAD(self):
        payload = self._payload()
        self.send_response(200)
        self.send_header("Content-Length",str(len(payload)))
        self.end_headers()

    def do_GET(self):
        payload = self._payload()
        redirect_to = getattr(self.server, "redirect_to", None)
        if redirect_to and not self.path.startswith("/actual"):
            self.send_response(302)
            self.send_header("Location", redirect_to)
            self.end_headers()
            return
        start = int(self.headers["Range"].split("=")[1][:-1])
        self.server.calls.append((start,self.headers.get("If-Range")))
        mode = self.server.mode
        if mode=="pause":
            (self.server.root/"STOP").touch()
        if mode=="416":
            self.send_error(416)
            return
        if mode=="expire":
            self.send_error(403)
            return
        if mode=="ignore":
            start=0
        force_200 = mode in ("ignore", "force_200")
        self.send_response(200 if force_200 else 206)
        self.send_header("ETag",'"changed"' if mode=="changed" else '"stable"')
        self.send_header("Content-Length",str(len(payload)-start))
        if not force_200:
            self.send_header("Content-Range",f"bytes {start+int(mode=='wrong')}-{len(payload)-1}/{len(payload)}")
        self.end_headers()
        body = payload[start:]
        if mode in ("interrupt","retry"):
            body = payload[:CHUNK]
            self.server.mode="normal"
        if mode=="corrupt":
            body = body[:-1]+b"X"
        try:
            self.wfile.write(body)
        except OSError:
            pass


class Recovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.server = ThreadingHTTPServer(("127.0.0.1",0), Handler)
        self.server.calls=[]
        self.server.root=self.root
        self.server.mode="normal"
        thread = threading.Thread(target=self.server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.plan = self.root/"plan.json"
        entry = dict(filename="fixture.bin",provider="127.0.0.1",expected_bytes=len(DATA),
                     sha256=hashlib.sha256(DATA).hexdigest(),url_env="OSR_TEST_URL")
        self.plan.write_text(json.dumps(dict(resources=[entry])))
        self.part = self.root/"partial/fixture.bin.part"
        self.final = self.root/"completed/fixture.bin"
        self.manifest = self.root/"download_manifest.json"

    def command(self, action="run", fail=False, retries=0):
        url=f"http://127.0.0.1:{self.server.server_port}/fixture?token=SECRET"
        result = subprocess.run([sys.executable,str(SCRIPT),action,"--root",str(self.root),
                                 "--approved","--plan",str(self.plan),"--retries",str(retries)],
                                env=dict(os.environ,OSR_TEST_URL=url),capture_output=True,timeout=45)
        self.assertEqual(result.returncode!=0,fail,result.stderr)
        self.assertNotIn("SECRET",self.manifest.read_text())
        self.assertNotIn(b"SECRET",result.stdout+result.stderr)

    def test_resume_across_processes(self):
        self.server.mode="interrupt"
        self.command(fail=True)
        self.assertEqual(self.part.read_bytes(),DATA[:CHUNK])
        self.assertFalse(self.final.exists())
        for mode in ("ignore","changed","wrong","416","expire"):
            self.server.mode=mode
            self.command(fail=True)
            self.assertEqual(self.part.read_bytes(),DATA[:CHUNK])
            self.assertFalse(self.final.exists())
        self.server.mode="normal"
        self.command()
        self.assertEqual(self.server.calls[-1],(CHUNK,'"stable"'))
        self.assertEqual(self.final.read_bytes(),DATA)
        self.assertFalse(self.part.exists())
        calls=len(self.server.calls)
        self.command()
        self.command("verify")
        self.command("status")
        self.assertEqual(len(self.server.calls),calls)
        self.final.write_bytes(b"broken")
        self.command("verify",fail=True)

    def test_discover_pause_resume(self):
        plan=json.loads(self.plan.read_text())
        entry=plan["resources"][0]
        entry["maximum_bytes"]=entry.pop("expected_bytes")
        self.plan.write_text(json.dumps(plan))
        self.server.mode="pause"
        self.command()
        state=json.loads(self.manifest.read_text())["fixture.bin"]
        self.assertEqual(state["status"],"paused")
        self.assertEqual(state["expected_bytes"],len(DATA))
        self.server.mode="normal"
        self.command()
        self.assertEqual(self.final.read_bytes(),DATA)

    def test_retry(self):
        self.server.mode="retry"
        self.command(retries=1)
        self.assertEqual(self.server.calls,[(0,None),(CHUNK,'"stable"')])
        self.assertEqual(self.final.read_bytes(),DATA)

    def test_corrupt(self):
        self.server.mode="corrupt"
        self.command(fail=True)
        self.assertTrue(self.part.exists())
        self.assertFalse(self.final.exists())

    def test_local_corruption(self):
        self.server.mode="interrupt"
        self.command(fail=True)
        self.part.write_bytes(b"z"*CHUNK)
        self.command(fail=True)
        self.assertEqual(len(self.server.calls),1)
        self.assertFalse(self.final.exists())

    def test_allowed_hosts_relative_redirect_and_require_range_resume(self):
        # Resource-specific allowed_hosts excluding 127.0.0.1 rejects before HTTP call
        plan = json.loads(self.plan.read_text())
        plan["resources"][0]["allowed_hosts"] = ["image-net.org"]
        self.plan.write_text(json.dumps(plan))
        self.command(fail=True)
        self.assertEqual(self.server.calls, [])

        # Relative redirect resolved via urljoin is checked against allowed_redirect_hosts
        plan["resources"][0]["allowed_hosts"] = ["127.0.0.1"]
        plan["resources"][0]["allowed_redirect_hosts"] = ["image-net.org"]
        self.plan.write_text(json.dumps(plan))
        self.server.redirect_to = "/actual?token=SECRET"
        self.command(fail=True)
        self.assertEqual(self.server.calls, [])

        # Approving 127.0.0.1 in allowed_redirect_hosts allows relative redirect without leaking token
        plan["resources"][0]["allowed_redirect_hosts"] = ["127.0.0.1"]
        self.plan.write_text(json.dumps(plan))
        self.command(fail=False)
        self.assertEqual(self.final.read_bytes(), DATA)

        # require_range_resume=True + allow_small_whole=False rejects HTTP 200 on offset 0
        self.final.unlink()
        self.manifest.unlink()
        self.server.redirect_to = None
        self.server.mode = "force_200"
        plan["resources"][0]["require_range_resume"] = True
        plan["resources"][0]["allow_small_whole"] = False
        self.plan.write_text(json.dumps(plan))
        self.command(fail=True)
        self.assertFalse(self.final.exists())

        # Combining require_range_resume=True and allow_small_whole=True is rejected
        plan["resources"][0]["allow_small_whole"] = True
        self.plan.write_text(json.dumps(plan))
        self.command(fail=True)

    def test_checkpoint_bytes_batching_and_reconcile_orphan_recovery(self):
        # 20 MiB payload exceeds CHECKPOINT_BYTES (16 MiB)
        big_len = 20 * 1024 * 1024
        big_payload = (os.urandom(1024 * 1024) if False else (bytes(range(256)) * 4096)) * 20
        self.assertEqual(len(big_payload), big_len)
        self.server.payload = big_payload
        plan = {
            "resources": [
                {
                    "filename": "fixture.bin",
                    "provider": "127.0.0.1",
                    "expected_bytes": big_len,
                    "maximum_bytes": big_len,
                    "sha256": hashlib.sha256(big_payload).hexdigest(),
                    "url_env": "OSR_TEST_URL",
                    "require_range_resume": True,
                    "allow_small_whole": False,
                }
            ]
        }
        self.plan.write_text(json.dumps(plan))
        self.server.mode = "interrupt"
        self.command(fail=True)
        self.assertEqual(self.part.stat().st_size, CHUNK)

        # Simulate crash with uncommitted 5 MiB tail (> 4 MiB CHUNK, <= 16 MiB CHECKPOINT_BYTES)
        tail = big_payload[CHUNK : CHUNK + 5 * 1024 * 1024]
        with self.part.open("ab") as f:
            f.write(tail)
        self.server.mode = "normal"
        self.command(fail=False)
        self.assertEqual(self.final.read_bytes(), big_payload)
        orphans = list((self.root / "partial").glob("fixture.bin.orphan-*"))
        self.assertEqual(len(orphans), 1)
        self.assertEqual(orphans[0].read_bytes(), tail)

        # Uncommitted tail > CHECKPOINT_BYTES must be rejected cleanly
        state_over = {
            "current_bytes": CHUNK,
            "chunks": [[CHUNK, hashlib.sha256(big_payload[:CHUNK]).hexdigest()]],
        }
        over_part = self.root / "partial" / "over.part"
        over_part.write_bytes(big_payload[:CHUNK] + b"X" * (CHECKPOINT_BYTES + 1))
        with self.assertRaises(download_imagenet.Unsafe):
            download_imagenet.reconcile(over_part, state_over)

    def test_duplicate_writer_lock_blocks_concurrent_run(self):
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "partial").mkdir(exist_ok=True)
        sentinel = json.dumps({"sentinel": {"status": "complete"}})
        self.manifest.write_text(sentinel, encoding="utf-8")
        with download_imagenet.lock(self.root):
            url = f"http://127.0.0.1:{self.server.server_port}/fixture?token=SECRET"
            res = subprocess.run(
                [sys.executable, str(SCRIPT), "run", "--root", str(self.root), "--approved", "--plan", str(self.plan)],
                env=dict(os.environ, OSR_TEST_URL=url),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Another writer holds this directory", res.stdout + res.stderr)
            self.assertNotIn("SECRET", res.stdout + res.stderr)
            self.assertEqual(self.manifest.read_text(encoding="utf-8"), sentinel)
            self.assertEqual(list((self.root / "partial").iterdir()), [])


def _make_targz_bytes(members: list[tuple[str, bytes, int | None, str | None]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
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


def _incompressible_bytes(size: int) -> bytes:
    blocks = []
    cur = b"osr-seed"
    total = 0
    while total < size:
        cur = hashlib.sha256(cur).digest()
        blocks.append(cur)
        total += len(cur)
    return b"".join(blocks)[:size]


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


def _make_torrent(
    *,
    filename: str,
    payload: bytes,
    piece_length: int = 32768,
    url_list: list[str] | str | None = None,
    announce: str | None = None,
    extra_info: dict | None = None,
) -> tuple[bytes, str]:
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
    if extra_info:
        info.update(extra_info)
    raw_info = _bencode(info)
    info_hash = hashlib.sha1(raw_info).hexdigest()
    root_dict: dict[bytes, object] = {b"info": info}
    if url_list is not None:
        if isinstance(url_list, str):
            root_dict[b"url-list"] = url_list.encode("utf-8")
        else:
            root_dict[b"url-list"] = [u.encode("utf-8") for u in url_list]
    if announce is not None:
        root_dict[b"announce"] = announce.encode("utf-8")
    return _bencode(root_dict), info_hash


class LocalRegisterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "downloads"
        self.staging = self.base / "staging"
        self.staging.mkdir()
        self.archive_bytes = _make_targz_bytes([("pkg/data.txt", b"hello-osr\n", None, None)])
        self.md5 = hashlib.md5(self.archive_bytes).hexdigest()
        self.sha256 = hashlib.sha256(self.archive_bytes).hexdigest()
        self.plan = self.base / "plan.json"
        self.plan.write_text(
            json.dumps(
                {
                    "resources": [
                        {
                            "filename": "sample_devkit.tar.gz",
                            "provider": "image-net.org",
                            "url_env": "OSR_UNUSED_URL",
                            "maximum_bytes": len(self.archive_bytes) + 1024,
                            "md5": self.md5,
                            "allow_small_whole": True,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

    def _run_cli(self, *args, fail=False):
        res = subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode != 0, fail, res.stdout + res.stderr)
        return res

    def test_register_reuse_run_verify_and_move(self):
        src = self.staging / "sample_devkit.tar.gz"
        src.write_bytes(self.archive_bytes)
        # No --approved needed for local register
        self._run_cli("register", "--root", str(self.root), "--plan", str(self.plan), "--file", str(src))
        self.assertTrue(src.exists())
        final = self.root / "completed" / "sample_devkit.tar.gz"
        self.assertEqual(final.read_bytes(), self.archive_bytes)

        manifest_path = self.root / "download_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = manifest["sample_devkit.tar.gz"]
        self.assertEqual(entry["status"], "complete")
        self.assertEqual(entry["verified_sha256"], self.sha256)
        self.assertEqual(entry["expected_bytes"], len(self.archive_bytes))
        self.assertEqual(entry["acquisition_method"], "local_register")

        # verify and run (with no OSR_UNUSED_URL set -> zero HTTP HEAD/GET)
        self._run_cli("verify", "--root", str(self.root))
        self._run_cli("run", "--root", str(self.root), "--plan", str(self.plan), "--approved")

        # --move when source is already final must NOT self-delete
        self._run_cli(
            "register",
            "--root",
            str(self.root),
            "--plan",
            str(self.plan),
            "--file",
            str(final),
            "--move",
        )
        self.assertTrue(final.exists())

        # --move from external staging unlinks source after manifest save & verification
        self._run_cli(
            "register",
            "--root",
            str(self.root),
            "--plan",
            str(self.plan),
            "--file",
            str(src),
            "--move",
        )
        self.assertFalse(src.exists())
        self.assertTrue(final.exists())

    def test_register_rejects_bad_inputs_even_if_final_exists(self):
        # First register valid archive
        good = self.staging / "sample_devkit.tar.gz"
        good.write_bytes(self.archive_bytes)
        self._run_cli("register", "--root", str(self.root), "--plan", str(self.plan), "--file", str(good), "--move")
        final = self.root / "completed" / "sample_devkit.tar.gz"
        manifest_path = self.root / "download_manifest.json"
        before_manifest = manifest_path.read_text(encoding="utf-8")

        bad_cases = [
            # MD5 mismatch with valid archive structure
            _make_targz_bytes([("pkg/data.txt", b"wrong-bytes\n", None, None)]),
            # Traversal tar member
            _make_targz_bytes([("../evil.txt", b"pwn", None, None)]),
            # Symlink tar member
            _make_targz_bytes([("pkg/link", b"", tarfile.SYMTYPE, "data.txt")]),
            # Exceeds maximum_bytes
            _make_targz_bytes([("pkg/big.bin", b"A" * (len(self.archive_bytes) + 5000), None, None)]),
        ]
        bad_dir = self.base / "bad"
        bad_dir.mkdir()
        for idx, payload in enumerate(bad_cases):
            bad_file = bad_dir / "sample_devkit.tar.gz"
            bad_file.write_bytes(payload)
            self._run_cli(
                "register",
                "--root",
                str(self.root),
                "--plan",
                str(self.plan),
                "--file",
                str(bad_file),
                "--move",
                fail=True,
            )
            # Source untouched, final untouched, manifest unmodified
            self.assertEqual(bad_file.read_bytes(), payload, f"case {idx} modified bad source")
            self.assertEqual(final.read_bytes(), self.archive_bytes, f"case {idx} modified final")
            self.assertEqual(manifest_path.read_text(encoding="utf-8"), before_manifest)


class TorrentHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/announce"):
            resp = _bencode({b"complete": 7, b"incomplete": 2, b"interval": 60})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
            return

        if self.server.redirect_to and not self.path.startswith("/actual"):
            self.send_response(302)
            self.send_header("Location", self.server.redirect_to)
            self.end_headers()
            return

        rng = self.headers.get("Range", "")
        if not rng.startswith("bytes="):
            self.send_error(400)
            return
        start_s, end_s = rng[len("bytes=") :].split("-", 1)
        start, end = int(start_s), int(end_s)
        self.server.range_calls.append((start, end))

        on_request = getattr(self.server, "on_request", None)
        if on_request is not None:
            on_request(len(self.server.range_calls), start, end)

        if getattr(self.server, "return_503_count", 0) > 0:
            self.server.return_503_count -= 1
            self.send_error(503)
            return

        if self.server.pause_after_calls and len(self.server.range_calls) >= self.server.pause_after_calls:
            (self.server.root / "STOP").touch()
        chunk = self.server.payload[start : end + 1]
        if getattr(self.server, "force_200", False):
            self.send_response(200)
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.server.payload)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        interrupt_at = getattr(self.server, "interrupt_after_bytes", 0)
        if interrupt_at and len(chunk) > interrupt_at:
            self.server.interrupt_after_bytes = 0
            try:
                self.wfile.write(chunk[:interrupt_at])
                self.wfile.flush()
            except OSError:
                pass
            return
        self.wfile.write(chunk)


class TorrentWebSeedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "downloads"
        self.filename = "fixture_bbox.tar.gz"
        # > 100 KiB incompressible tar.gz -> 4 pieces at 32 KiB
        self.payload = _make_targz_bytes(
            [("Annotation/n01440764/1.xml", _incompressible_bytes(110000), None, None)]
        )
        self.assertGreater(len(self.payload), 3 * 32768)
        self.md5 = hashlib.md5(self.payload).hexdigest()
        self.sha256 = hashlib.sha256(self.payload).hexdigest()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), TorrentHandler)
        self.server.payload = self.payload
        self.server.root = self.root
        self.server.range_calls = []
        self.server.pause_after_calls = 0
        self.server.redirect_to = None
        self.server.return_503_count = 0
        self.server.force_200 = False
        self.server.interrupt_after_bytes = 0
        self.server.on_request = None
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

        self.plan = self.base / "plan.json"
        self.plan.write_text(
            json.dumps(
                {
                    "resources": [
                        {
                            "filename": self.filename,
                            "provider": "image-net.org",
                            "url_env": "OSR_UNUSED_URL",
                            "maximum_bytes": len(self.payload) + 10000,
                            "md5": self.md5,
                            "allow_small_whole": True,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        port = self.server.server_port
        self.webseed_url = f"http://127.0.0.1:{port}/{self.filename}?token=SECRET"
        self.announce_url = f"http://127.0.0.1:{port}/announce"
        torrent_bytes, self.info_hash = _make_torrent(
            filename=self.filename,
            payload=self.payload,
            piece_length=32768,
            url_list=[
                f"http://www.image-net.org/nonpub/{self.filename}",  # rejected plaintext HTTP
                self.webseed_url,
            ],
            announce=self.announce_url,
        )
        self.torrent_path = self.base / f"{self.filename}.torrent"
        self.torrent_path.write_bytes(torrent_bytes)

    def _run_torrent(self, *args, fail=False):
        res = subprocess.run(
            [sys.executable, str(TORRENT_SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode != 0, fail, res.stdout + res.stderr)
        self.assertNotIn("SECRET", res.stdout + res.stderr)
        tstate = self.root / "partial" / f"{self.filename}.torrent_state.json"
        if tstate.exists():
            self.assertNotIn("SECRET", tstate.read_text(encoding="utf-8"))
        manifest = self.root / "download_manifest.json"
        if manifest.exists():
            self.assertNotIn("SECRET", manifest.read_text(encoding="utf-8"))
        return res

    def test_bencode_and_torrent_validation(self):
        # Trailing bytes
        with self.assertRaises(download_torrent.Unsafe):
            download_torrent.bdecode(b"d1:ai1eeTRAILING")
        # Leading zero integer & negative zero
        with self.assertRaises(download_torrent.Unsafe):
            download_torrent.bdecode(b"i01e")
        with self.assertRaises(download_torrent.Unsafe):
            download_torrent.bdecode(b"i-0e")
        # Negative string length
        with self.assertRaises(download_torrent.Unsafe):
            download_torrent.bdecode(b"-2:ab")

        # Multi-file torrent rejected
        bad_multi = self.base / "multi.torrent"
        bad_bytes, _ = _make_torrent(
            filename=self.filename,
            payload=self.payload,
            extra_info={b"files": [{b"length": len(self.payload), b"path": [b"a.xml"]}]},
        )
        bad_multi.write_bytes(bad_bytes)
        with self.assertRaises(download_torrent.Unsafe):
            download_torrent.parse_torrent(bad_multi)

        # Piece length mismatch rejected
        bad_pieces_t = self.base / "bad_pieces.torrent"
        bad_p_bytes, _ = _make_torrent(
            filename=self.filename,
            payload=self.payload,
            extra_info={b"pieces": b"\x00" * 20},
        )
        bad_pieces_t.write_bytes(bad_p_bytes)
        with self.assertRaises(download_torrent.Unsafe):
            download_torrent.parse_torrent(bad_pieces_t)

        # Raw info_hash mismatch rejected by CLI
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            "0" * 40,
            fail=True,
        )

        # Filename mismatch with plan rejected
        wrong_name_bytes, _ = _make_torrent(
            filename="other_name.tar.gz",
            payload=self.payload,
            url_list=[self.webseed_url],
        )
        wrong_name_t = self.base / "wrong_name.torrent"
        wrong_name_t.write_bytes(wrong_name_bytes)
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(wrong_name_t),
            "--plan",
            str(self.plan),
            fail=True,
        )

        # Length exceeding maximum_bytes rejected
        oversized = _incompressible_bytes(len(self.payload) + 20000)
        oversized_bytes, _ = _make_torrent(
            filename=self.filename,
            payload=oversized,
            url_list=[self.webseed_url],
        )
        oversized_t = self.base / "oversized.torrent"
        oversized_t.write_bytes(oversized_bytes)
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(oversized_t),
            "--plan",
            str(self.plan),
            fail=True,
        )

    def test_rejects_plaintext_http_and_unapproved_redirect(self):
        # Torrent with only non-loopback http:// url-list must fail with zero HTTP calls
        http_only, _ = _make_torrent(
            filename=self.filename,
            payload=self.payload,
            url_list=[f"http://www.image-net.org/{self.filename}?token=SECRET"],
        )
        t_http = self.base / "http_only.torrent"
        t_http.write_bytes(http_only)
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(t_http),
            "--plan",
            str(self.plan),
            "--skip-tracker-probe",
            fail=True,
        )
        self.assertEqual(self.server.range_calls, [])

        # Redirect to unapproved host must fail without leaking redirect token
        self.server.redirect_to = f"https://evil.example.com/{self.filename}?token=SECRET"
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--retries",
            "0",
            "--skip-tracker-probe",
            fail=True,
        )

    def test_pause_recheck_tampered_piece_and_resume_to_complete(self):
        # Pause mid-transfer during 2nd 2-piece batch (after piece 2 verifies, before piece 3)
        self.server.pause_after_calls = 2
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
            "--batch-pieces",
            "2",
        )
        tpart = self.root / "partial" / f"{self.filename}.torrent.part"
        tstate_path = self.root / "partial" / f"{self.filename}.torrent_state.json"
        self.assertTrue(tpart.exists())
        tstate = json.loads(tstate_path.read_text(encoding="utf-8"))
        self.assertEqual(tstate["status"], "paused")
        self.assertEqual(tstate["verified_pieces"], 3)
        self.assertEqual(tstate["bitmask"], "1110")
        self.assertEqual(tstate["rejected_webseed_count"], 1)
        self.assertEqual(tstate["tracker_probe"][0]["complete"], 7)

        # Tamper piece 0 and piece 2 inside .torrent.part and run recheck
        with tpart.open("r+b") as pf:
            pf.seek(100)
            pf.write(b"CORRUPT!" * 16)
            pf.seek(2 * 32768 + 100)
            pf.write(b"CORRUPT!" * 16)
        self._run_torrent(
            "recheck",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
        )
        tstate = json.loads(tstate_path.read_text(encoding="utf-8"))
        self.assertEqual(tstate["status"], "rechecked")
        self.assertEqual(tstate["bitmask"], "0100")
        self.assertEqual(tstate["verified_pieces"], 1)

        # Resume to completion (only pieces 0, 2, 3 fetched!)
        self.server.pause_after_calls = 0
        self.server.range_calls.clear()
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
            "--batch-pieces",
            "2",
        )
        # Verify batch 1 was piece 0 (0..32767) and batch 2 was pieces 2..3 (65536..len-1)
        self.assertEqual(self.server.range_calls, [(0, 32767), (65536, len(self.payload) - 1)])

        final = self.root / "completed" / self.filename
        self.assertEqual(final.read_bytes(), self.payload)
        self.assertFalse(tpart.exists())

        manifest = json.loads((self.root / "download_manifest.json").read_text(encoding="utf-8"))
        rec = manifest[self.filename]
        self.assertEqual(rec["status"], "complete")
        self.assertEqual(rec["verified_sha256"], self.sha256)
        self.assertEqual(rec["md5"], self.md5)
        self.assertEqual(rec["acquisition_method"], "torrent_webseed")
        self.assertEqual(rec["torrent_info_hash"], self.info_hash)

        # Both download_torrent.py and download_imagenet.py verify/status/run succeed with zero extra HTTP calls
        self._run_torrent(
            "verify",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
        )
        # verify without --plan must still enforce --expected-info-hash format and match
        self._run_torrent(
            "verify",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--expected-info-hash",
            self.info_hash.upper(),
        )
        for bad_ih in ("0" * 40, "not-a-hash", ""):
            self._run_torrent(
                "verify",
                "--root",
                str(self.root),
                "--torrent",
                str(self.torrent_path),
                "--expected-info-hash",
                bad_ih,
                fail=True,
            )
        self._run_torrent("status", "--root", str(self.root))

        for action_args in (
            ["verify", "--root", str(self.root)],
            ["status", "--root", str(self.root)],
            ["run", "--root", str(self.root), "--plan", str(self.plan), "--approved"],
        ):
            res = subprocess.run(
                [sys.executable, str(SCRIPT), *action_args],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_init_manifest_schema_live_pause_recheck_status_and_cross_tool(self):
        # 1) init registers persistent state cleanly before any download
        res_init = self._run_torrent(
            "init",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
        )
        init_out = json.loads(res_init.stdout)
        self.assertEqual(init_out["status"], "initialized")
        self.assertEqual(init_out["verified_pieces"], 0)
        self.assertEqual(self.server.range_calls, [])

        manifest_path = self.root / "download_manifest.json"
        tstate_path = (self.root / "partial" / f"{self.filename}.torrent_state.json").resolve()
        tpart = (self.root / "partial" / f"{self.filename}.torrent.part").resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rec = manifest[self.filename]
        self.assertEqual(rec["status"], "initialized")
        expected_fixed_keys = {
            "resource_id",
            "dataset_version",
            "provider",
            "filename",
            "expected_bytes",
            "sha256",
            "md5",
            "partial_path",
            "final_path",
        }
        self.assertTrue(expected_fixed_keys.issubset(rec.keys()))
        self.assertEqual(rec["torrent_partial_path"], str(tpart))
        self.assertEqual(rec["torrent_state_path"], str(tstate_path))
        self.assertEqual(rec["verified_pieces"], 0)
        self.assertEqual(rec["current_bytes"], 0)
        self.assertEqual(rec["acquisition_method"], "torrent_webseed")
        self.assertEqual(rec["torrent_info_hash"], self.info_hash)

        # Cross-tool rejection on incomplete torrent_webseed entry
        res_cross = subprocess.run(
            [sys.executable, str(SCRIPT), "run", "--root", str(self.root), "--plan", str(self.plan), "--approved"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(res_cross.returncode, 0)
        self.assertIn("Incomplete torrent transfer; resume via download_torrent.py", res_cross.stdout + res_cross.stderr)

        # 2) start after init resumes without "Resource plan changed", pausing mid-transfer
        self.server.pause_after_calls = 2
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
            "--batch-pieces",
            "2",
            "--skip-tracker-probe",
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rec = manifest[self.filename]
        self.assertEqual(rec["status"], "paused")
        self.assertEqual(rec["verified_pieces"], 3)
        self.assertEqual(rec["current_bytes"], 3 * 32768)
        self.assertEqual(rec["torrent_partial_path"], str(tpart))

        # 3) Tamper piece 0 and recheck -> syncs download_manifest.json
        with tpart.open("r+b") as pf:
            pf.seek(50)
            pf.write(b"BAD!" * 16)
        self._run_torrent(
            "recheck",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rec = manifest[self.filename]
        self.assertEqual(rec["status"], "rechecked")
        self.assertEqual(rec["verified_pieces"], 2)
        self.assertEqual(rec["current_bytes"], 2 * 32768)
        self.assertIsNone(rec["last_error"])

        # 4) Compact status output omits bitmask & chunks and never leaks SECRET
        res_status = self._run_torrent("status", "--root", str(self.root))
        status_json = json.loads(res_status.stdout)
        t_out = status_json["torrents"][f"{self.filename}.torrent_state.json"]
        self.assertNotIn("bitmask", t_out)
        self.assertEqual(t_out["verified_pieces"], 2)
        self.assertEqual(t_out["total_pieces"], 4)
        self.assertEqual(t_out["current_bytes"], 2 * 32768)
        self.assertEqual(t_out["expected_bytes"], len(self.payload))
        self.assertNotIn("chunks", status_json["manifest"][self.filename])

    def test_transient_503_retry_and_midbatch_exception_checkpoint(self):
        manifest_path = self.root / "download_manifest.json"
        tstate_path = self.root / "partial" / f"{self.filename}.torrent_state.json"
        observed_retry = []

        def _capture_retry(call_idx, _start, _end):
            if call_idx == 2 and manifest_path.exists():
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                observed_retry.append(dict(m[self.filename]))

        # 1) Transient 503 followed by 206 retry -> completes with retry_count >= 1
        self.server.return_503_count = 1
        self.server.on_request = _capture_retry
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
            "--retries",
            "1",
            "--skip-tracker-probe",
        )
        self.server.on_request = None
        self.assertEqual(len(observed_retry), 1)
        self.assertEqual(observed_retry[0]["status"], "retry")
        self.assertEqual(observed_retry[0]["retry_count"], 1)
        self.assertEqual(observed_retry[0]["last_error"], "OSError")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest[self.filename]["status"], "complete")
        self.assertGreaterEqual(manifest[self.filename]["retry_count"], 1)

        # 2) Exhausted 503 retries -> blocked with retry_count >= 1 & last_error recorded
        self.assertTrue((self.root / "completed" / self.filename).exists())
        (self.root / "completed" / self.filename).unlink()
        manifest_path.unlink()
        tstate_path.unlink()
        self.server.return_503_count = 5
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
            "--retries",
            "1",
            "--skip-tracker-probe",
            fail=True,
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest[self.filename]["status"], "blocked")
        self.assertEqual(manifest[self.filename]["retry_count"], 1)
        self.assertEqual(manifest[self.filename]["last_error"], "OSError")

        # 3) Mid-batch EOF exception checkpoints already-verified piece 0 before failing
        manifest_path.unlink()
        tstate_path.unlink()
        tpart = self.root / "partial" / f"{self.filename}.torrent.part"
        if tpart.exists():
            tpart.unlink()
        self.server.return_503_count = 0
        self.server.interrupt_after_bytes = 32768 + 128  # piece 0 complete, piece 1 truncated
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
            "--batch-pieces",
            "2",
            "--retries",
            "0",
            "--skip-tracker-probe",
            fail=True,
        )
        tstate = json.loads(tstate_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(tstate["verified_pieces"], 1)
        self.assertEqual(tstate["bitmask"], "1000")
        self.assertEqual(tstate["current_bytes"], 32768)
        self.assertEqual(manifest[self.filename]["verified_pieces"], 1)
        self.assertEqual(manifest[self.filename]["current_bytes"], 32768)
        self.assertEqual(manifest[self.filename]["status"], "blocked")
        self.assertEqual(manifest[self.filename]["last_error"], "ConnectionError")

    def test_webseed_allowlist_wildcard_relative_redirect_and_require_range(self):
        # Unit checks on wildcard & global floor enforcement
        self.assertTrue(download_torrent.is_allowed_webseed_host("archive.org", ["archive.org"]))
        self.assertTrue(download_torrent.is_allowed_webseed_host("ia800100.archive.org", ["*.archive.org"]))
        self.assertFalse(download_torrent.is_allowed_webseed_host("archive.org", ["*.archive.org"]))
        self.assertFalse(download_torrent.is_allowed_webseed_host("archive.org.evil.com", ["*.archive.org"]))
        self.assertFalse(download_torrent.is_allowed_webseed_host("evil.com", ["evil.com", "*.evil.com"]))

        # 1) Plan allowlist excluding 127.0.0.1 rejects loopback webseed before HTTP calls
        plan_obj = json.loads(self.plan.read_text(encoding="utf-8"))
        plan_obj["resources"][0]["allowed_webseed_hosts"] = ["archive.org", "*.archive.org"]
        self.plan.write_text(json.dumps(plan_obj), encoding="utf-8")
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--skip-tracker-probe",
            fail=True,
        )
        self.assertEqual(self.server.range_calls, [])

        # 2) Relative redirect resolved via urljoin rejected if host not in allowed_webseed_redirect_hosts
        plan_obj["resources"][0]["allowed_webseed_hosts"] = ["127.0.0.1"]
        plan_obj["resources"][0]["allowed_webseed_redirect_hosts"] = ["archive.org", "*.archive.org"]
        self.plan.write_text(json.dumps(plan_obj), encoding="utf-8")
        self.server.redirect_to = "/actual?token=SECRET"
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--retries",
            "0",
            "--skip-tracker-probe",
            fail=True,
        )
        self.assertEqual(self.server.range_calls, [])

        # 3) Relative redirect succeeds when allowed_webseed_redirect_hosts includes 127.0.0.1
        plan_obj["resources"][0]["allowed_webseed_redirect_hosts"] = ["127.0.0.1"]
        self.plan.write_text(json.dumps(plan_obj), encoding="utf-8")
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--retries",
            "0",
            "--skip-tracker-probe",
        )
        self.assertTrue((self.root / "completed" / self.filename).is_file())

        # 4) require_range_resume=True + allow_small_whole=False rejects HTTP 200
        (self.root / "completed" / self.filename).unlink()
        (self.root / "download_manifest.json").unlink()
        (self.root / "partial" / f"{self.filename}.torrent_state.json").unlink()
        self.server.redirect_to = None
        self.server.force_200 = True
        plan_obj["resources"][0]["require_range_resume"] = True
        plan_obj["resources"][0]["allow_small_whole"] = False
        self.plan.write_text(json.dumps(plan_obj), encoding="utf-8")
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--retries",
            "0",
            "--skip-tracker-probe",
            fail=True,
        )
        self.assertFalse((self.root / "completed" / self.filename).exists())

    def test_duplicate_writer_lock_blocks_torrent_start(self):
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "partial").mkdir(exist_ok=True)
        manifest_path = self.root / "download_manifest.json"
        sentinel = json.dumps({"sentinel": {"status": "complete"}})
        manifest_path.write_text(sentinel, encoding="utf-8")
        with download_imagenet.lock(self.root):
            res = self._run_torrent(
                "start",
                "--root",
                str(self.root),
                "--torrent",
                str(self.torrent_path),
                "--plan",
                str(self.plan),
                fail=True,
            )
            self.assertIn("Another writer holds this directory", res.stdout + res.stderr)
            self.assertEqual(manifest_path.read_text(encoding="utf-8"), sentinel)
            self.assertEqual(list((self.root / "partial").iterdir()), [])


class LargeOffsetAndBitmaskTests(unittest.TestCase):
    TRAIN_BYTES = 147_897_477_120  # ILSVRC2012_img_train.tar exact length (> 2^32)
    PIECE_LEN = 4 * 1024 * 1024    # 4 MiB

    def test_piece_bounds_and_bitmask_above_4gib(self):
        total_pieces = math.ceil(self.TRAIN_BYTES / self.PIECE_LEN)
        self.assertEqual(total_pieces, 35262)

        # Piece 1024 starts at exact 4 GiB (2^32)
        off_4g, len_4g = download_torrent.piece_bounds(1024, self.PIECE_LEN, self.TRAIN_BYTES)
        self.assertEqual(off_4g, 1 << 32)
        self.assertEqual(len_4g, self.PIECE_LEN)

        # Piece 1025 is strictly > 4 GiB
        off_gt, len_gt = download_torrent.piece_bounds(1025, self.PIECE_LEN, self.TRAIN_BYTES)
        self.assertEqual(off_gt, (1 << 32) + self.PIECE_LEN)
        self.assertEqual(len_gt, self.PIECE_LEN)

        # Last piece at 147,897,477,120 boundary
        last_idx = total_pieces - 1
        last_off, last_len = download_torrent.piece_bounds(last_idx, self.PIECE_LEN, self.TRAIN_BYTES)
        self.assertEqual(last_off, last_idx * self.PIECE_LEN)
        self.assertEqual(last_off + last_len, self.TRAIN_BYTES)
        self.assertEqual(last_len, self.TRAIN_BYTES - last_idx * self.PIECE_LEN)

        # verified_bytes_from_bitmask across > 4 GiB without allocating 148 GB
        self.assertEqual(
            download_torrent.verified_bytes_from_bitmask("0" * total_pieces, self.PIECE_LEN, self.TRAIN_BYTES),
            0,
        )
        self.assertEqual(
            download_torrent.verified_bytes_from_bitmask("1" * total_pieces, self.PIECE_LEN, self.TRAIN_BYTES),
            self.TRAIN_BYTES,
        )
        mask_only_last = ("0" * (total_pieces - 1)) + "1"
        self.assertEqual(
            download_torrent.verified_bytes_from_bitmask(mask_only_last, self.PIECE_LEN, self.TRAIN_BYTES),
            last_len,
        )
        mask_above_4g = ("1" * 1025) + ("0" * (total_pieces - 1026)) + "1"
        self.assertEqual(
            download_torrent.verified_bytes_from_bitmask(mask_above_4g, self.PIECE_LEN, self.TRAIN_BYTES),
            1025 * self.PIECE_LEN + last_len,
        )

    def test_contiguous_batches_and_64bit_content_range_parsing(self):
        # Contiguous batches across indices > 1024 (> 4 GiB offset)
        flags = ["1"] * 1025 + ["0", "0", "1", "0", "0", "0"]
        batches = download_torrent.contiguous_batches(flags, batch_pieces=2)
        self.assertEqual(batches, [[1025, 1026], [1028, 1029], [1030]])

        # Content-Range regex used by download_imagenet.py & download_torrent.py on > 4 GiB spans
        begin = (1 << 32) + 8192
        end = self.TRAIN_BYTES - 1
        header = f"bytes {begin}-{end}/{self.TRAIN_BYTES}"
        m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", header)
        self.assertIsNotNone(m)
        parsed_begin, parsed_end, parsed_total = map(int, m.groups())
        self.assertEqual(parsed_begin, begin)
        self.assertEqual(parsed_end, end)
        self.assertEqual(parsed_total, self.TRAIN_BYTES)


def _recv_n_exact(conn: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = conn.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("EOF")
        buf.extend(chunk)
    return bytes(buf)


class _LoopbackSeeder:
    def __init__(
        self,
        payload: bytes,
        piece_length: int,
        raw_info_hash: bytes,
        *,
        peer_id: bytes | None = None,
        corrupt_piece_idx: int | None = None,
        pause_after_pieces: int | None = None,
        stop_path: Path | None = None,
        unchoke_delay: float = 0.0,
    ):
        self.payload = payload
        self.piece_length = piece_length
        self.raw_info_hash = raw_info_hash
        self.peer_id = peer_id or (b"-SEED00-" + os.urandom(12))
        self.corrupt_piece_idx = corrupt_piece_idx
        self.pause_after_pieces = pause_after_pieces
        self.stop_path = stop_path
        self.unchoke_delay = unchoke_delay

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]

        self._stop_event = threading.Event()
        self.client_msg_ids: list[int] = []
        self.served_pieces: set[int] = set()
        self.connection_count = 0
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def close(self):
        self._stop_event.set()
        try:
            self.sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def _serve_loop(self):
        while not self._stop_event.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.connection_count += 1
            t = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
            t.start()

    def _handle_client(self, conn: socket.socket):
        total_pieces = math.ceil(len(self.payload) / self.piece_length)
        bytes_sent_per_piece: dict[int, int] = {}
        try:
            conn.settimeout(5.0)
            hs = _recv_n_exact(conn, 68)
            if hs[:20] != b"\x13BitTorrent protocol" or hs[28:48] != self.raw_info_hash:
                return
            conn.sendall(b"\x13BitTorrent protocol" + (b"\x00" * 8) + self.raw_info_hash + self.peer_id)

            bf = bytearray((total_pieces + 7) // 8)
            for i in range(total_pieces):
                bf[i >> 3] |= 1 << (7 - (i & 7))
            conn.sendall(struct.pack("!IB", 1 + len(bf), 5) + bytes(bf))
            if self.unchoke_delay > 0:
                time.sleep(self.unchoke_delay)
            conn.sendall(struct.pack("!IB", 1, 1))  # UNCHOKE

            while not self._stop_event.is_set():
                try:
                    raw_len = _recv_n_exact(conn, 4)
                except (ConnectionError, socket.timeout, OSError):
                    break
                (msg_len,) = struct.unpack("!I", raw_len)
                if msg_len == 0:
                    continue
                msg = _recv_n_exact(conn, msg_len)
                msg_id = msg[0]
                body = msg[1:]
                self.client_msg_ids.append(msg_id)
                if msg_id == 6 and len(body) == 12:
                    p_idx, boff, blen = struct.unpack("!III", body)
                    if (
                        self.pause_after_pieces is not None
                        and self.stop_path is not None
                        and len(self.served_pieces) >= self.pause_after_pieces
                        and p_idx not in self.served_pieces
                    ):
                        time.sleep(0.15)
                        self.stop_path.touch()
                        self._stop_event.wait(3.0)
                        break
                    file_off = p_idx * self.piece_length + boff
                    block = bytearray(self.payload[file_off : file_off + blen])
                    if self.corrupt_piece_idx is not None and p_idx == self.corrupt_piece_idx and block:
                        block[0] ^= 0xFF
                    conn.sendall(struct.pack("!IBII", 9 + len(block), 7, p_idx, boff) + bytes(block))
                    bytes_sent_per_piece[p_idx] = bytes_sent_per_piece.get(p_idx, 0) + len(block)
                    _, expected_plen = download_torrent.piece_bounds(p_idx, self.piece_length, len(self.payload))
                    if bytes_sent_per_piece[p_idx] >= expected_plen:
                        self.served_pieces.add(p_idx)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass


class _PeerTrackerHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if not self.path.startswith("/announce"):
            self.send_error(404)
            return
        self.server.announce_calls.append(self.path)
        ports = list(self.server.peer_ports)
        if self.server.compact:
            peers_val = b"".join(socket.inet_aton("127.0.0.1") + struct.pack("!H", p) for p in ports)
        else:
            peers_val = [{b"ip": b"127.0.0.1", b"port": p} for p in ports]
        resp = _bencode({b"complete": len(ports), b"incomplete": 0, b"interval": 60, b"peers": peers_val})
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)


class PeerWireFallbackTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "downloads"
        self.filename = "fixture_peerwire.tar.gz"
        # > 100 KiB incompressible tar.gz -> 4 pieces at 32 KiB
        self.payload = _make_targz_bytes(
            [("Annotation/n01440764/1.xml", _incompressible_bytes(110000), None, None)]
        )
        self.piece_length = 32768
        self.md5 = hashlib.md5(self.payload).hexdigest()
        self.sha256 = hashlib.sha256(self.payload).hexdigest()

        self.tracker = ThreadingHTTPServer(("127.0.0.1", 0), _PeerTrackerHandler)
        self.tracker.peer_ports = []
        self.tracker.compact = False
        self.tracker.announce_calls = []
        t_thread = threading.Thread(target=self.tracker.serve_forever, daemon=True)
        t_thread.start()
        self.addCleanup(self.tracker.server_close)
        self.addCleanup(self.tracker.shutdown)

        self.announce_url = f"http://127.0.0.1:{self.tracker.server_port}/announce"
        torrent_bytes, self.info_hash = _make_torrent(
            filename=self.filename,
            payload=self.payload,
            piece_length=self.piece_length,
            url_list=[f"http://www.image-net.org/nonpub/{self.filename}"],  # no approved HTTPS web-seed
            announce=self.announce_url,
        )
        self.raw_info_hash = bytes.fromhex(self.info_hash)
        self.torrent_path = self.base / f"{self.filename}.torrent"
        self.torrent_path.write_bytes(torrent_bytes)

        self.plan = self.base / "plan.json"
        self._write_plan(allow_peer_wire=True)

    def _write_plan(self, *, allow_peer_wire: bool | None):
        entry = {
            "filename": self.filename,
            "provider": "image-net.org",
            "url_env": "OSR_UNUSED_URL",
            "expected_bytes": len(self.payload),
            "maximum_bytes": len(self.payload),
            "md5": self.md5,
            "torrent_info_hash": self.info_hash,
            "require_tls": True,
            "require_range_resume": True,
            "allow_small_whole": False,
        }
        if allow_peer_wire is not None:
            entry["allow_peer_wire"] = allow_peer_wire
        self.plan.write_text(json.dumps({"resources": [entry]}), encoding="utf-8")

    def _run_torrent(self, *args, fail=False):
        res = subprocess.run(
            [sys.executable, str(TORRENT_SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(res.returncode != 0, fail, res.stdout + res.stderr)
        return res

    def test_peer_wire_init_pause_recheck_resume_and_cross_tool(self):
        seeder = _LoopbackSeeder(
            self.payload,
            self.piece_length,
            self.raw_info_hash,
            pause_after_pieces=2,
            stop_path=self.root / "STOP",
        )
        self.addCleanup(seeder.close)
        self.tracker.peer_ports = [seeder.port]
        self.tracker.compact = False  # dict-list peers format

        # 1) init succeeds with allow_peer_wire=True + tracker when no approved web-seed exists
        res_init = self._run_torrent(
            "init",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
        )
        self.assertEqual(json.loads(res_init.stdout)["status"], "initialized")
        manifest_path = self.root / "download_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest[self.filename]["acquisition_method"], "torrent_peer_wire")

        # download_imagenet.py run rejects incomplete torrent_peer_wire entry
        res_cross = subprocess.run(
            [sys.executable, str(SCRIPT), "run", "--root", str(self.root), "--plan", str(self.plan), "--approved"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(res_cross.returncode, 0)
        self.assertIn("Incomplete torrent transfer; resume via download_torrent.py", res_cross.stdout + res_cross.stderr)

        # 2) start downloads via BEP-3 peer-wire and pauses cooperatively on STOP
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
            "--skip-tracker-probe",
            "--retries",
            "0",
        )
        tstate_path = self.root / "partial" / f"{self.filename}.torrent_state.json"
        tstate = json.loads(tstate_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(tstate["status"], "paused")
        self.assertEqual(tstate["acquisition_method"], "torrent_peer_wire")
        self.assertGreaterEqual(tstate["verified_pieces"], 2)
        self.assertLess(tstate["verified_pieces"], 4)
        self.assertEqual(manifest[self.filename]["status"], "paused")
        self.assertEqual(manifest[self.filename]["acquisition_method"], "torrent_peer_wire")
        self.assertEqual(manifest[self.filename]["verified_pieces"], tstate["verified_pieces"])
        # Zero-upload verification: client never sent BITFIELD(5), HAVE(4), UNCHOKE(1), or PIECE(7)
        self.assertTrue(set(seeder.client_msg_ids) <= {2, 6}, f"Unexpected client msgs: {seeder.client_msg_ids}")

        # 3) recheck preserves verified pieces
        paused_pieces = tstate["verified_pieces"]
        self._run_torrent(
            "recheck",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
        )
        tstate = json.loads(tstate_path.read_text(encoding="utf-8"))
        self.assertEqual(tstate["status"], "rechecked")
        self.assertEqual(tstate["verified_pieces"], paused_pieces)

        # 4) resume to completion using compact 6-byte peers format
        seeder.pause_after_pieces = None
        self.tracker.compact = True
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
            "--skip-tracker-probe",
            "--retries",
            "0",
        )
        final = self.root / "completed" / self.filename
        self.assertEqual(final.read_bytes(), self.payload)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rec = manifest[self.filename]
        self.assertEqual(rec["status"], "complete")
        self.assertEqual(rec["acquisition_method"], "torrent_peer_wire")
        self.assertEqual(rec["verified_sha256"], self.sha256)
        self.assertEqual(rec["md5"], self.md5)

        # Both verify tools pass after completion
        self._run_torrent(
            "verify",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
        )
        res_v2 = subprocess.run(
            [sys.executable, str(SCRIPT), "verify", "--root", str(self.root)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res_v2.returncode, 0, res_v2.stdout + res_v2.stderr)

    def test_peer_wire_rejects_corrupt_piece_and_falls_back_to_valid_seeder(self):
        corrupt_seeder = _LoopbackSeeder(
            self.payload,
            self.piece_length,
            self.raw_info_hash,
            corrupt_piece_idx=0,
        )
        self.addCleanup(corrupt_seeder.close)

        # 1) Only corrupt seeder -> piece 0 rejected, never written/marked in bitmask, peer banned
        self.tracker.peer_ports = [corrupt_seeder.port]
        res_bad = self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
            "--skip-tracker-probe",
            "--retries",
            "0",
            fail=True,
        )
        self.assertIn("All available BEP-3 peers failed piece SHA-1 verification", res_bad.stdout + res_bad.stderr)
        tstate_path = self.root / "partial" / f"{self.filename}.torrent_state.json"
        tstate = json.loads(tstate_path.read_text(encoding="utf-8"))
        self.assertEqual(tstate["bitmask"], "0000")
        self.assertEqual(tstate["verified_pieces"], 0)
        self.assertEqual(tstate["status"], "blocked")
        self.assertFalse((self.root / "completed" / self.filename).exists())

        # 2) Corrupt seeder + valid seeder -> corrupt peer banned on piece 0, valid seeder completes archive
        valid_seeder = _LoopbackSeeder(
            self.payload,
            self.piece_length,
            self.raw_info_hash,
            unchoke_delay=0.08,
        )
        self.addCleanup(valid_seeder.close)
        self.tracker.peer_ports = [corrupt_seeder.port, valid_seeder.port]
        self._run_torrent(
            "start",
            "--root",
            str(self.root),
            "--torrent",
            str(self.torrent_path),
            "--plan",
            str(self.plan),
            "--expected-info-hash",
            self.info_hash,
            "--skip-tracker-probe",
            "--retries",
            "0",
        )
        final = self.root / "completed" / self.filename
        self.assertEqual(final.read_bytes(), self.payload)
        manifest = json.loads((self.root / "download_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest[self.filename]["status"], "complete")
        self.assertEqual(manifest[self.filename]["verified_sha256"], self.sha256)

    def test_peer_wire_disabled_by_default_and_rejects_nonloopback_http_tracker(self):
        # allow_peer_wire=False and omitted both reject missing HTTPS web-seed without contacting tracker
        for setting in (False, None):
            self._write_plan(allow_peer_wire=setting)
            for action in ("init", "start"):
                res = self._run_torrent(
                    action,
                    "--root",
                    str(self.root),
                    "--torrent",
                    str(self.torrent_path),
                    "--plan",
                    str(self.plan),
                    "--expected-info-hash",
                    self.info_hash,
                    "--skip-tracker-probe",
                    fail=True,
                )
                self.assertIn("No approved HTTPS web-seed URL", res.stdout + res.stderr)
        self.assertEqual(self.tracker.announce_calls, [])

        # announce_peers rejects non-loopback plaintext http:// trackers
        bad_torrent_bytes, _ = _make_torrent(
            filename=self.filename,
            payload=self.payload,
            piece_length=self.piece_length,
            announce="http://tracker.example.com/announce",
        )
        bad_torrent_path = self.base / "nonloopback_http.torrent"
        bad_torrent_path.write_bytes(bad_torrent_bytes)
        parsed = download_torrent.parse_torrent(bad_torrent_path)
        self.assertEqual(download_torrent.announce_peers(parsed, timeout=1.0), [])


if __name__=="__main__":
    unittest.main()
