"""Loopback only. Exercise real process exits, retries and validator failures."""
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT/"scripts/download_imagenet.py"
TORRENT_SCRIPT = REPO_ROOT/"scripts/download_torrent.py"
if str(REPO_ROOT/"scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT/"scripts"))
import download_torrent  # noqa: E402
DATA = bytes(range(256))*18000
CHUNK = 4*1024*1024


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length",str(len(DATA)))
        self.end_headers()

    def do_GET(self):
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
        self.send_response(200 if mode=="ignore" else 206)
        self.send_header("ETag",'"changed"' if mode=="changed" else '"stable"')
        self.send_header("Content-Length",str(len(DATA)-start))
        if mode!="ignore":
            self.send_header("Content-Range",f"bytes {start+int(mode=='wrong')}-{len(DATA)-1}/{len(DATA)}")
        self.end_headers()
        body = DATA[start:]
        if mode in ("interrupt","retry"):
            body = DATA[:CHUNK]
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

        if self.server.redirect_to:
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
        if self.server.pause_after_calls and len(self.server.range_calls) >= self.server.pause_after_calls:
            (self.server.root / "STOP").touch()
        chunk = self.server.payload[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.server.payload)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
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


if __name__=="__main__":
    unittest.main()
