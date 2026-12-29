"""Unit and isolated loopback integration tests for scripts/download_supervisor.py."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
_src_norm = os.path.normcase(str(SRC_DIR.resolve()))
_scripts_norm = os.path.normcase(str(SCRIPTS_DIR.resolve()))
if not any(os.path.normcase(os.path.abspath(p)) == _src_norm for p in sys.path):
    sys.path.insert(0, str(SRC_DIR))
_src_idx = next(i for i, p in enumerate(sys.path) if os.path.normcase(os.path.abspath(p)) == _src_norm)
if any(i < _src_idx and os.path.normcase(os.path.abspath(p)) == _scripts_norm for i, p in enumerate(sys.path)):
    sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.abspath(p)) != _scripts_norm]
if not any(os.path.normcase(os.path.abspath(p)) == _scripts_norm for p in sys.path):
    sys.path.append(str(SCRIPTS_DIR))

import download_imagenet  # noqa: E402
import download_supervisor  # noqa: E402
import download_torrent  # noqa: E402


def _incompressible_bytes(size: int) -> bytes:
    blocks = []
    cur = b"supervisor-test-seed"
    total = 0
    while total < size:
        cur = hashlib.sha256(cur).digest()
        blocks.append(cur)
        total += len(cur)
    return b"".join(blocks)[:size]


def _make_tar_bytes(members: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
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


def _make_torrent(filename: str, payload: bytes, url_list: list[str], piece_length: int = 32768) -> tuple[bytes, str]:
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
    raw_info = _bencode(info)
    info_hash = hashlib.sha1(raw_info).hexdigest()
    root_dict = {
        b"info": info,
        b"url-list": [u.encode("utf-8") for u in url_list],
    }
    return _bencode(root_dict), info_hash


class _FaultyWebSeedHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        rng = self.headers.get("Range", "")
        if not rng.startswith("bytes="):
            self.send_error(400)
            return
        start_s, end_s = rng[len("bytes=") :].split("-", 1)
        start, end = int(start_s), int(end_s)
        self.server.calls.append((start, end))

        scripted = self.server.scripted_responses
        if scripted:
            action = scripted.pop(0)
            kind = action.get("kind")
            if kind == "http_error":
                code = int(action["code"])
                body = f"err {code}".encode("ascii")
                self.send_response(code)
                if action.get("retry_after") is not None:
                    self.send_header("Retry-After", str(action["retry_after"]))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if kind == "eof_after":
                cutoff = int(action["bytes"])
                chunk = self.server.payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.server.payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                try:
                    self.wfile.write(chunk[:cutoff])
                    self.wfile.flush()
                except OSError:
                    pass
                return
            if kind == "drop_conn":
                try:
                    self.connection.close()
                except OSError:
                    pass
                return
            if kind == "stall_after":
                cutoff = int(action["bytes"])
                delay = float(action["sleep"])
                chunk = self.server.payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.server.payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                try:
                    self.wfile.write(chunk[:cutoff])
                    self.wfile.flush()
                    self.server.stall_event.wait(delay)
                    self.wfile.write(chunk[cutoff:])
                    self.wfile.flush()
                except OSError:
                    pass
                return

        if getattr(self.server, "pause_after_calls", 0) and len(self.server.calls) >= self.server.pause_after_calls:
            self.server.pause_after_calls = 0
            (self.server.root / "STOP").touch()

        chunk = self.server.payload[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.server.payload)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        try:
            self.wfile.write(chunk)
            self.wfile.flush()
        except OSError:
            pass


class SupervisorUnitTests(unittest.TestCase):
    def test_backoff_schedule_jitter_and_retry_after(self):
        import random
        rng = random.Random(42)
        self.assertEqual(download_supervisor.compute_retry_delay(1, jitter_fraction=0.0), 15.0)
        self.assertEqual(download_supervisor.compute_retry_delay(2, jitter_fraction=0.0), 30.0)
        self.assertEqual(download_supervisor.compute_retry_delay(3, jitter_fraction=0.0), 60.0)
        self.assertEqual(download_supervisor.compute_retry_delay(4, jitter_fraction=0.0), 120.0)
        self.assertEqual(download_supervisor.compute_retry_delay(5, jitter_fraction=0.0), 300.0)
        self.assertEqual(download_supervisor.compute_retry_delay(20, jitter_fraction=0.0), 300.0)

        d_jitter = download_supervisor.compute_retry_delay(5, jitter_fraction=0.15, rng=rng)
        self.assertGreaterEqual(d_jitter, 255.0)
        self.assertLessEqual(d_jitter, 300.0)

        d_ra = download_supervisor.compute_retry_delay(1, retry_after_seconds=90, jitter_fraction=0.0)
        self.assertEqual(d_ra, 90.0)
        d_ra_cap = download_supervisor.compute_retry_delay(1, retry_after_seconds=99999, jitter_fraction=0.0)
        self.assertEqual(d_ra_cap, 3600.0)

    def test_storage_checks_and_partial_consistency(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "downloads"
            root.mkdir()
            tpart = root / "partial" / "sample.tar.torrent.part"
            tstate_path = root / "partial" / "sample.tar.torrent_state.json"
            tpart.parent.mkdir(parents=True)

            # Insufficient disk space
            class FakeUsage:
                def __init__(self, free):
                    self.total = 10**12
                    self.used = 10**12 - free
                    self.free = free

            ok, kind, _ = download_supervisor.check_storage_ready(
                root, tpart, expected_bytes=100_000, already_complete=False,
                min_free_margin_bytes=10_000, disk_usage_fn=lambda _: FakeUsage(50_000),
            )
            self.assertFalse(ok)
            self.assertEqual(kind, "insufficient_disk_space")

            # Missing drive / path
            bad_root = Path("Z:/nonexistent_osr_drive_check/downloads")
            ok_d, kind_d, _ = download_supervisor.check_storage_ready(
                bad_root, bad_root / "x", expected_bytes=100, already_complete=False,
            )
            self.assertFalse(ok_d)
            self.assertEqual(kind_d, "drive_inaccessible")

            # Partial consistency: valid prefix passes without recheck
            payload = _incompressible_bytes(65536)
            t_bytes, ih = _make_torrent("sample.tar", payload, ["https://archive.org/sample.tar"], piece_length=32768)
            t_file = root / "sample.torrent"
            t_file.write_bytes(t_bytes)
            torrent = download_torrent.parse_torrent(t_file)
            tpart.write_bytes(payload[:32768])
            tstate = {
                "filename": "sample.tar",
                "info_hash": ih,
                "expected_bytes": len(payload),
                "piece_length": 32768,
                "total_pieces": 2,
                "bitmask": "10",
                "verified_pieces": 1,
                "current_bytes": 32768,
                "status": "paused",
            }
            tstate_path.write_text(json.dumps(tstate), encoding="utf-8")
            needs_recheck, fatal = download_supervisor._inspect_partial_consistency(
                torrent, tpart, tstate_path, tstate, {}
            )
            self.assertFalse(needs_recheck)
            self.assertIsNone(fatal)

            # Trailing bytes trigger recheck
            tpart.write_bytes(payload[:40000])
            needs_recheck2, _ = download_supervisor._inspect_partial_consistency(
                torrent, tpart, tstate_path, tstate, {}
            )
            self.assertTrue(needs_recheck2)

            # Missing partial file with verified_pieces > 0 produces fatal blocker instead of silent wipe
            tpart.unlink()
            needs_recheck3, fatal3 = download_supervisor._inspect_partial_consistency(
                torrent, tpart, tstate_path, tstate, {}
            )
            self.assertFalse(needs_recheck3)
            self.assertIsNotNone(fatal3)

    def test_partial_consistency_writer_held_and_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "downloads"
            (root / "partial").mkdir(parents=True)
            piece_len = 32768
            total_len = piece_len * 4  # 131,072 B
            payload = _incompressible_bytes(total_len)
            t_bytes, ih = _make_torrent("sample.tar", payload, ["https://archive.org/sample.tar"], piece_length=piece_len)
            t_file = root / "sample.torrent"
            t_file.write_bytes(t_bytes)
            torrent = download_torrent.parse_torrent(t_file)
            tpart = root / "partial" / "sample.tar.torrent.part"
            tstate_path = root / "partial" / "sample.tar.torrent_state.json"

            orig_ckpt = download_torrent.CHECKPOINT_BYTES
            download_torrent.CHECKPOINT_BYTES = 16384
            try:
                # 1) Verified prefix = 1 piece (32,768 B); +20,000 B in-flight <= 16,384 + 32,768 = 49,152 B
                tstate_1 = {
                    "filename": "sample.tar",
                    "info_hash": ih,
                    "expected_bytes": total_len,
                    "piece_length": piece_len,
                    "total_pieces": 4,
                    "bitmask": "1000",
                    "verified_pieces": 1,
                    "current_bytes": piece_len,
                    "status": "downloading",
                }
                tstate_path.write_text(json.dumps(tstate_1), encoding="utf-8")
                tpart.write_bytes(payload[: piece_len + 20000])

                # Unlocked -> must flag recheck
                nr_free, fatal_free, inf_free = download_supervisor._compute_partial_consistency(
                    torrent, tpart, tstate_path, tstate_1, {}, writer_held=False
                )
                self.assertTrue(nr_free)
                self.assertIsNone(fatal_free)
                self.assertEqual(inf_free, 0)

                # Locked within CHECKPOINT_BYTES + piece_length -> consistent with exact in-flight byte count
                nr_held, fatal_held, inf_held = download_supervisor._compute_partial_consistency(
                    torrent, tpart, tstate_path, tstate_1, {}, writer_held=True
                )
                self.assertFalse(nr_held)
                self.assertIsNone(fatal_held)
                self.assertEqual(inf_held, 20000)

                # Locked at exact boundary CHECKPOINT_BYTES + piece_length -> consistent
                max_delta = download_torrent.CHECKPOINT_BYTES + piece_len
                tpart.write_bytes(payload[: piece_len + max_delta])
                nr_edge, fatal_edge, inf_edge = download_supervisor._compute_partial_consistency(
                    torrent, tpart, tstate_path, tstate_1, {}, writer_held=True
                )
                self.assertFalse(nr_edge)
                self.assertIsNone(fatal_edge)
                self.assertEqual(inf_edge, max_delta)

                # Locked exceeding CHECKPOINT_BYTES + piece_length -> flags recheck
                tpart.write_bytes(payload[: piece_len + max_delta + 1])
                nr_over, _, inf_over = download_supervisor._compute_partial_consistency(
                    torrent, tpart, tstate_path, tstate_1, {}, writer_held=True
                )
                self.assertTrue(nr_over)
                self.assertEqual(inf_over, 0)

                # Locked with truncated partial (< highest_end) -> flags recheck
                tpart.write_bytes(payload[: piece_len - 1])
                nr_short, _, inf_short = download_supervisor._compute_partial_consistency(
                    torrent, tpart, tstate_path, tstate_1, {}, writer_held=True
                )
                self.assertTrue(nr_short)
                self.assertEqual(inf_short, 0)

                # Locked with partial > expected_bytes -> flags recheck
                tpart.write_bytes(payload + b"x")
                nr_big, _, inf_big = download_supervisor._compute_partial_consistency(
                    torrent, tpart, tstate_path, tstate_1, {}, writer_held=True
                )
                self.assertTrue(nr_big)
                self.assertEqual(inf_big, 0)

                # 0 verified pieces with active writer buffer <= CHECKPOINT_BYTES + piece_length
                tstate_0 = dict(tstate_1, bitmask="0000", verified_pieces=0, current_bytes=0)
                tstate_path.write_text(json.dumps(tstate_0), encoding="utf-8")
                tpart.write_bytes(payload[:8192])
                nr_z_held, fatal_z, inf_z = download_supervisor._compute_partial_consistency(
                    torrent, tpart, tstate_path, tstate_0, {}, writer_held=True
                )
                self.assertFalse(nr_z_held)
                self.assertIsNone(fatal_z)
                self.assertEqual(inf_z, 8192)
                nr_z_free, _, _ = download_supervisor._compute_partial_consistency(
                    torrent, tpart, tstate_path, tstate_0, {}, writer_held=False
                )
                self.assertTrue(nr_z_free)
            finally:
                download_torrent.CHECKPOINT_BYTES = orig_ckpt

    def test_query_scheduled_task_and_status_uint32_last_task_result(self):
        src_text = (SCRIPTS_DIR / "download_supervisor.py").read_text(encoding="utf-8")
        self.assertIn("[int64]$i.LastTaskResult", src_text)
        self.assertNotIn("[int]$i.LastTaskResult", src_text)

        if os.name == "nt":
            # Verify PowerShell 5.1 casts uint32 > Int32.MaxValue cleanly with [int64]
            ps_script = (
                "$res = @(); "
                "foreach ($v in @([uint32]0, [uint32]2147946720, [uint32]4294967295, $null)) { "
                "  $i = [pscustomobject]@{ LastTaskResult = $v }; "
                "  $res += @{ last_task_result = if ($i -and $null -ne $i.LastTaskResult) { [int64]$i.LastTaskResult } else { $null } } "
                "}; "
                "$res | ConvertTo-Json -Compress"
            )
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertEqual([x["last_task_result"] for x in parsed], [0, 2147946720, 4294967295, None])

        orig_run_ps = download_supervisor._run_powershell_json
        try:
            download_supervisor._run_powershell_json = lambda *_a, **_kw: {
                "registered": True,
                "state": "Running",
                "enabled": True,
                "last_run_time": "2026-12-15T12:59:50+05:30",
                "next_run_time": "2026-12-15T13:04:49+05:30",
                "last_task_result": 2147946720,
            }
            info = download_supervisor.query_scheduled_task("OSR-Test-Task")
            self.assertEqual(info["last_task_result"], 2147946720)
            self.assertIsInstance(info["last_task_result"], int)

            # Defensive normalization if unexpected non-int value ever appears
            download_supervisor._run_powershell_json = lambda *_a, **_kw: {
                "registered": True,
                "state": "Running",
                "enabled": True,
                "last_task_result": {},
            }
            info_bad = download_supervisor.query_scheduled_task("OSR-Test-Task")
            self.assertIsNone(info_bad["last_task_result"])
        finally:
            download_supervisor._run_powershell_json = orig_run_ps

        human = download_supervisor.format_status_human(
            {
                "filename": "ILSVRC2012_img_train.tar",
                "status": "DOWNLOADING",
                "downloader_phase": "downloading",
                "verified_bytes": 100,
                "expected_bytes": 200,
                "percent_complete": 50.0,
                "remaining_bytes": 100,
                "verified_pieces": 1,
                "total_pieces": 2,
                "remaining_pieces": 1,
                "partial_file_bytes": 100,
                "retry_count": 0,
                "manifest_retry_count": 0,
                "supervisor_retry_count": 0,
                "stall_restart_count": 0,
                "writer_lock_held": True,
                "stop_requested": False,
                "supervisor_lock_held": True,
                "supervisor": {"alive": True, "pid": 123},
                "downloader": {"alive": True, "pid": 456, "command_mode": "start"},
                "scheduled_task": {"name": "OSR-Test", "registered": True, "state": "Running", "enabled": True, "last_task_result": 2147946720},
                "post_download": {"download_verified": False, "audit_status": "not_started", "inventory_status": "not_started"},
            }
        )
        self.assertIn("last_result=2147946720", human)

    def test_validate_full_audit_summary_gates(self):
        fake_classes = {f"n{i:08d}": [50, 50] for i in range(1000)}
        good = {
            "devkit": {"reference_match": True, "class_count": 1000, "label_count": 50000},
            "splits": {
                "validation": {
                    "image_artifact": {"reference_match": True},
                    "xml_artifact": {"reference_match": True},
                    "images": {
                        "partial": False,
                        "boundary": None,
                        "counts": {"discovered": 50000, "decoded": 50000, "decode_failures": 0},
                        "class_counts": fake_classes,
                        "issues": [],
                        "missing_validation_names": [],
                    },
                    "annotations": {
                        "counts": {"annotation_files": 50000, "invalid_projected_boxes": 113},
                        "images_without_xml_in_scanned_scope": 0,
                    },
                },
                "train": {
                    "image_artifact": {"reference_match": True},
                    "xml_artifact": {"reference_match": True},
                    "images": {
                        "partial": False,
                        "boundary": None,
                        "counts": {
                            "readable_class_archives": 1000,
                            "unreadable_class_archives": 0,
                            "discovered": 1281167,
                            "decoded": 1281167,
                            "decode_failures": 0,
                            "duplicate_filenames": 0,
                            "unexpected_files": 0,
                            "decoder_warning_images": 14,
                            "format_PNG": 1,
                        },
                        "class_counts": fake_classes,
                        "issues": [["n01440764_1.JPEG", "DECODER_WARNING", "warn"], ["n01440764_2.JPEG", "NON_JPEG_FORMAT", "PNG"]],
                        "unobserved_train_classes": [],
                    },
                    "annotations": {
                        "counts": {
                            "annotation_files": 544546,
                            "invalid_annotations": 624,
                            "checked_image_joins": 543922,
                            "annotations_without_target_box": 19956,
                            "invalid_projected_boxes": 539,
                            "unverified_image_joins": 0,
                            "orphaned_annotations": 0,
                        }
                    },
                },
            },
        }
        self.assertEqual(download_supervisor.validate_full_audit_summary(good), [])

        bad = json.loads(json.dumps(good))
        bad["splits"]["train"]["images"]["counts"]["readable_class_archives"] = 999
        bad["splits"]["train"]["images"]["counts"]["decode_failures"] = 1
        bad["splits"]["train"]["images"]["issues"].append(["dup.tar", "DUPLICATE_MEMBER"])
        bad["splits"]["train"]["annotations"]["counts"]["unverified_image_joins"] = 5
        bad["splits"]["train"]["annotations"]["counts"]["unexpected_members"] = 2
        bad["splits"]["validation"]["images"]["counts"]["decoder_warning_images"] = 3
        bad["splits"]["validation"]["images"]["issues"] = [["extra.txt", "UNEXPECTED_MEMBER"]]
        bad["splits"]["validation"]["annotations"]["counts"]["invalid_annotations"] = 4
        bad["splits"]["validation"]["annotations"]["images_without_xml_in_scanned_scope"] = 4
        errs = download_supervisor.validate_full_audit_summary(bad)
        self.assertGreaterEqual(len(errs), 8)

    def test_cmd_matches_script_and_root_handles_short_paths_and_rejects_false_positives(self):
        with tempfile.TemporaryDirectory() as d:
            real_root = (Path(d).resolve() / "downloads")
            real_root.mkdir(parents=True)
            short_root = Path(d) / "downloads"  # preserves Windows 8.3 short name when present
            cmd_ok = f'"C:\\Python312\\python.exe" -B -u C:\\repo\\scripts\\download_torrent.py start --root "{short_root}" --approved'
            self.assertTrue(download_supervisor.cmd_matches_script_and_root(cmd_ok, "download_torrent.py", real_root))

            cmd_unittest = f'python.exe -B -m unittest discover -s tests -p test_download_supervisor.py --root "{real_root}"'
            self.assertFalse(download_supervisor.cmd_matches_script_and_root(cmd_unittest, "download_supervisor.py", real_root))

            cmd_inline = f'python.exe -c "import download_supervisor; print(1)" --root "{real_root}"'
            self.assertFalse(download_supervisor.cmd_matches_script_and_root(cmd_inline, "download_supervisor.py", real_root))

            cmd_test_file = f'python.exe tests\\test_download_supervisor.py --root "{real_root}"'
            self.assertFalse(download_supervisor.cmd_matches_script_and_root(cmd_test_file, "download_supervisor.py", real_root))

            cmd_other_root = 'python.exe scripts\\download_torrent.py start --root "C:\\Other\\downloads"'
            self.assertFalse(download_supervisor.cmd_matches_script_and_root(cmd_other_root, "download_torrent.py", real_root))

    def test_rejects_training_plan_with_peer_wire_enabled(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            root = tmp / "downloads"
            root.mkdir()
            payload = _incompressible_bytes(32768)
            t_bytes, ih = _make_torrent("ILSVRC2012_img_train.tar", payload, ["https://archive.org/x.tar"], piece_length=32768)
            t_file = tmp / "train.torrent"
            t_file.write_bytes(t_bytes)
            plan = tmp / "resume.plan.json"
            plan.write_text(
                json.dumps(
                    {
                        "resources": [
                            {
                                "filename": "ILSVRC2012_img_train.tar",
                                "provider": "image-net.org",
                                "expected_bytes": len(payload),
                                "maximum_bytes": len(payload),
                                "md5": hashlib.md5(payload).hexdigest(),
                                "torrent_info_hash": ih,
                                "require_tls": True,
                                "require_range_resume": True,
                                "allow_small_whole": False,
                                "allow_peer_wire": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            sup = download_supervisor.DownloadSupervisor(
                root=root,
                plan=plan,
                torrent=t_file,
                expected_info_hash=ih,
                python_exe=Path(sys.executable),
                inventory_python_exe=Path(sys.executable),
                audit_output=tmp / "audit",
                audit_workers=2,
                validation_xml=tmp / "val.tgz",
                external_config=tmp / "osr.yaml",
                task_name="TestTask",
                use_scheduler=False,
                skip_post_download=True,
                jitter_fraction=0.0,
            )
            rc = sup.run_forever()
            self.assertEqual(rc, 2)
            st = json.loads((root / "supervisor_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], download_supervisor.STATE_BLOCKED)
            self.assertIn("peer_wire", st["blocker_reason"])


class SupervisorLoopbackIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.temp_dir = temp
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "downloads"
        self.filename = "fixture_train.tar"
        # 4 pieces at 32 KiB (> 96 KiB)
        self.payload = _make_tar_bytes([("n01440764/img_1.JPEG", _incompressible_bytes(110000))])
        self.piece_length = 32768
        self.md5 = hashlib.md5(self.payload).hexdigest()
        self.sha256 = hashlib.sha256(self.payload).hexdigest()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _FaultyWebSeedHandler)
        self.server.payload = self.payload
        self.server.root = self.root
        self.server.calls = []
        self.server.scripted_responses = []
        self.server.pause_after_calls = 0
        self.server.stall_event = threading.Event()
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.stall_event.set)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

        self.url = f"http://127.0.0.1:{self.server.server_port}/{self.filename}?token=SECRET"
        t_bytes, self.info_hash = _make_torrent(
            self.filename, self.payload, [self.url], piece_length=self.piece_length
        )
        self.torrent_path = self.base / f"{self.filename}.torrent"
        self.torrent_path.write_bytes(t_bytes)

        self.plan_path = self.base / "plan.json"
        self.plan_path.write_text(
            json.dumps(
                {
                    "resources": [
                        {
                            "filename": self.filename,
                            "provider": "127.0.0.1",
                            "expected_bytes": len(self.payload),
                            "maximum_bytes": len(self.payload),
                            "md5": self.md5,
                            "torrent_info_hash": self.info_hash,
                            "allowed_webseed_hosts": ["127.0.0.1"],
                            "allowed_webseed_redirect_hosts": ["127.0.0.1"],
                            "require_tls": True,
                            "require_range_resume": True,
                            "allow_small_whole": False,
                            "allow_peer_wire": False,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

    def _make_supervisor(self, **overrides):
        kwargs = dict(
            root=self.root,
            plan=self.plan_path,
            torrent=self.torrent_path,
            expected_info_hash=self.info_hash,
            python_exe=Path(sys.executable),
            inventory_python_exe=Path(sys.executable),
            audit_output=self.base / "audit",
            audit_workers=2,
            validation_xml=self.base / "val.tgz",
            external_config=self.base / "osr.yaml",
            task_name="OSR-Test-Task",
            poll_seconds=0.25,
            stall_seconds=10.0,
            stop_timeout=10.0,
            downloader_retries=0,
            batch_pieces=2,
            min_free_margin_bytes=1024,
            skip_post_download=True,
            use_scheduler=False,
            jitter_fraction=0.0,
        )
        kwargs.update(overrides)
        return download_supervisor.DownloadSupervisor(**kwargs)

    def _assert_no_secret(self):
        for p in self.root.rglob("*"):
            if p.is_file() and p.suffix in (".json", ".log"):
                self.assertNotIn("SECRET", p.read_text(encoding="utf-8", errors="ignore"), str(p))

    def test_transient_503_and_midstream_eof_recover_and_complete(self):
        # 503 -> internal retries=0 fails -> supervisor retries (fast test backoff) -> EOF after 1 piece -> completes
        self.server.scripted_responses = [
            {"kind": "http_error", "code": 503},
            {"kind": "eof_after", "bytes": 32768 + 100},  # piece 0 saved, piece 1 truncated
        ]
        # Patch BACKOFF_STEPS_SECONDS briefly so unit test finishes in ~1s
        orig_steps = download_supervisor.BACKOFF_STEPS_SECONDS
        download_supervisor.BACKOFF_STEPS_SECONDS = (0.3, 0.5, 0.5, 0.5, 0.5)
        try:
            sup = self._make_supervisor()
            rc = sup.run_forever()
        finally:
            download_supervisor.BACKOFF_STEPS_SECONDS = orig_steps
        self.assertEqual(rc, 0)
        final = self.root / "completed" / self.filename
        self.assertEqual(final.read_bytes(), self.payload)
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["status"], download_supervisor.STATE_COMPLETE)
        self.assertEqual(st["verified_pieces"], 4)
        self.assertTrue(st["post_download"]["download_verified"])
        self.assertEqual(st["post_download"]["verified_sha256"], self.sha256)
        self.assertGreaterEqual(st["supervisor_retry_count"], 2)
        self._assert_no_secret()

    def test_429_retry_after_respected_and_recovers(self):
        self.server.scripted_responses = [{"kind": "http_error", "code": 429, "retry_after": 2}]
        orig_steps = download_supervisor.BACKOFF_STEPS_SECONDS
        download_supervisor.BACKOFF_STEPS_SECONDS = (0.2, 0.2, 0.2, 0.2, 0.2)
        t0 = time.monotonic()
        try:
            sup = self._make_supervisor(downloader_retries=1)
            rc = sup.run_forever()
        finally:
            download_supervisor.BACKOFF_STEPS_SECONDS = orig_steps
        elapsed = time.monotonic() - t0
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(elapsed, 1.8)
        self.assertEqual((self.root / "completed" / self.filename).read_bytes(), self.payload)

    def test_permanent_403_and_416_block_without_discarding_partial(self):
        # First get piece 0+1 via EOF, then hit permanent 403 -> must BLOCK and preserve partial
        self.server.scripted_responses = [
            {"kind": "eof_after", "bytes": 32768 + 64},
            {"kind": "http_error", "code": 403},
        ]
        orig_steps = download_supervisor.BACKOFF_STEPS_SECONDS
        download_supervisor.BACKOFF_STEPS_SECONDS = (0.2, 0.2, 0.2, 0.2, 0.2)
        try:
            sup = self._make_supervisor()
            rc = sup.run_forever()
        finally:
            download_supervisor.BACKOFF_STEPS_SECONDS = orig_steps
        self.assertEqual(rc, 2)
        tstate = json.loads((self.root / "partial" / f"{self.filename}.torrent_state.json").read_text(encoding="utf-8"))
        self.assertEqual(tstate["verified_pieces"], 1)
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["status"], download_supervisor.STATE_BLOCKED)
        self.assertIn("403", st["blocker_reason"])

        # Now test 416 preserves partial too
        self.server.scripted_responses = [{"kind": "http_error", "code": 416}]
        sup2 = self._make_supervisor()
        rc2 = sup2.run_forever()
        self.assertEqual(rc2, 2)
        st2 = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st2["status"], download_supervisor.STATE_BLOCKED)
        self.assertEqual(st2["verified_pieces"], 1)

    def test_network_down_waits_for_network_and_auto_resumes(self):
        probe_seq = [
            {"kind": "network_down", "reason": "DNS resolution failed"},
            {"kind": "network_down", "reason": "DNS resolution failed"},
            {"kind": "reachable", "reason": "HTTP 206 verified"},
        ]

        def fake_probe(*_args, **_kwargs):
            return probe_seq.pop(0) if probe_seq else {"kind": "reachable", "reason": "HTTP 206 verified"}

        self.server.scripted_responses = [{"kind": "drop_conn"}]
        orig_steps = download_supervisor.BACKOFF_STEPS_SECONDS
        download_supervisor.BACKOFF_STEPS_SECONDS = (0.2, 0.2, 0.2, 0.2, 0.2)
        try:
            sup = self._make_supervisor(probe_fn=fake_probe)
            rc = sup.run_forever()
        finally:
            download_supervisor.BACKOFF_STEPS_SECONDS = orig_steps
        self.assertEqual(rc, 0)
        self.assertEqual(probe_seq, [])
        self.assertEqual((self.root / "completed" / self.filename).read_bytes(), self.payload)

    def test_verifying_phase_is_exempt_from_stall_restart(self):
        # Simulate a slow verification / promotion step by holding tstate status == "verifying"
        self.server.scripted_responses = [{"kind": "stall_after", "bytes": 100, "sleep": 2.0}]
        sup = self._make_supervisor(stall_seconds=0.8, stop_timeout=1.5, poll_seconds=0.2)

        def watch_and_flip():
            tstate_p = self.root / "partial" / f"{self.filename}.torrent_state.json"
            while not self.server.stall_event.is_set():
                if tstate_p.is_file():
                    d = download_supervisor._read_json_safe(tstate_p, {})
                    if isinstance(d, dict) and d and d.get("status") != "verifying":
                        d["status"] = "verifying"
                        try:
                            download_supervisor._save_json_atomic(tstate_p, d)
                        except OSError:
                            pass
                time.sleep(0.05)

        t = threading.Thread(target=watch_and_flip, daemon=True)
        t.start()
        try:
            rc = sup.run_forever()
        finally:
            self.server.stall_event.set()
            t.join(timeout=2.0)
        self.assertEqual(rc, 0)
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["stall_restart_count"], 0)
        self.assertEqual(st["status"], download_supervisor.STATE_COMPLETE)

    def test_stall_detection_stops_and_recovers_to_complete(self):
        # First batch stalls after sending 100 bytes; supervisor stall_seconds=1.2 triggers cooperative/safe stop
        self.server.scripted_responses = [{"kind": "stall_after", "bytes": 100, "sleep": 25.0}]
        orig_steps = download_supervisor.BACKOFF_STEPS_SECONDS
        download_supervisor.BACKOFF_STEPS_SECONDS = (0.2, 0.2, 0.2, 0.2, 0.2)
        try:
            sup = self._make_supervisor(stall_seconds=1.2, stop_timeout=1.5, poll_seconds=0.2)
            rc = sup.run_forever()
        finally:
            self.server.stall_event.set()
            download_supervisor.BACKOFF_STEPS_SECONDS = orig_steps
        self.assertEqual(rc, 0)
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["status"], download_supervisor.STATE_COMPLETE)
        self.assertGreaterEqual(st["stall_restart_count"], 1)

    def test_persistent_stop_resume_and_stale_status_safety(self):
        # 1) Pause via STOP after 2 calls (batch 1 = 2 pieces)
        self.server.pause_after_calls = 2
        sup = self._make_supervisor()
        rc = sup.run_forever()
        self.assertEqual(rc, 0)
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["status"], download_supervisor.STATE_USER_PAUSED)
        self.assertTrue((self.root / "SUPERVISOR_STOP").exists())
        calls_at_pause = len(self.server.calls)

        # 2) Relaunching run while USER_PAUSED must stay paused with ZERO HTTP requests
        sup2 = self._make_supervisor()
        rc2 = sup2.run_forever()
        self.assertEqual(rc2, 0)
        self.assertEqual(len(self.server.calls), calls_at_pause)

        # 3) start must refuse while USER_PAUSED
        rc_start = download_supervisor.main(
            [
                "start",
                "--root",
                str(self.root),
                "--plan",
                str(self.plan_path),
                "--torrent",
                str(self.torrent_path),
                "--expected-info-hash",
                self.info_hash,
                "--no-scheduler",
            ]
        )
        self.assertEqual(rc_start, 2)

        # 4) Even if supervisor_state.json erroneously says DOWNLOADING when no process exists,
        # live status MUST NOT report DOWNLOADING!
        (self.root / "SUPERVISOR_STOP").unlink()
        (self.root / "STOP").unlink(missing_ok=True)
        stale_state = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        stale_state["status"] = download_supervisor.STATE_DOWNLOADING
        stale_state["stop_requested"] = False
        (self.root / "supervisor_state.json").write_text(json.dumps(stale_state), encoding="utf-8")
        live = download_supervisor.collect_live_status(
            root=self.root,
            plan=self.plan_path,
            torrent_path=self.torrent_path,
            expected_info_hash=self.info_hash,
            task_name="OSR-Test",
            use_scheduler=False,
        )
        self.assertNotEqual(live["status"], download_supervisor.STATE_DOWNLOADING)
        self.assertFalse(live["writer_lock_held"])

        # 5) Re-create stop, run resume (--no-scheduler --no-launch), then run_forever to complete
        rc_stop = download_supervisor.main(
            [
                "stop",
                "--root",
                str(self.root),
                "--plan",
                str(self.plan_path),
                "--torrent",
                str(self.torrent_path),
                "--expected-info-hash",
                self.info_hash,
                "--no-scheduler",
            ]
        )
        self.assertEqual(rc_stop, 0)
        rc_res = download_supervisor.main(
            [
                "resume",
                "--root",
                str(self.root),
                "--plan",
                str(self.plan_path),
                "--torrent",
                str(self.torrent_path),
                "--expected-info-hash",
                self.info_hash,
                "--python",
                sys.executable,
                "--inventory-python",
                sys.executable,
                "--no-scheduler",
                "--no-launch",
            ]
        )
        self.assertEqual(rc_res, 0)
        self.assertFalse((self.root / "SUPERVISOR_STOP").exists())
        rc3 = self._make_supervisor().run_forever()
        self.assertEqual(rc3, 0)
        self.assertEqual((self.root / "completed" / self.filename).read_bytes(), self.payload)

    def test_idempotent_supervisor_lock_and_external_config_builder(self):
        self.root.mkdir(parents=True, exist_ok=True)
        lock_h = download_supervisor._acquire_nonblocking_lock(self.root / "supervisor.lock")
        self.assertIsNotNone(lock_h)
        try:
            sup = self._make_supervisor()
            rc = sup.run_forever()
            self.assertEqual(rc, 0)
            self.assertEqual(self.server.calls, [])
        finally:
            download_supervisor._release_lock(lock_h)

        # Build canonical external config if PyYAML is available in current interpreter
        try:
            import yaml
        except ImportError:
            yaml = None
        if yaml is not None:
            ext_cfg = self.base / "osr.yaml"
            val_xml = self.base / "ILSVRC2012_bbox_val_v3.tgz"
            val_xml.write_bytes(b"placeholder")
            download_supervisor.build_canonical_external_config(
                template_path=REPO_ROOT / "configs" / "production.yaml",
                output_config_path=ext_cfg,
                root=self.root,
                filename=self.filename,
                validation_xml=val_xml,
                inventory_python=Path(sys.executable),
            )
            loaded = yaml.safe_load(ext_cfg.read_text(encoding="utf-8"))
            self.assertIsNone(loaded["destination"])
            self.assertEqual(loaded["train_expected_xml"], 544546)
            self.assertEqual(loaded["validation_expected_xml"], 50000)
            self.assertEqual(loaded["verified_inventory"], (self.base.resolve() / "inventory" / "verified.json").as_posix())
            self.assertEqual(loaded["validation_archive"], (self.root.resolve() / "completed" / "ILSVRC2012_img_val.tar").as_posix())

    def test_download_torrent_recheck_complete_guard_and_interrupted_status(self):
        # Complete archive via supervisor
        sup = self._make_supervisor()
        self.assertEqual(sup.run_forever(), 0)
        final = self.root / "completed" / self.filename
        self.assertTrue(final.is_file())

        # Running download_torrent.py recheck on already-complete archive must preserve complete status
        res_rec = subprocess.run(
            [
                sys.executable,
                "-B",
                str(SCRIPTS_DIR / "download_torrent.py"),
                "recheck",
                "--root",
                str(self.root),
                "--plan",
                str(self.plan_path),
                "--torrent",
                str(self.torrent_path),
                "--expected-info-hash",
                self.info_hash,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res_rec.returncode, 0, res_rec.stdout + res_rec.stderr)
        manifest = json.loads((self.root / "download_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest[self.filename]["status"], "complete")
        self.assertEqual(manifest[self.filename]["current_bytes"], len(self.payload))

        # Stale 'downloading' in manifest when writer.lock is unlocked reports effective_statuses='interrupted'
        manifest[self.filename]["status"] = "downloading"
        (self.root / "download_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        res_st = subprocess.run(
            [
                sys.executable,
                "-B",
                str(SCRIPTS_DIR / "download_torrent.py"),
                "status",
                "--root",
                str(self.root),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res_st.returncode, 0, res_st.stdout + res_st.stderr)
        st_json = json.loads(res_st.stdout)
        self.assertFalse(st_json["writer_lock_held"])
        self.assertEqual(st_json["effective_statuses"][self.filename], "interrupted")

    def test_external_downloader_stop_sentinel_promotes_to_persistent_user_paused(self):
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "STOP").touch()
        sup = self._make_supervisor()
        rc = sup.run_forever()
        self.assertEqual(rc, 0)
        self.assertTrue((self.root / "SUPERVISOR_STOP").is_file())
        self.assertEqual(self.server.calls, [])
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["status"], download_supervisor.STATE_USER_PAUSED)

    def test_drive_inaccessible_waits_without_crashing_and_recovers(self):
        offset1 = {"dt": 0.0}
        def fast_sleep1(s):
            offset1["dt"] += max(0.05, float(s))

        # 1) Non-existent drive exits cleanly at max_cycles without FileNotFoundError
        bad_root = Path("Q:/nonexistent_osr_drive_test/downloads")
        sup_bad = download_supervisor.DownloadSupervisor(
            root=bad_root,
            plan=self.plan_path,
            torrent=self.torrent_path,
            expected_info_hash=self.info_hash,
            python_exe=Path(sys.executable),
            inventory_python_exe=Path(sys.executable),
            audit_output=self.base / "audit",
            audit_workers=1,
            validation_xml=self.base / "val.tgz",
            external_config=self.base / "osr.yaml",
            task_name="OSR-Drive-Test",
            use_scheduler=False,
            skip_post_download=True,
            max_cycles=1,
            sleep_fn=fast_sleep1,
            now_mono_fn=lambda: time.monotonic() + offset1["dt"],
        )
        rc_bad = sup_bad.run_forever()
        self.assertEqual(rc_bad, 0)
        self.assertEqual(sup_bad.state["status"], download_supervisor.STATE_BLOCKED)
        self.assertEqual(sup_bad.state["blocker_kind"], "drive_inaccessible")

        # 2) Transient drive OSError mid-run recovers cleanly when storage comes back
        calls = {"n": 0}
        offset2 = {"dt": 0.0}
        def fast_sleep2(s):
            if s >= 1.0:
                offset2["dt"] += float(s)
            else:
                time.sleep(s)

        class FakeUsage:
            total = 10**12
            used = 10**9
            free = 9 * 10**11

        def flaky_disk_usage(_p):
            calls["n"] += 1
            if calls["n"] in (2, 3):
                raise OSError("Simulated temporary drive disconnect")
            return FakeUsage()

        sup = self._make_supervisor(
            disk_usage_fn=flaky_disk_usage,
            sleep_fn=fast_sleep2,
            now_mono_fn=lambda: time.monotonic() + offset2["dt"],
        )
        rc = sup.run_forever()
        self.assertEqual(rc, 0)
        self.assertEqual((self.root / "completed" / self.filename).read_bytes(), self.payload)
        self.assertGreaterEqual(calls["n"], 3)

    def test_post_promotion_crash_recovers_without_redownload(self):
        # Simulate crash right after os.replace(tpart, final) and before save(manifest, complete)
        (self.root / "completed").mkdir(parents=True, exist_ok=True)
        (self.root / "partial").mkdir(parents=True, exist_ok=True)
        (self.root / "completed" / self.filename).write_bytes(self.payload)
        torrent = download_torrent.parse_torrent(self.torrent_path)
        tstate = {
            "filename": self.filename,
            "info_hash": self.info_hash,
            "expected_bytes": len(self.payload),
            "piece_length": self.piece_length,
            "total_pieces": torrent["total_pieces"],
            "bitmask": "1" * torrent["total_pieces"],
            "verified_pieces": torrent["total_pieces"],
            "current_bytes": len(self.payload),
            "status": "verifying",
            "last_error": None,
            "updated": "2026-12-15T00:00:00+00:00",
        }
        (self.root / "partial" / f"{self.filename}.torrent_state.json").write_text(
            json.dumps(tstate), encoding="utf-8"
        )
        manifest = {
            self.filename: {
                "resource_id": self.filename,
                "dataset_version": "ILSVRC2012 CLS-LOC",
                "provider": "127.0.0.1",
                "filename": self.filename,
                "expected_bytes": len(self.payload),
                "sha256": None,
                "md5": self.md5,
                "partial_path": str(self.root / "partial" / f"{self.filename}.part"),
                "final_path": str(self.root / "completed" / self.filename),
                "current_bytes": len(self.payload),
                "chunks": [],
                "validator": None,
                "retry_count": 0,
                "last_error": None,
                "verified_sha256": None,
                "status": "verifying",
                "updated": "2026-12-15T00:00:00+00:00",
            }
        }
        (self.root / "download_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        sup = self._make_supervisor()
        rc = sup.run_forever()
        self.assertEqual(rc, 0)
        self.assertEqual(self.server.calls, [])
        updated_m = json.loads((self.root / "download_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(updated_m[self.filename]["status"], "complete")
        self.assertEqual(updated_m[self.filename]["verified_sha256"], self.sha256)
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["status"], download_supervisor.STATE_COMPLETE)

    def test_post_download_stop_preemption_and_full_post_check(self):
        # Set up completed archive cleanly
        sup_dl = self._make_supervisor()
        self.assertEqual(sup_dl.run_forever(), 0)
        self.assertTrue((self.root / "completed" / self.filename).is_file())

        # 1) Active SUPERVISOR_STOP preempts post-download without overwriting USER_PAUSED with COMPLETE
        (self.root / "SUPERVISOR_STOP").write_text(json.dumps({"stopped_at": "now"}), encoding="utf-8")
        sup_stopped = self._make_supervisor()
        torrent = download_torrent.parse_torrent(self.torrent_path)
        ok_stopped = sup_stopped.run_post_download_pipeline(torrent)
        self.assertFalse(ok_stopped)
        st_paused = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_paused["status"], download_supervisor.STATE_USER_PAUSED)
        (self.root / "SUPERVISOR_STOP").unlink()

        # 2) Live stop during post-download subprocess terminates child cleanly and sets USER_PAUSED
        val_xml = self.base / "ILSVRC2012_bbox_val_v3.tgz"
        val_xml.write_bytes(b"placeholder")
        sup_mid = self._make_supervisor(skip_post_download=False, poll_seconds=0.2, validation_xml=val_xml)
        sup_mid.logger = download_supervisor.setup_logger(sup_mid.log_path)
        self.addCleanup(download_supervisor.close_logger, sup_mid.logger)
        sup_mid.state["post_download"] = {"download_verified": True, "audit_status": "not_started", "inventory_status": "not_started"}

        def trigger_stop_soon():
            time.sleep(0.6)
            (self.root / "SUPERVISOR_STOP").write_text(json.dumps({"stopped_at": "mid"}), encoding="utf-8")

        orig_run = sup_mid._run_interruptible_command
        # Run a real slow python subprocess in place of audit_imagenet.py to verify termination on stop
        def fake_cmd(cmd, **kwargs):
            if "audit_imagenet.py" in " ".join(cmd):
                slow_cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
                return orig_run(slow_cmd, torrent=kwargs["torrent"], timeout=kwargs.get("timeout", 60.0), log_path=kwargs.get("log_path"), kill_tree=True)
            return orig_run(cmd, **kwargs)

        sup_mid._run_interruptible_command = fake_cmd
        stopper = threading.Thread(target=trigger_stop_soon, daemon=True)
        stopper.start()
        t0 = time.monotonic()
        ok_mid = sup_mid.run_post_download_pipeline(torrent)
        elapsed = time.monotonic() - t0
        stopper.join(timeout=3.0)
        self.assertFalse(ok_mid)
        self.assertLess(elapsed, 10.0)
        st_mid = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st_mid["status"], download_supervisor.STATE_USER_PAUSED)
        self.assertEqual(st_mid["post_download"]["audit_status"], "paused")
        (self.root / "SUPERVISOR_STOP").unlink(missing_ok=True)

        # 3) Full post-download pipeline completes (with stubbed audit & finalize subprocesses, plus real config builder when yaml present)
        try:
            import yaml as _yaml_mod
        except ImportError:
            _yaml_mod = None
        if _yaml_mod is not None:
            sup_full = self._make_supervisor(skip_post_download=False, validation_xml=val_xml)
            sup_full.state = {"post_download": {"download_verified": True, "verified_sha256": self.sha256, "audit_status": "not_started", "inventory_status": "not_started"}}
            audit_out = sup_full.audit_output
            audit_out.mkdir(parents=True, exist_ok=True)
            fake_classes = {f"n{i:08d}": [50, 50] for i in range(1000)}
            valid_summary = {
                "devkit": {"reference_match": True, "class_count": 1000, "label_count": 50000},
                "splits": {
                    "validation": {
                        "image_artifact": {"reference_match": True},
                        "xml_artifact": {"reference_match": True},
                        "images": {"partial": False, "boundary": None, "counts": {"discovered": 50000, "decoded": 50000, "decode_failures": 0}, "class_counts": fake_classes, "issues": [], "missing_validation_names": []},
                        "annotations": {"counts": {"annotation_files": 50000}, "images_without_xml_in_scanned_scope": 0},
                    },
                    "train": {
                        "image_artifact": {"reference_match": True},
                        "xml_artifact": {"reference_match": True},
                        "images": {"partial": False, "boundary": None, "counts": {"readable_class_archives": 1000, "unreadable_class_archives": 0, "discovered": 1281167, "decoded": 1281167, "decode_failures": 0, "duplicate_filenames": 0, "unexpected_files": 0}, "class_counts": fake_classes, "issues": [], "unobserved_train_classes": []},
                        "annotations": {"counts": {"annotation_files": 544546, "invalid_annotations": 624, "checked_image_joins": 543922, "unverified_image_joins": 0, "orphaned_annotations": 0}},
                    },
                },
            }
            def fake_full_cmd(cmd, **kwargs):
                joined = " ".join(cmd)
                if "audit_imagenet.py" in joined:
                    (audit_out / "summary.json").write_text(json.dumps(valid_summary), encoding="utf-8")
                    return "ok", 0, ""
                if "inventory_inputs.py" in joined:
                    inv_dir = self.base / "inventory"
                    inv_dir.mkdir(parents=True, exist_ok=True)
                    (inv_dir / "verified.json").write_text(json.dumps({"train_xml_count": 544546, "validation_xml_count": 50000}), encoding="utf-8")
                    return "ok", 0, ""
                return "ok", 0, ""
            sup_full._run_interruptible_command = fake_full_cmd
            sup_full.logger = download_supervisor.setup_logger(sup_full.log_path)
            self.addCleanup(download_supervisor.close_logger, sup_full.logger)
            self.assertTrue(sup_full.run_post_download_pipeline(torrent))
            st_done = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st_done["status"], download_supervisor.STATE_COMPLETE)
            self.assertEqual(st_done["post_download"]["audit_status"], "complete")
            self.assertEqual(st_done["post_download"]["inventory_status"], "finalized")
            comp_doc = json.loads((self.base / "inventory" / "post_download_completion.json").read_text(encoding="utf-8"))
            self.assertFalse(comp_doc["production_approval_generated"])
            self.assertTrue(sup_full.external_config.is_file())

    def test_permanent_blocked_disables_scheduler_and_blocks_relaunch_until_resume(self):
        orig_set = download_supervisor.set_scheduled_task_enabled
        orig_query = download_supervisor.query_scheduled_task
        toggled = []
        download_supervisor.set_scheduled_task_enabled = lambda name, en: (toggled.append((name, en)) or True, "")
        download_supervisor.query_scheduled_task = lambda name: {
            "name": name, "registered": True, "state": "Ready", "enabled": True,
            "last_run_time": None, "next_run_time": None, "last_task_result": 0,
        }
        try:
            self.server.scripted_responses = [{"kind": "http_error", "code": 403}]
            sup = self._make_supervisor(use_scheduler=True)
            rc = sup.run_forever()
            self.assertEqual(rc, 2)
            self.assertIn(("OSR-Test-Task", False), toggled)
            st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], download_supervisor.STATE_BLOCKED)
            self.assertFalse(st["blocker_recoverable"])

            # Relaunching run_forever under scheduler while permanent BLOCKED must NOT hit HTTP server
            calls_before = len(self.server.calls)
            sup2 = self._make_supervisor(use_scheduler=True)
            rc2 = sup2.run_forever()
            self.assertEqual(rc2, 0)
            self.assertEqual(len(self.server.calls), calls_before)

            # start must refuse while permanent BLOCKED
            rc_start = download_supervisor.main(
                [
                    "start", "--root", str(self.root), "--plan", str(self.plan_path),
                    "--torrent", str(self.torrent_path), "--expected-info-hash", self.info_hash,
                    "--task-name", "OSR-Test-Task",
                ]
            )
            self.assertEqual(rc_start, 2)

            # resume clears permanent block, re-enables task, and completes
            rc_res = download_supervisor.main(
                [
                    "resume", "--root", str(self.root), "--plan", str(self.plan_path),
                    "--torrent", str(self.torrent_path), "--expected-info-hash", self.info_hash,
                    "--python", sys.executable, "--inventory-python", sys.executable,
                    "--task-name", "OSR-Test-Task", "--no-launch",
                ]
            )
            self.assertEqual(rc_res, 0)
            self.assertIn(("OSR-Test-Task", True), toggled)
            sup3 = self._make_supervisor(use_scheduler=True)
            self.assertEqual(sup3.run_forever(), 0)
            self.assertEqual((self.root / "completed" / self.filename).read_bytes(), self.payload)
        finally:
            download_supervisor.set_scheduled_task_enabled = orig_set
            download_supervisor.query_scheduled_task = orig_query

    def test_stale_scheduled_task_state_refreshes_on_startup(self):
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "supervisor_state.json").write_text(
            json.dumps({
                "status": download_supervisor.STATE_USER_PAUSED,
                "scheduled_task": {"name": "OSR-Test-Task", "registered": True, "state": "Disabled", "enabled": False},
            }),
            encoding="utf-8",
        )
        orig_query = download_supervisor.query_scheduled_task
        download_supervisor.query_scheduled_task = lambda name: {
            "name": name, "registered": True, "state": "Running", "enabled": True,
            "last_run_time": None, "next_run_time": None, "last_task_result": 0,
        }
        try:
            sup = self._make_supervisor(use_scheduler=True)
            self.assertEqual(sup.run_forever(), 0)
            st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["scheduled_task"]["state"], "Running")
            self.assertTrue(st["scheduled_task"]["enabled"])
        finally:
            download_supervisor.query_scheduled_task = orig_query

    def test_adopted_external_writer_stall_recovers_safely(self):
        # Spawn a standalone download_torrent.py using raw (possibly 8.3 short) --root path; supervisor adopts and recovers it
        self.server.scripted_responses = [{"kind": "stall_after", "bytes": 100, "sleep": 25.0}]
        raw_root = Path(self.temp_dir.name) / "downloads" if hasattr(self, "temp_dir") else self.root
        ext_cmd = [
            sys.executable,
            "-B",
            "-u",
            str(SCRIPTS_DIR / "download_torrent.py"),
            "start",
            "--root",
            str(raw_root),
            "--plan",
            str(self.plan_path),
            "--torrent",
            str(self.torrent_path),
            "--expected-info-hash",
            self.info_hash,
            "--retries",
            "0",
            "--batch-pieces",
            "2",
            "--approved",
        ]
        ext_proc = subprocess.Popen(ext_cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if download_supervisor.is_lock_held(self.root / "writer.lock"):
                    break
                time.sleep(0.05)
            self.assertTrue(download_supervisor.is_lock_held(self.root / "writer.lock"))

            orig_steps = download_supervisor.BACKOFF_STEPS_SECONDS
            download_supervisor.BACKOFF_STEPS_SECONDS = (0.2, 0.2, 0.2, 0.2, 0.2)
            try:
                sup = self._make_supervisor(stall_seconds=1.2, stop_timeout=1.5, poll_seconds=0.2)
                rc = sup.run_forever()
            finally:
                download_supervisor.BACKOFF_STEPS_SECONDS = orig_steps
            self.assertEqual(rc, 0)
            st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], download_supervisor.STATE_COMPLETE)
            self.assertGreaterEqual(st["stall_restart_count"], 1)
        finally:
            self.server.stall_event.set()
            if ext_proc.poll() is None:
                ext_proc.terminate()
                ext_proc.wait(timeout=5)

    def test_verify_cli_allows_active_writer_in_flight_bytes_and_rejects_unlocked_or_invalid(self):
        import contextlib as _ctx

        (self.root / "partial").mkdir(parents=True, exist_ok=True)
        tpart = self.root / "partial" / f"{self.filename}.torrent.part"
        tstate_p = self.root / "partial" / f"{self.filename}.torrent_state.json"
        tstate = {
            "filename": self.filename,
            "info_hash": self.info_hash,
            "expected_bytes": len(self.payload),
            "piece_length": self.piece_length,
            "total_pieces": 4,
            "bitmask": "1000",
            "verified_pieces": 1,
            "current_bytes": self.piece_length,
            "status": "downloading",
        }
        tstate_p.write_text(json.dumps(tstate), encoding="utf-8")

        def _run_verify():
            buf = io.StringIO()
            with _ctx.redirect_stdout(buf):
                rc = download_supervisor.main(
                    [
                        "verify",
                        "--root", str(self.root),
                        "--plan", str(self.plan_path),
                        "--torrent", str(self.torrent_path),
                        "--expected-info-hash", self.info_hash,
                        "--python", sys.executable,
                        "--inventory-python", sys.executable,
                        "--no-scheduler",
                    ]
                )
            return rc, json.loads(buf.getvalue())

        # 1) Trailing 4096 B with writer.lock unlocked -> exit 1 & partial_needs_recheck
        tpart.write_bytes(self.payload[: self.piece_length + 4096])
        rc_free, rep_free = _run_verify()
        self.assertEqual(rc_free, 1)
        self.assertFalse(rep_free["writer_lock_held"])
        self.assertEqual(rep_free["in_flight_uncheckpointed_bytes"], 0)
        self.assertFalse(rep_free["checkpoint_consistent"])
        self.assertEqual(rep_free["checkpoint_issue"], "partial_needs_recheck")

        # 2) Same trailing 4096 B with writer.lock actively held -> exit 0 & consistent
        lock_h = download_supervisor._acquire_nonblocking_lock(self.root / "writer.lock")
        self.assertIsNotNone(lock_h)
        try:
            rc_held, rep_held = _run_verify()
            self.assertEqual(rc_held, 0)
            self.assertTrue(rep_held["writer_lock_held"])
            self.assertEqual(rep_held["in_flight_uncheckpointed_bytes"], 4096)
            self.assertTrue(rep_held["checkpoint_consistent"])
            self.assertIsNone(rep_held["checkpoint_issue"])

            # 3) Truncated partial (< highest_end) even while writer.lock held -> exit 1
            tpart.write_bytes(self.payload[: self.piece_length - 100])
            rc_short, rep_short = _run_verify()
            self.assertEqual(rc_short, 1)
            self.assertFalse(rep_short["checkpoint_consistent"])
            self.assertEqual(rep_short["checkpoint_issue"], "partial_needs_recheck")

            # 4) Oversized partial (> expected_bytes) even while writer.lock held -> exit 1
            tpart.write_bytes(self.payload + b"extra")
            rc_over, rep_over = _run_verify()
            self.assertEqual(rc_over, 1)
            self.assertFalse(rep_over["checkpoint_consistent"])
            self.assertEqual(rep_over["checkpoint_issue"], "partial_needs_recheck")
        finally:
            download_supervisor._release_lock(lock_h)

    def test_run_recheck_stops_promptly_on_supervisor_stop_and_resume_respects_stop(self):
        # 1) Pre-existing SUPERVISOR_STOP aborts _run_recheck immediately
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "SUPERVISOR_STOP").write_text(json.dumps({"stopped_at": "pre"}), encoding="utf-8")
        sup_pre = self._make_supervisor()
        torrent = download_torrent.parse_torrent(self.torrent_path)
        self.assertFalse(sup_pre._run_recheck(torrent))
        (self.root / "SUPERVISOR_STOP").unlink()

        # 2) Trailing bytes trigger _run_recheck; SUPERVISOR_STOP mid-recheck stops child & sets USER_PAUSED
        (self.root / "partial").mkdir(parents=True, exist_ok=True)
        (self.root / "partial" / f"{self.filename}.torrent.part").write_bytes(self.payload[: self.piece_length + 123])
        (self.root / "partial" / f"{self.filename}.torrent_state.json").write_text(
            json.dumps(
                {
                    "filename": self.filename,
                    "info_hash": self.info_hash,
                    "expected_bytes": len(self.payload),
                    "piece_length": self.piece_length,
                    "total_pieces": 4,
                    "bitmask": "1000",
                    "verified_pieces": 1,
                    "current_bytes": self.piece_length,
                    "status": "paused",
                }
            ),
            encoding="utf-8",
        )

        # Helper child command that acquires writer.lock (mimicking slow recheck) and sleeps 30s
        slow_recheck_code = (
            "import sys, time\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n"
            "import download_imagenet\n"
            "with download_imagenet.lock(Path(sys.argv[1])):\n"
            "    time.sleep(30)\n"
        )
        orig_popen = download_supervisor.subprocess.Popen
        spawned_rechecks = []

        def fake_popen(cmd, *args, **kwargs):
            if len(cmd) >= 5 and "download_torrent.py" in str(cmd[3]) and cmd[4] == "recheck":
                p = orig_popen([sys.executable, "-c", slow_recheck_code, str(self.root)], *args, **kwargs)
                spawned_rechecks.append(p)
                return p
            return orig_popen(cmd, *args, **kwargs)

        def write_stop_when_rechecking():
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                st_p = self.root / "supervisor_state.json"
                if st_p.is_file() and download_supervisor.is_lock_held(self.root / "writer.lock"):
                    try:
                        st_obj = json.loads(st_p.read_text(encoding="utf-8"))
                        if st_obj.get("status") == download_supervisor.STATE_RECHECKING:
                            (self.root / "SUPERVISOR_STOP").write_text(json.dumps({"stopped_at": "mid"}), encoding="utf-8")
                            return
                    except Exception:
                        pass
                time.sleep(0.05)

        download_supervisor.subprocess.Popen = fake_popen
        stopper = threading.Thread(target=write_stop_when_rechecking, daemon=True)
        try:
            sup = self._make_supervisor(poll_seconds=0.2)
            stopper.start()
            t0 = time.monotonic()
            rc = sup.run_forever()
            elapsed = time.monotonic() - t0
            stopper.join(timeout=3.0)
        finally:
            download_supervisor.subprocess.Popen = orig_popen
            for p in spawned_rechecks:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=5)

        self.assertEqual(rc, 0)
        self.assertGreaterEqual(len(spawned_rechecks), 1)
        self.assertIsNotNone(spawned_rechecks[0].poll())
        self.assertLess(elapsed, 8.0)
        self.assertFalse(download_supervisor.is_lock_held(self.root / "writer.lock"))
        self.assertEqual(self.server.calls, [])
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["status"], download_supervisor.STATE_USER_PAUSED)

        # 3) _cmd_resume with --recheck interrupted mid-recheck does NOT re-enable scheduled task
        toggled = []
        orig_set = download_supervisor.set_scheduled_task_enabled
        orig_query = download_supervisor.query_scheduled_task
        download_supervisor.set_scheduled_task_enabled = lambda name, en: (toggled.append((name, en)) or True, "")
        download_supervisor.query_scheduled_task = lambda name: {
            "name": name, "registered": True, "state": "Disabled", "enabled": False,
            "last_run_time": None, "next_run_time": None, "last_task_result": 0,
        }
        download_supervisor.subprocess.Popen = fake_popen
        spawned_rechecks.clear()

        def stop_resume_recheck():
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if download_supervisor.is_lock_held(self.root / "writer.lock"):
                    (self.root / "SUPERVISOR_STOP").write_text(json.dumps({"stopped_at": "resume"}), encoding="utf-8")
                    return
                time.sleep(0.05)

        stopper2 = threading.Thread(target=stop_resume_recheck, daemon=True)
        try:
            stopper2.start()
            t1 = time.monotonic()
            rc_res = download_supervisor.main(
                [
                    "resume",
                    "--root", str(self.root),
                    "--plan", str(self.plan_path),
                    "--torrent", str(self.torrent_path),
                    "--expected-info-hash", self.info_hash,
                    "--python", sys.executable,
                    "--inventory-python", sys.executable,
                    "--task-name", "OSR-Test-Task",
                    "--recheck",
                    "--no-launch",
                ]
            )
            elapsed2 = time.monotonic() - t1
            stopper2.join(timeout=3.0)
        finally:
            download_supervisor.subprocess.Popen = orig_popen
            download_supervisor.set_scheduled_task_enabled = orig_set
            download_supervisor.query_scheduled_task = orig_query
            for p in spawned_rechecks:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=5)

        self.assertEqual(rc_res, 0)
        self.assertLess(elapsed2, 8.0)
        self.assertNotIn(("OSR-Test-Task", True), toggled)
        self.assertFalse(download_supervisor.is_lock_held(self.root / "writer.lock"))

    def test_shutdown_signal_cleans_internal_stop_and_allows_auto_resume(self):
        # Stall first attempt long enough to receive internal _shutdown_requested (SIGTERM/SIGINT/restart)
        self.server.scripted_responses = [{"kind": "stall_after", "bytes": 100, "sleep": 25.0}]
        sup = self._make_supervisor(stall_seconds=20.0, stop_timeout=1.5, poll_seconds=0.2)

        def trigger_internal_shutdown():
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if download_supervisor.is_lock_held(self.root / "writer.lock"):
                    sup._shutdown_requested = True
                    return
                time.sleep(0.05)

        t = threading.Thread(target=trigger_internal_shutdown, daemon=True)
        t.start()
        try:
            rc = sup.run_forever()
        finally:
            self.server.stall_event.set()
            t.join(timeout=3.0)

        self.assertEqual(rc, 0)
        self.assertFalse((self.root / "STOP").exists())
        self.assertFalse((self.root / "SUPERVISOR_STOP").exists())
        self.assertFalse(download_supervisor.is_lock_held(self.root / "writer.lock"))
        st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
        self.assertEqual(st["status"], download_supervisor.STATE_RETRYING)
        self.assertFalse(st["stall_stop_active"])

        # Subsequent supervisor launch (e.g., after reboot/logon) MUST resume automatically and complete
        self.server.stall_event.clear()
        sup2 = self._make_supervisor()
        rc2 = sup2.run_forever()
        self.assertEqual(rc2, 0)
        self.assertEqual((self.root / "completed" / self.filename).read_bytes(), self.payload)

    def test_verify_cli_rechecks_on_concurrent_checkpoint_flush(self):
        import contextlib as _ctx

        (self.root / "partial").mkdir(parents=True, exist_ok=True)
        tpart = self.root / "partial" / f"{self.filename}.torrent.part"
        tstate_p = self.root / "partial" / f"{self.filename}.torrent_state.json"
        # Initial stale tstate shows 0 verified pieces while tpart already holds 2 pieces (exceeding 1-piece delta)
        stale_tstate = {
            "filename": self.filename,
            "info_hash": self.info_hash,
            "expected_bytes": len(self.payload),
            "piece_length": self.piece_length,
            "total_pieces": 4,
            "bitmask": "0000",
            "verified_pieces": 0,
            "current_bytes": 0,
            "status": "downloading",
        }
        fresh_tstate = dict(
            stale_tstate,
            bitmask="1100",
            verified_pieces=2,
            current_bytes=2 * self.piece_length,
        )
        tstate_p.write_text(json.dumps(stale_tstate), encoding="utf-8")
        tpart.write_bytes(self.payload[: 2 * self.piece_length + 1024])

        lock_h = download_supervisor._acquire_nonblocking_lock(self.root / "writer.lock")
        self.assertIsNotNone(lock_h)
        orig_read = download_supervisor._read_json_safe
        orig_ckpt = download_torrent.CHECKPOINT_BYTES
        download_torrent.CHECKPOINT_BYTES = 16384
        reads = {"tstate": 0}

        def racy_read(path, default=None):
            if Path(path) == tstate_p:
                reads["tstate"] += 1
                if reads["tstate"] == 1:
                    return stale_tstate
                return fresh_tstate
            return orig_read(path, default)

        download_supervisor._read_json_safe = racy_read
        try:
            buf = io.StringIO()
            with _ctx.redirect_stdout(buf):
                rc = download_supervisor.main(
                    [
                        "verify",
                        "--root", str(self.root),
                        "--plan", str(self.plan_path),
                        "--torrent", str(self.torrent_path),
                        "--expected-info-hash", self.info_hash,
                        "--python", sys.executable,
                        "--inventory-python", sys.executable,
                        "--no-scheduler",
                    ]
                )
            rep = json.loads(buf.getvalue())
            self.assertEqual(rc, 0)
            self.assertTrue(rep["checkpoint_consistent"])
            self.assertEqual(rep["in_flight_uncheckpointed_bytes"], 1024)
            self.assertGreaterEqual(reads["tstate"], 2)
        finally:
            download_supervisor._read_json_safe = orig_read
            download_torrent.CHECKPOINT_BYTES = orig_ckpt
            download_supervisor._release_lock(lock_h)

    def test_adopted_external_writer_stops_cleanly_on_user_stop_and_reports_recheck_mode(self):
        # 1) External recheck process holding writer.lock is reported as RECHECKING with command_mode="recheck"
        (self.root / "partial").mkdir(parents=True, exist_ok=True)
        (self.root / "supervisor_state.json").write_text(
            json.dumps({"status": "DOWNLOADING", "downloader": {"command_mode": "start"}}),
            encoding="utf-8",
        )
        lock_h = download_supervisor._acquire_nonblocking_lock(self.root / "writer.lock")
        self.assertIsNotNone(lock_h)
        orig_disc = download_supervisor.discover_matching_python_processes
        download_supervisor.discover_matching_python_processes = lambda *_a, **_kw: [
            {
                "pid": os.getpid(),
                "parent_pid": 0,
                "name": "python.exe",
                "create_time": download_supervisor.get_process_create_time(os.getpid()),
                "command_line": f'python.exe -B scripts/download_torrent.py recheck --root "{self.root}"',
            }
        ]
        try:
            live = download_supervisor.collect_live_status(
                root=self.root,
                plan=self.plan_path,
                torrent_path=self.torrent_path,
                expected_info_hash=self.info_hash,
                task_name="OSR-Test",
                use_scheduler=False,
            )
            self.assertEqual(live["status"], download_supervisor.STATE_RECHECKING)
            self.assertEqual(live["downloader"]["command_mode"], "recheck")
        finally:
            download_supervisor.discover_matching_python_processes = orig_disc
            download_supervisor._release_lock(lock_h)
            (self.root / "supervisor_state.json").unlink(missing_ok=True)

        # 2) Adopted writer stalling on socket read is cleanly stopped & lock-released on SUPERVISOR_STOP
        self.server.scripted_responses = [{"kind": "stall_after", "bytes": 100, "sleep": 25.0}]
        ext_cmd = [
            sys.executable,
            "-B",
            "-u",
            str(SCRIPTS_DIR / "download_torrent.py"),
            "start",
            "--root",
            str(self.root),
            "--plan",
            str(self.plan_path),
            "--torrent",
            str(self.torrent_path),
            "--expected-info-hash",
            self.info_hash,
            "--retries",
            "0",
            "--batch-pieces",
            "2",
            "--approved",
        ]
        ext_proc = subprocess.Popen(ext_cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not download_supervisor.is_lock_held(self.root / "writer.lock"):
                time.sleep(0.05)
            self.assertTrue(download_supervisor.is_lock_held(self.root / "writer.lock"))

            sup = self._make_supervisor(stall_seconds=30.0, stop_timeout=1.5, poll_seconds=0.2)

            def stop_after_adoption():
                dl_end = time.monotonic() + 10.0
                while time.monotonic() < dl_end:
                    st_p = self.root / "supervisor_state.json"
                    if st_p.is_file():
                        d = download_supervisor._read_json_safe(st_p, {})
                        if isinstance(d, dict) and d.get("downloader", {}).get("command_mode") == "external":
                            (self.root / "SUPERVISOR_STOP").write_text(json.dumps({"stopped_at": "adopted"}), encoding="utf-8")
                            return
                    time.sleep(0.05)

            stopper = threading.Thread(target=stop_after_adoption, daemon=True)
            stopper.start()
            t0 = time.monotonic()
            rc = sup.run_forever()
            elapsed = time.monotonic() - t0
            stopper.join(timeout=3.0)

            self.assertEqual(rc, 0)
            self.assertLess(elapsed, 10.0)
            self.assertIsNotNone(ext_proc.poll())
            self.assertFalse(download_supervisor.is_lock_held(self.root / "writer.lock"))
            st = json.loads((self.root / "supervisor_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], download_supervisor.STATE_USER_PAUSED)
        finally:
            self.server.stall_event.set()
            if ext_proc.poll() is None:
                ext_proc.kill()
                ext_proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
