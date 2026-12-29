"""Persistent, self-recovering download supervisor for ImageNet-1K ILSVRC2012_img_train.tar.

Wraps scripts/download_torrent.py without altering verified checkpoints or download_manifest.json
ownership. Enforces single-instance locking, persistent user stop-intent, capped exponential backoff
with jitter and Retry-After support, stall detection, network/storage failure classification, and
post-download verification, full dataset audit, and canonical inventory finalization.
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
import ctypes
from ctypes import wintypes
import datetime
import email.utils
import http.client
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

try:
    import download_imagenet
    import download_torrent
except ImportError:
    from scripts import download_imagenet, download_torrent

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path("C:/OSR-Training/acquisition/downloads")
DEFAULT_FILENAME = "ILSVRC2012_img_train.tar"
DEFAULT_INFO_HASH = "a306397ccf9c2ead27155983c254227c0fd938e2"
DEFAULT_PLAN = REPO_ROOT / "configs" / "images.plan.json"
DEFAULT_TORRENT = DEFAULT_ROOT / "torrents" / f"{DEFAULT_FILENAME}-{DEFAULT_INFO_HASH}.torrent"
DEFAULT_TASK_NAME = "OSR-ImageNet-Download-Supervisor"
DEFAULT_AUDIT_OUTPUT = Path("C:/OSR-Training/acquisition/inventory/dataset-audit")
DEFAULT_VALIDATION_XML = Path("C:/OSR-Training/acquisition/external/ILSVRC2012_bbox_val_v3.tgz")
DEFAULT_EXTERNAL_CONFIG = REPO_ROOT / ".cache" / "acquisition.yaml"
DEFAULT_PYTHON_312 = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT_INVENTORY_PYTHON = DEFAULT_PYTHON_312

BACKOFF_STEPS_SECONDS = (15.0, 30.0, 60.0, 120.0, 300.0)
SUPERVISOR_LOCK_NAME = "supervisor.lock"
SUPERVISOR_STATE_NAME = "supervisor_state.json"
SUPERVISOR_STOP_NAME = "SUPERVISOR_STOP"
DOWNLOADER_STOP_NAME = "STOP"
SUPERVISOR_LOG_NAME = "supervisor.log"
MAX_CHILD_LOG_PAIRS = 30

STATE_DOWNLOADING = "DOWNLOADING"
STATE_WAITING_FOR_NETWORK = "WAITING_FOR_NETWORK"
STATE_RETRYING = "RETRYING"
STATE_RECHECKING = "RECHECKING"
STATE_VERIFYING = "VERIFYING"
STATE_USER_PAUSED = "USER_PAUSED"
STATE_BLOCKED = "BLOCKED"
STATE_COMPLETE = "COMPLETE"

VALID_STATES = (
    STATE_DOWNLOADING,
    STATE_WAITING_FOR_NETWORK,
    STATE_RETRYING,
    STATE_RECHECKING,
    STATE_VERIFYING,
    STATE_USER_PAUSED,
    STATE_BLOCKED,
    STATE_COMPLETE,
)

PERMANENT_UNSAFE_MARKERS = (
    "HTTP 401",
    "HTTP 403",
    "HTTP 404",
    "HTTP 410",
    "HTTP 416",
    "TLS certificate verification failed",
    "Server ignored Range request",
    "Missing Content-Range",
    "Invalid Content-Range",
    "Content-Length mismatch",
    "Content encoding changed",
    "Unapproved web-seed",
    "No embedded credentials",
    "No approved HTTPS web-seed URL",
    "Torrent info_hash mismatch",
    "Invalid expected info_hash",
    "Torrent filename mismatch",
    "Torrent length mismatch",
    "Torrent length exceeds maximum_bytes",
    "Missing resource plan",
    "Missing torrent file",
    "Resource plan changed",
    "Provider MD5 mismatch",
    "SHA-256 mismatch",
    "Length mismatch",
    "Final file failed torrent piece verification",
    "Validation archive JPEG verification failed",
    "Unknown provider",
    "TLS is required",
    "Cannot combine require_range_resume",
    "Invalid bencode",
    "Multi-file torrents are not supported",
)

RECHECK_ERROR_MARKERS = (
    "Missing torrent partial file",
    "Partial torrent length mismatch",
    "Corrupt torrent bitmask",
    "Torrent state ",
)

NETWORK_ERRNO_CODES = {
    10050,  # WSAENETDOWN
    10051,  # WSAENETUNREACH
    10052,  # WSAENETRESET
    10065,  # WSAEHOSTUNREACH
    11001,  # WSAHOST_NOT_FOUND
    11002,  # WSATRY_AGAIN
    11004,  # WSANO_DATA
    1231,   # ERROR_NETWORK_UNREACHABLE
    1232,   # ERROR_HOST_UNREACHABLE
}

STORAGE_RECOVERABLE_BLOCKERS = {"drive_inaccessible", "insufficient_disk_space"}

FATAL_AUDIT_IMAGE_ISSUES = {
    "UNEXPECTED_MEMBER",
    "DUPLICATE_MEMBER",
    "TAR_ERROR",
    "DECODE_ERROR",
    "DUPLICATE_FILENAME",
    "UNEXPECTED_IMAGE_MEMBER",
}


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def resolve_python_exe(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return download_imagenet.live_path(explicit)
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        sibling = exe.with_name("python.exe")
        if sibling.is_file():
            return sibling.resolve()
    if DEFAULT_PYTHON_312.is_file():
        return DEFAULT_PYTHON_312.resolve()
    return exe.resolve()


def resolve_inventory_python_exe(explicit: Path | None = None, fallback: Path | None = None) -> Path:
    if explicit is not None:
        return download_imagenet.live_path(explicit)
    if DEFAULT_INVENTORY_PYTHON.is_file():
        return DEFAULT_INVENTORY_PYTHON.resolve()
    if fallback is not None and fallback.is_file():
        return fallback.resolve()
    return resolve_python_exe()


def _read_json_safe(path: Path, default=None):
    if not path.is_file():
        return {} if default is None else default
    for attempt in range(8):
        try:
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                return {} if default is None else default
            return json.loads(text)
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.03)
        except (OSError, json.JSONDecodeError):
            if attempt == 7:
                return {} if default is None else default
            time.sleep(0.03)
    return {} if default is None else default


def _save_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(8):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 7:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.03)


def _acquire_nonblocking_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = lock_path.open("a+b")
    try:
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def _release_lock(handle) -> None:
    if handle is None:
        return
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            with contextlib.suppress(OSError):
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            with contextlib.suppress(OSError):
                fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        with contextlib.suppress(OSError):
            handle.close()


def is_lock_held(lock_path: Path) -> bool:
    if not lock_path.exists():
        return False
    try:
        handle = _acquire_nonblocking_lock(lock_path)
    except OSError:
        return True
    if handle is None:
        return True
    _release_lock(handle)
    return False


def get_process_create_time(pid: int) -> int | None:
    if not pid or pid <= 0:
        return None
    if os.name != "nt":
        stat_path = Path(f"/proc/{pid}/stat")
        if stat_path.is_file():
            try:
                fields = stat_path.read_text(encoding="utf-8", errors="ignore").split()
                return int(fields[21]) if len(fields) > 21 else 1
            except (OSError, ValueError):
                return None
        return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    SYNCHRONIZE = 0x00100000
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, int(pid))
    if not handle:
        return None
    try:
        ct = wintypes.FILETIME()
        et = wintypes.FILETIME()
        kt = wintypes.FILETIME()
        ut = wintypes.FILETIME()
        if not k32.GetProcessTimes(handle, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
            return None
        return (ct.dwHighDateTime << 32) | ct.dwLowDateTime
    finally:
        k32.CloseHandle(handle)


def is_process_alive(pid: int | None, expected_create_time: int | None = None) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        if expected_create_time is not None:
            actual = get_process_create_time(pid)
            return actual == expected_create_time
        return True
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    SYNCHRONIZE = 0x00100000
    WAIT_TIMEOUT = 258
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, int(pid))
    if not handle:
        return False
    try:
        wait_res = k32.WaitForSingleObject(handle, 0)
        if wait_res != WAIT_TIMEOUT:
            return False
        if expected_create_time is not None:
            ct = wintypes.FILETIME()
            et = wintypes.FILETIME()
            kt = wintypes.FILETIME()
            ut = wintypes.FILETIME()
            if not k32.GetProcessTimes(handle, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
                return False
            actual = (ct.dwHighDateTime << 32) | ct.dwLowDateTime
            if actual != int(expected_create_time):
                return False
        return True
    finally:
        k32.CloseHandle(handle)


def _run_powershell_json(script: str, timeout: float = 12.0):
    if os.name != "nt":
        return None
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0 or not res.stdout.strip():
        return None
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return None


def _split_cmdline_tokens(cmd: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []
    in_quote: str | None = None
    in_token = False
    for ch in cmd:
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
            else:
                buf.append(ch)
        elif ch in ('"', "'"):
            in_quote = ch
            in_token = True
        elif ch.isspace():
            if in_token:
                tokens.append("".join(buf))
                buf.clear()
                in_token = False
        else:
            buf.append(ch)
            in_token = True
    if in_token:
        tokens.append("".join(buf))
    return tokens


def _norm_path_for_cmd_match(p: Path) -> tuple[str, str]:
    resolved = str(p.resolve())
    return resolved.replace("\\", "/").lower(), resolved.replace("/", "\\").lower()


def _cmd_contains_root_path(cmd_norm: str, cmd_lower: str, fwd: str, bwd: str) -> bool:
    for needle, hay in ((fwd, cmd_norm), (bwd, cmd_lower)):
        start = 0
        while True:
            idx = hay.find(needle, start)
            if idx == -1:
                break
            end = idx + len(needle)
            before_ok = idx == 0 or hay[idx - 1] in (' ', '"', "'", "=")
            after_ok = end == len(hay) or hay[end] in (' ', '"', "'")
            if before_ok and after_ok:
                return True
            start = idx + 1
    return False


def cmd_matches_script_and_root(cmd: str, script_name: str, root: Path) -> bool:
    tokens = _split_cmdline_tokens(cmd)
    if len(tokens) < 2:
        return False

    # Locate the Python script argument while rejecting -c / -m / non-matching filenames
    script_idx: int | None = None
    i = 1
    target_script = script_name.lower()
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-c", "-m"):
            return False
        if tok.startswith(("-c", "-m")) and len(tok) > 2:
            return False
        if tok == "--":
            i += 1
            if i < len(tokens) and Path(tokens[i]).name.lower() == target_script:
                script_idx = i
            break
        if tok.startswith("-"):
            if tok in ("-W", "-X", "--check-hash-based-pycs"):
                i += 2
            else:
                i += 1
            continue
        if Path(tok).name.lower() == target_script:
            script_idx = i
        break
    if script_idx is None:
        return False

    # Compare --root via resolved path first (handles Windows 8.3 short paths & relative paths)
    tail = tokens[script_idx + 1 :]
    root_arg: str | None = None
    j = 0
    while j < len(tail):
        arg = tail[j]
        if arg == "--root" and j + 1 < len(tail):
            root_arg = tail[j + 1]
            break
        if arg.startswith("--root="):
            root_arg = arg.split("=", 1)[1]
            break
        j += 1

    root = download_imagenet.live_path(root)
    target_root_resolved = os.path.normcase(str(root))
    is_default = root == DEFAULT_ROOT.resolve()
    if root_arg is not None:
        try:
            if os.path.normcase(str(download_imagenet.live_path(root_arg))) == target_root_resolved:
                return True
        except (OSError, ValueError):
            return False
        return False

    fwd, bwd = _norm_path_for_cmd_match(root)
    cmd_lower = cmd.lower()
    cmd_norm = cmd_lower.replace("\\", "/")
    return _cmd_contains_root_path(cmd_norm, cmd_lower, fwd, bwd) or is_default


def discover_matching_python_processes(script_name: str, root: Path) -> list[dict]:
    if os.name != "nt":
        return []
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name LIKE '%python%'\" "
        "| Select-Object ProcessId, ParentProcessId, Name, CommandLine "
        "| ConvertTo-Json -Compress"
    )
    data = _run_powershell_json(ps, timeout=10.0)
    if data is None:
        return []
    rows = [data] if isinstance(data, dict) else (data if isinstance(data, list) else [])
    matches = []
    for row in rows:
        cmd = str(row.get("CommandLine") or "")
        if not cmd_matches_script_and_root(cmd, script_name, root):
            continue
        pid = int(row["ProcessId"])
        matches.append(
            {
                "pid": pid,
                "parent_pid": int(row.get("ParentProcessId") or 0),
                "name": row.get("Name"),
                "create_time": get_process_create_time(pid),
                "command_line": cmd,
            }
        )
    return matches


def terminate_verified_process(pid: int, expected_create_time: int | None, script_name: str, root: Path) -> bool:
    if not pid or pid <= 0 or expected_create_time is None:
        return False
    if not is_process_alive(pid, expected_create_time):
        return False
    matching = {p["pid"]: p for p in discover_matching_python_processes(script_name, root)}
    info = matching.get(pid)
    if info is None or info.get("create_time") != expected_create_time:
        return False
    if os.name != "nt":
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)
            return True
        return False
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    PROCESS_TERMINATE = 0x0001
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    SYNCHRONIZE = 0x00100000
    handle = k32.OpenProcess(PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, int(pid))
    if not handle:
        return False
    try:
        ct = wintypes.FILETIME()
        et = wintypes.FILETIME()
        kt = wintypes.FILETIME()
        ut = wintypes.FILETIME()
        if not k32.GetProcessTimes(handle, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
            return False
        if ((ct.dwHighDateTime << 32) | ct.dwLowDateTime) != int(expected_create_time):
            return False
        return bool(k32.TerminateProcess(handle, 1))
    finally:
        k32.CloseHandle(handle)


def query_scheduled_task(task_name: str) -> dict:
    if os.name != "nt" or not task_name:
        return {
            "name": task_name,
            "registered": False,
            "state": None,
            "enabled": None,
            "last_run_time": None,
            "next_run_time": None,
            "last_task_result": None,
        }
    escaped = task_name.replace("'", "''")
    ps = (
        f"$t = Get-ScheduledTask -TaskName '{escaped}' -ErrorAction SilentlyContinue; "
        "if (-not $t) { @{ registered = $false } | ConvertTo-Json -Compress } else { "
        "$i = Get-ScheduledTaskInfo -TaskName $t.TaskName -ErrorAction SilentlyContinue; "
        "@{ registered = $true; state = [string]$t.State; enabled = [bool]$t.Settings.Enabled; "
        "last_run_time = if ($i -and $i.LastRunTime -and $i.LastRunTime.Year -gt 1900) { $i.LastRunTime.ToString('o') } else { $null }; "
        "next_run_time = if ($i -and $i.NextRunTime -and $i.NextRunTime.Year -gt 1900) { $i.NextRunTime.ToString('o') } else { $null }; "
        "last_task_result = if ($i -and $null -ne $i.LastTaskResult) { [int64]$i.LastTaskResult } else { $null } "
        "} | ConvertTo-Json -Compress }"
    )
    data = _run_powershell_json(ps, timeout=10.0)
    if not isinstance(data, dict) or not data.get("registered"):
        return {
            "name": task_name,
            "registered": False,
            "state": None,
            "enabled": None,
            "last_run_time": None,
            "next_run_time": None,
            "last_task_result": None,
        }
    raw_res = data.get("last_task_result")
    last_task_result = raw_res if isinstance(raw_res, int) and not isinstance(raw_res, bool) else None
    return {
        "name": task_name,
        "registered": True,
        "state": data.get("state"),
        "enabled": data.get("enabled"),
        "last_run_time": data.get("last_run_time"),
        "next_run_time": data.get("next_run_time"),
        "last_task_result": last_task_result,
    }


def _run_scheduled_task_cmd(ps_body: str, timeout: float = 15.0) -> tuple[bool, str]:
    if os.name != "nt":
        return False, "Task Scheduler only available on Windows"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps_body],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, type(exc).__name__
    msg = (res.stdout + "\n" + res.stderr).strip()
    return res.returncode == 0, msg


def set_scheduled_task_enabled(task_name: str, enabled: bool) -> tuple[bool, str]:
    if not task_name:
        return False, "No task name"
    escaped = task_name.replace("'", "''")
    verb = "Enable-ScheduledTask" if enabled else "Disable-ScheduledTask"
    ps = (
        f"$t = Get-ScheduledTask -TaskName '{escaped}' -ErrorAction SilentlyContinue; "
        f"if (-not $t) {{ exit 3 }}; "
        f"{verb} -TaskName '{escaped}' | Out-Null"
    )
    return _run_scheduled_task_cmd(ps)


def start_scheduled_task(task_name: str) -> tuple[bool, str]:
    if not task_name:
        return False, "No task name"
    escaped = task_name.replace("'", "''")
    ps = (
        f"$t = Get-ScheduledTask -TaskName '{escaped}' -ErrorAction SilentlyContinue; "
        f"if (-not $t) {{ exit 3 }}; "
        f"if (-not $t.Settings.Enabled) {{ Enable-ScheduledTask -TaskName '{escaped}' | Out-Null }}; "
        f"Start-ScheduledTask -TaskName '{escaped}'"
    )
    return _run_scheduled_task_cmd(ps)


def compute_retry_delay(
    consecutive_failures: int,
    *,
    retry_after_seconds: float | None = None,
    jitter_fraction: float = 0.15,
    rng: random.Random | None = None,
) -> float:
    idx = min(max(1, int(consecutive_failures)) - 1, len(BACKOFF_STEPS_SECONDS) - 1)
    base = BACKOFF_STEPS_SECONDS[idx]
    generator = rng or random
    if jitter_fraction > 0:
        if base >= BACKOFF_STEPS_SECONDS[-1]:
            delay = base - generator.uniform(0.0, base * jitter_fraction)
        else:
            delay = base * (1.0 + generator.uniform(-jitter_fraction * 0.5, jitter_fraction))
        delay = max(1.0, delay)
    else:
        delay = base
    if retry_after_seconds is not None and retry_after_seconds > 0:
        delay = max(delay, min(float(retry_after_seconds), 3600.0))
    return round(delay, 3)


def parse_retry_after_header(raw: str | None) -> int | None:
    if not raw:
        return None
    val = raw.strip()
    if not val:
        return None
    if val.isdigit():
        return max(0, int(val))
    try:
        dt = email.utils.parsedate_to_datetime(val)
    except (TypeError, ValueError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return max(0, math.ceil(dt.timestamp() - time.time()))


def parse_child_diagnostics(err_log_path: Path | None) -> dict:
    info: dict[str, object] = {
        "http_statuses": [],
        "retry_after_seconds": None,
        "transport_reasons": [],
        "errno_codes": [],
        "winerror_codes": [],
        "last_exit_line": None,
    }
    if err_log_path is None or not err_log_path.is_file():
        return info
    try:
        size = err_log_path.stat().st_size
        with err_log_path.open("rb") as f:
            if size > 32768:
                f.seek(size - 32768)
            tail_text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return info

    lines = [ln.strip() for ln in tail_text.splitlines() if ln.strip()]
    for ln in lines:
        if ln.startswith("OSR_DIAG "):
            tokens = ln[len("OSR_DIAG "):].split()
            kv = {}
            for tok in tokens:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            if kv.get("event") == "http_error" and kv.get("status", "").isdigit():
                info["http_statuses"].append(int(kv["status"]))
                if kv.get("retry_after", "").isdigit():
                    ra = int(kv["retry_after"])
                    prev = info["retry_after_seconds"]
                    info["retry_after_seconds"] = max(prev, ra) if isinstance(prev, int) else ra
            if kv.get("event") == "transport_error" and kv.get("info"):
                for sub in kv["info"].split(","):
                    if "=" in sub:
                        sk, sv = sub.split("=", 1)
                        if sk in ("exc", "reason") and sv not in info["transport_reasons"]:
                            info["transport_reasons"].append(sv)
                        elif sk == "errno" and sv.lstrip("-").isdigit():
                            info["errno_codes"].append(int(sv))
                        elif sk == "winerror" and sv.lstrip("-").isdigit():
                            info["winerror_codes"].append(int(sv))
        elif not ln.startswith("OSR_PROGRESS "):
            info["last_exit_line"] = ln
    return info


def probe_webseed_endpoint(
    url: str,
    *,
    allowed_redirect_hosts: list[str] | None = None,
    probe_offset: int = 0,
    expected_bytes: int | None = None,
    timeout: float = 15.0,
) -> dict:
    """Read-only DNS + TLS + 1-byte Range probe used only after a download failure."""
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return {"kind": "permanent_block", "reason": "Invalid web-seed URL"}
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if not host:
        return {"kind": "permanent_block", "reason": "Missing web-seed host"}

    try:
        socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        return {"kind": "network_down", "reason": f"DNS resolution failed ({type(exc).__name__})"}
    except OSError as exc:
        return {"kind": "network_down", "reason": f"Name resolution error ({type(exc).__name__})"}

    opener = download_torrent.build_webseed_opener(allowed_redirect_hosts=allowed_redirect_hosts)
    req = urllib.request.Request(
        url,
        headers={"Accept-Encoding": "identity", "Range": f"bytes={probe_offset}-{probe_offset}"},
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", None)
            headers = resp.headers
            if headers.get("Content-Encoding", "identity") != "identity":
                return {"kind": "permanent_block", "reason": "Content encoding changed"}
            if status != 206:
                return {"kind": "permanent_block", "reason": f"Expected HTTP 206 Range reply, got HTTP {status}"}
            cr = headers.get("Content-Range", "")
            m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", cr)
            if m is None:
                return {"kind": "permanent_block", "reason": "Missing or malformed Content-Range on Range probe"}
            begin, end, total = map(int, m.groups())
            if expected_bytes is not None and total != expected_bytes:
                return {
                    "kind": "permanent_block",
                    "reason": f"Changed remote file size ({total} != {expected_bytes})",
                }
            if begin != probe_offset or end != probe_offset:
                return {"kind": "permanent_block", "reason": "Unexpected Content-Range bounds on probe"}
            _ = resp.read(16)
            return {"kind": "reachable", "reason": "HTTP 206 verified"}
    except download_torrent.Unsafe as exc:
        return {"kind": "permanent_block", "reason": str(exc)}
    except urllib.error.HTTPError as exc:
        code = exc.code
        retry_after = parse_retry_after_header(exc.headers.get("Retry-After") if exc.headers else None)
        exc.close()
        if code in (401, 403, 404, 410, 416):
            return {"kind": "permanent_block", "reason": f"HTTP {code}", "http_status": code}
        if code in (408, 429, 500, 502, 503, 504):
            return {
                "kind": "transient",
                "reason": f"HTTP {code}" + (f" (Retry-After {retry_after}s)" if retry_after else ""),
                "http_status": code,
                "retry_after": retry_after,
            }
        return {"kind": "permanent_block", "reason": f"HTTP {code}", "http_status": code}
    except ssl.SSLCertVerificationError:
        return {"kind": "permanent_block", "reason": "TLS certificate verification failed"}
    except (OSError, http.client.HTTPException) as exc:
        reason = getattr(exc, "reason", None)
        if isinstance(exc, ssl.SSLCertVerificationError) or isinstance(reason, ssl.SSLCertVerificationError):
            return {"kind": "permanent_block", "reason": "TLS certificate verification failed"}
        if isinstance(reason, socket.gaierror):
            return {"kind": "network_down", "reason": "DNS resolution failed"}
        winerr = getattr(exc, "winerror", None) or getattr(reason, "winerror", None)
        err_no = getattr(exc, "errno", None) or getattr(reason, "errno", None)
        if winerr in NETWORK_ERRNO_CODES or err_no in NETWORK_ERRNO_CODES:
            return {"kind": "network_down", "reason": f"Network unreachable (code={winerr or err_no})"}
        if isinstance(exc, (TimeoutError, socket.timeout)) or isinstance(reason, (TimeoutError, socket.timeout)):
            return {"kind": "network_down", "reason": f"Endpoint connection timed out ({type(exc).__name__})"}
        return {"kind": "transient", "reason": type(reason or exc).__name__}


def check_storage_ready(
    root: Path,
    tpart_path: Path,
    expected_bytes: int,
    *,
    already_complete: bool,
    min_free_margin_bytes: int = 256 * 1024 * 1024,
    disk_usage_fn=shutil.disk_usage,
) -> tuple[bool, str | None, str | None]:
    """Check drive accessibility and disk capacity without mutating disk state."""
    anchor = Path(root.anchor) if root.anchor else root
    try:
        if root.anchor and not anchor.exists():
            return False, "drive_inaccessible", f"Dataset drive unavailable: {anchor}"
        probe_path = root if root.exists() else anchor
        if not probe_path.exists():
            return False, "drive_inaccessible", f"Dataset storage path unavailable: {probe_path}"
        usage = disk_usage_fn(probe_path)
    except OSError as exc:
        return False, "drive_inaccessible", f"Dataset storage inaccessible ({type(exc).__name__})"

    if already_complete:
        return True, None, None
    try:
        tpart_size = tpart_path.stat().st_size if tpart_path.is_file() else 0
    except OSError as exc:
        return False, "drive_inaccessible", f"Partial file inaccessible ({type(exc).__name__})"

    remaining_growth = max(0, int(expected_bytes) - int(tpart_size))
    required_bytes = remaining_growth + max(0, int(min_free_margin_bytes))
    if usage.free < required_bytes:
        return (
            False,
            "insufficient_disk_space",
            f"Insufficient disk space: {usage.free:,} bytes free < {required_bytes:,} bytes required",
        )
    return True, None, None


def validate_full_audit_summary(summary: dict) -> list[str]:
    """Validate audit_imagenet.py summary.json strictly for full-dataset readiness."""
    errors: list[str] = []
    if not isinstance(summary, dict):
        return ["Audit summary is not a JSON object"]
    devkit = summary.get("devkit") or {}
    if not devkit.get("reference_match"):
        errors.append("Devkit reference_match is not true")
    if devkit.get("class_count") != 1000:
        errors.append(f"Devkit class_count={devkit.get('class_count')} != 1000")
    if devkit.get("label_count") != 50000:
        errors.append(f"Devkit label_count={devkit.get('label_count')} != 50000")

    splits = summary.get("splits") or {}
    val = splits.get("validation") or {}
    if not (val.get("image_artifact") or {}).get("reference_match"):
        errors.append("Validation image archive reference_match failed")
    if not (val.get("xml_artifact") or {}).get("reference_match"):
        errors.append("Validation XML archive reference_match failed")
    val_imgs = val.get("images") or {}
    val_counts = val_imgs.get("counts") or {}
    if val_imgs.get("partial") is not False:
        errors.append("Validation images audit marked partial")
    if val_imgs.get("boundary") is not None:
        errors.append("Validation images audit has incomplete boundary")
    if val_counts.get("discovered") != 50000 or val_counts.get("decoded") != 50000:
        errors.append(
            f"Validation images discovered/decoded={val_counts.get('discovered')}/{val_counts.get('decoded')} != 50000/50000"
        )
    if val_counts.get("decode_failures", 0) != 0:
        errors.append(f"Validation decode_failures={val_counts.get('decode_failures')}")
    if val_counts.get("duplicate_filenames", 0) != 0:
        errors.append(f"Validation duplicate_filenames={val_counts.get('duplicate_filenames')}")
    if val_counts.get("unexpected_files", 0) != 0:
        errors.append(f"Validation unexpected_files={val_counts.get('unexpected_files')}")
    if val_counts.get("decoder_warning_images", 0) != 0:
        errors.append(f"Validation decoder_warning_images={val_counts.get('decoder_warning_images')}")
    if val_imgs.get("missing_validation_names"):
        errors.append(f"Validation missing names: {len(val_imgs.get('missing_validation_names'))}")
    if len(val_imgs.get("class_counts") or {}) != 1000:
        errors.append(f"Validation class_counts={len(val_imgs.get('class_counts') or {})} != 1000")
    val_issues = val_imgs.get("issues") or []
    if val_issues:
        errors.append(f"Validation image issues present: {len(val_issues)}")
    val_ann = val.get("annotations") or {}
    val_ann_counts = val_ann.get("counts") or {}
    if val_ann_counts.get("annotation_files") != 50000:
        errors.append(f"Validation annotation_files={val_ann_counts.get('annotation_files')} != 50000")
    if val_ann_counts.get("invalid_annotations", 0) != 0:
        errors.append(f"Validation invalid_annotations={val_ann_counts.get('invalid_annotations')}")
    if val_ann_counts.get("orphaned_annotations", 0) != 0:
        errors.append(f"Validation orphaned_annotations={val_ann_counts.get('orphaned_annotations')}")
    if val_ann_counts.get("unverified_image_joins", 0) != 0:
        errors.append(f"Validation unverified_image_joins={val_ann_counts.get('unverified_image_joins')}")
    if val_ann_counts.get("dimension_mismatches", 0) != 0:
        errors.append(f"Validation dimension_mismatches={val_ann_counts.get('dimension_mismatches')}")
    if val_ann_counts.get("unexpected_members", 0) != 0:
        errors.append(f"Validation unexpected_members={val_ann_counts.get('unexpected_members')}")
    if val_ann_counts.get("unreadable_associated_images", 0) != 0:
        errors.append(f"Validation unreadable_associated_images={val_ann_counts.get('unreadable_associated_images')}")
    if val_ann.get("images_without_xml_in_scanned_scope", 0) != 0:
        errors.append(
            f"Validation images_without_xml_in_scanned_scope={val_ann.get('images_without_xml_in_scanned_scope')}"
        )

    tr = splits.get("train") or {}
    if not (tr.get("image_artifact") or {}).get("reference_match"):
        errors.append("Training image archive reference_match failed")
    if not (tr.get("xml_artifact") or {}).get("reference_match"):
        errors.append("Training XML archive reference_match failed")
    tr_imgs = tr.get("images") or {}
    tr_counts = tr_imgs.get("counts") or {}
    if tr_imgs.get("partial") is not False:
        errors.append("Training images audit marked partial")
    if tr_imgs.get("boundary") is not None:
        errors.append("Training images audit has incomplete boundary")
    if tr_counts.get("readable_class_archives") != 1000:
        errors.append(f"Training readable_class_archives={tr_counts.get('readable_class_archives')} != 1000")
    if tr_counts.get("unreadable_class_archives", 0) != 0:
        errors.append(f"Training unreadable_class_archives={tr_counts.get('unreadable_class_archives')}")
    if tr_counts.get("discovered") != 1281167 or tr_counts.get("decoded") != 1281167:
        errors.append(
            f"Training images discovered/decoded={tr_counts.get('discovered')}/{tr_counts.get('decoded')} != 1281167/1281167"
        )
    if tr_counts.get("decode_failures", 0) != 0:
        errors.append(f"Training decode_failures={tr_counts.get('decode_failures')}")
    if tr_counts.get("duplicate_filenames", 0) != 0:
        errors.append(f"Training duplicate_filenames={tr_counts.get('duplicate_filenames')}")
    if tr_counts.get("unexpected_files", 0) != 0:
        errors.append(f"Training unexpected_files={tr_counts.get('unexpected_files')}")
    if tr_imgs.get("unobserved_train_classes"):
        errors.append(f"Training unobserved classes: {len(tr_imgs.get('unobserved_train_classes'))}")
    if len(tr_imgs.get("class_counts") or {}) != 1000:
        errors.append(f"Training class_counts={len(tr_imgs.get('class_counts') or {})} != 1000")
    for issue in tr_imgs.get("issues") or []:
        if isinstance(issue, (list, tuple)) and len(issue) >= 2 and issue[1] in FATAL_AUDIT_IMAGE_ISSUES:
            errors.append(f"Training fatal image issue {issue[1]} on {issue[0]}")
    tr_ann = tr.get("annotations") or {}
    tr_ann_counts = tr_ann.get("counts") or {}
    if tr_ann_counts.get("annotation_files") != 544546:
        errors.append(f"Training annotation_files={tr_ann_counts.get('annotation_files')} != 544546")
    if tr_ann_counts.get("unverified_image_joins", 0) != 0:
        errors.append(f"Training unverified_image_joins={tr_ann_counts.get('unverified_image_joins')}")
    if tr_ann_counts.get("orphaned_annotations", 0) != 0:
        errors.append(f"Training orphaned_annotations={tr_ann_counts.get('orphaned_annotations')}")
    if tr_ann_counts.get("unexpected_members", 0) != 0:
        errors.append(f"Training unexpected_members={tr_ann_counts.get('unexpected_members')}")
    if tr_ann_counts.get("unreadable_associated_images", 0) != 0:
        errors.append(f"Training unreadable_associated_images={tr_ann_counts.get('unreadable_associated_images')}")
    checked_joins = tr_ann_counts.get("checked_image_joins")
    invalid_anns = tr_ann_counts.get("invalid_annotations", 0)
    if checked_joins is None or (int(checked_joins) + int(invalid_anns)) != 544546:
        errors.append(
            f"Training checked_image_joins+invalid_annotations={checked_joins}+{invalid_anns} != 544546"
        )
    return errors


def build_canonical_external_config(
    *,
    template_path: Path,
    output_config_path: Path,
    root: Path,
    filename: str,
    validation_xml: Path,
    inventory_python: Path,
) -> Path:
    """Create/update external production YAML (e.g., .cache/acquisition.yaml) without altering historical configs."""
    root = download_imagenet.live_path(root)
    dest_dir = root.parent
    verified_json = dest_dir / "inventory" / "verified.json"
    updates = {
        "destination": None,
        "inventory_dir": (dest_dir / "inventory").as_posix(),
        "download_root": root.as_posix(),
        "train_archive": (root / "completed" / filename).as_posix(),
        "train_images": (root / "completed" / filename).as_posix(),
        "validation_images": (root / "completed" / "ILSVRC2012_img_val.tar").as_posix(),
        "validation_archive": (root / "completed" / "ILSVRC2012_img_val.tar").as_posix(),
        "train_xml": (root / "completed" / "ILSVRC2012_bbox_train_v2.tar.gz").as_posix(),
        "validation_xml": download_imagenet.live_path(validation_xml).as_posix(),
        "validation_xml_archive": download_imagenet.live_path(validation_xml).as_posix(),
        "devkit": (dest_dir / "devkit" / "data").as_posix(),
        "devkit_archive": (root / "completed" / "ILSVRC2012_devkit_t12.tar.gz").as_posix(),
        "train_expected_xml": 544546,
        "validation_expected_xml": 50000,
        "verified_inventory": verified_json.as_posix(),
    }
    py_script = (
        "import json, pathlib, sys, yaml\n"
        "tpl = pathlib.Path(sys.argv[1])\n"
        "out = pathlib.Path(sys.argv[2])\n"
        "updates = json.loads(sys.argv[3])\n"
        "cfg = yaml.safe_load(tpl.read_text(encoding='utf-8'))\n"
        "cfg.update(updates)\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "tmp = out.with_name('.' + out.name + '.tmp')\n"
        "tmp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')\n"
        "tmp.replace(out)\n"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    res = subprocess.run(
        [str(inventory_python), "-B", "-c", py_script, str(template_path), str(output_config_path), json.dumps(updates)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Failed writing canonical external config {output_config_path}: {res.stderr.strip()}")
    return output_config_path


def _compute_partial_consistency(
    torrent: dict,
    tpart: Path,
    tstate_path: Path,
    tstate: dict,
    manifest_entry: dict,
    *,
    writer_held: bool = False,
) -> tuple[bool, str | None, int]:
    """Return (needs_recheck, fatal_blocker_message, in_flight_uncheckpointed_bytes)."""
    if not tstate_path.is_file():
        if tpart.is_file() and tpart.stat().st_size > 0:
            return True, None, 0
        return False, None, 0

    if not isinstance(tstate, dict) or not tstate:
        if tpart.is_file():
            return True, None, 0
        return False, None, 0

    expected_len = int(torrent["length"])
    piece_len = int(torrent["piece_length"])
    total_pieces = int(torrent["total_pieces"])

    if (
        tstate.get("filename") != torrent["name"]
        or tstate.get("info_hash") != torrent["info_hash"]
        or tstate.get("expected_bytes") != expected_len
        or tstate.get("piece_length") != piece_len
        or tstate.get("total_pieces") != total_pieces
    ):
        return True, None, 0

    bitmask = tstate.get("bitmask", "")
    if not isinstance(bitmask, str) or len(bitmask) != total_pieces or not (set(bitmask) <= {"0", "1"}):
        return True, None, 0

    ones = bitmask.count("1")
    verified_bytes = download_torrent.verified_bytes_from_bitmask(bitmask, piece_len, expected_len)
    if tstate.get("verified_pieces") != ones or tstate.get("current_bytes") != verified_bytes:
        return True, None, 0

    if ones > 0 and not tpart.is_file():
        final_candidate = tpart.parent.parent / "completed" / torrent["name"]
        if (
            ones == total_pieces
            and final_candidate.is_file()
            and final_candidate.stat().st_size == expected_len
            and manifest_entry.get("status") in ("verifying", "complete")
        ):
            return False, None, 0
        return False, "Missing torrent partial file despite recorded verified pieces; run recheck manually after inspection", 0

    in_flight_bytes = 0
    if tpart.is_file():
        part_size = tpart.stat().st_size
        if part_size > expected_len:
            return True, None, 0
        if ones > 0:
            last_one = bitmask.rfind("1")
            off, plen = download_torrent.piece_bounds(last_one, piece_len, expected_len)
            highest_end = off + plen
        else:
            highest_end = 0
        if part_size < highest_end:
            return True, None, 0
        if part_size > highest_end:
            delta = part_size - highest_end
            max_in_flight = int(download_torrent.CHECKPOINT_BYTES) + int(piece_len)
            if writer_held and delta <= max_in_flight:
                in_flight_bytes = delta
            else:
                return True, None, 0

    for err in (tstate.get("last_error"), manifest_entry.get("last_error")):
        if isinstance(err, str):
            if any(m in err for m in RECHECK_ERROR_MARKERS) or ("Piece " in err and "SHA-1 mismatch" in err):
                return True, None, 0
    return False, None, in_flight_bytes


def _inspect_partial_consistency(
    torrent: dict,
    tpart: Path,
    tstate_path: Path,
    tstate: dict,
    manifest_entry: dict,
    *,
    writer_held: bool = False,
) -> tuple[bool, str | None]:
    """Return (needs_recheck, fatal_blocker_message)."""
    needs_recheck, fatal_msg, _in_flight = _compute_partial_consistency(
        torrent,
        tpart,
        tstate_path,
        tstate,
        manifest_entry,
        writer_held=writer_held,
    )
    return needs_recheck, fatal_msg


class SpeedTracker:
    def __init__(self, rolling_window_seconds: float = 600.0):
        self.rolling_window_seconds = rolling_window_seconds
        self.samples: deque[tuple[float, int]] = deque()
        self.last_distinct_bytes: int | None = None
        self.last_distinct_ts: float | None = None
        self.prev_distinct_bytes: int | None = None
        self.prev_distinct_ts: float | None = None

    def reset(self, now_mono: float, current_bytes: int) -> None:
        self.samples.clear()
        self.samples.append((now_mono, int(current_bytes)))
        self.last_distinct_bytes = int(current_bytes)
        self.last_distinct_ts = now_mono
        self.prev_distinct_bytes = None
        self.prev_distinct_ts = None

    def record(self, now_mono: float, current_bytes: int, active_downloading: bool) -> dict:
        b = int(current_bytes)
        if not self.samples:
            self.reset(now_mono, b)
        elif b < (self.last_distinct_bytes or 0):
            self.reset(now_mono, b)
        elif b > (self.last_distinct_bytes or 0):
            self.prev_distinct_bytes = self.last_distinct_bytes
            self.prev_distinct_ts = self.last_distinct_ts
            self.last_distinct_bytes = b
            self.last_distinct_ts = now_mono
            self.samples.append((now_mono, b))

        cutoff = now_mono - self.rolling_window_seconds
        while len(self.samples) > 2 and self.samples[1][0] <= cutoff:
            self.samples.popleft()

        cur_bps: float | None = None
        if active_downloading and self.prev_distinct_ts is not None and self.last_distinct_ts is not None:
            dt = self.last_distinct_ts - self.prev_distinct_ts
            db = (self.last_distinct_bytes or 0) - (self.prev_distinct_bytes or 0)
            age = now_mono - self.last_distinct_ts
            if dt > 0 and db > 0:
                if age <= max(120.0, dt * 2.5):
                    cur_bps = round(db / dt, 2)
                else:
                    cur_bps = 0.0

        avg_bps: float | None = None
        if len(self.samples) >= 2:
            dt_avg = self.samples[-1][0] - self.samples[0][0]
            db_avg = self.samples[-1][1] - self.samples[0][1]
            if dt_avg > 0 and db_avg > 0:
                avg_bps = round(db_avg / dt_avg, 2)
        return {
            "current_speed_bps": cur_bps,
            "rolling_avg_speed_bps": avg_bps,
        }


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"osr.supervisor.{log_path}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        with contextlib.suppress(OSError):
            h.close()
        logger.removeHandler(h)
    fh = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%dT%H:%M:%S%z"))
    logger.addHandler(fh)
    if sys.stderr is not None:
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%dT%H:%M:%S%z"))
        logger.addHandler(sh)
    return logger


def close_logger(logger: logging.Logger | None) -> None:
    if logger is None:
        return
    for h in list(logger.handlers):
        with contextlib.suppress(OSError):
            h.flush()
            h.close()
        logger.removeHandler(h)


def prune_child_logs(logs_dir: Path, keep: int = MAX_CHILD_LOG_PAIRS) -> None:
    if not logs_dir.is_dir():
        return
    out_logs = sorted(logs_dir.glob("train_supervisor_*.out.log"), key=lambda p: p.name, reverse=True)
    for old_out in out_logs[keep:]:
        err_pair = old_out.with_name(old_out.name[:-8] + ".err.log")
        with contextlib.suppress(OSError):
            old_out.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            err_pair.unlink(missing_ok=True)


class DownloadSupervisor:
    def __init__(
        self,
        *,
        root: Path,
        plan: Path,
        torrent: Path,
        expected_info_hash: str,
        python_exe: Path,
        inventory_python_exe: Path,
        audit_output: Path,
        audit_workers: int,
        validation_xml: Path,
        external_config: Path,
        task_name: str,
        poll_seconds: float = 30.0,
        stall_seconds: float = 600.0,
        stop_timeout: float = 60.0,
        downloader_retries: int = 2,
        batch_pieces: int = 32,
        min_free_margin_bytes: int = 256 * 1024 * 1024,
        force_recheck: bool = False,
        skip_post_download: bool = False,
        use_scheduler: bool = True,
        max_cycles: int | None = None,
        jitter_fraction: float = 0.15,
        probe_fn=None,
        disk_usage_fn=None,
        sleep_fn=None,
        now_mono_fn=None,
    ):
        self.root = download_imagenet.live_path(root)
        self.plan_path = download_imagenet.live_path(plan)
        self.torrent_path = download_imagenet.live_path(torrent)
        self.expected_info_hash = download_torrent.normalize_expected_info_hash(expected_info_hash) or ""
        self.python_exe = download_imagenet.live_path(python_exe)
        self.inventory_python_exe = download_imagenet.live_path(inventory_python_exe)
        self.audit_output = download_imagenet.live_path(audit_output)
        self.audit_workers = int(audit_workers)
        self.validation_xml = download_imagenet.live_path(validation_xml)
        self.external_config = download_imagenet.live_path(external_config)
        self.task_name = task_name
        self.poll_seconds = max(0.05, float(poll_seconds))
        self.stall_seconds = max(0.5, float(stall_seconds))
        self.stop_timeout = max(1.0, float(stop_timeout))
        self.downloader_retries = max(0, min(8, int(downloader_retries)))
        self.batch_pieces = max(1, int(batch_pieces))
        self.min_free_margin_bytes = max(0, int(min_free_margin_bytes))
        self.force_recheck = bool(force_recheck)
        self.skip_post_download = bool(skip_post_download)
        self.use_scheduler = bool(use_scheduler)
        self.max_cycles = max_cycles
        self.jitter_fraction = float(jitter_fraction)
        self.probe_fn = probe_fn or probe_webseed_endpoint
        self.disk_usage_fn = disk_usage_fn or shutil.disk_usage
        self.sleep_fn = sleep_fn or time.sleep
        self.now_mono_fn = now_mono_fn or time.monotonic

        self.supervisor_lock_path = self.root / SUPERVISOR_LOCK_NAME
        self.writer_lock_path = self.root / "writer.lock"
        self.state_path = self.root / SUPERVISOR_STATE_NAME
        self.stop_marker_path = self.root / SUPERVISOR_STOP_NAME
        self.downloader_stop_path = self.root / DOWNLOADER_STOP_NAME
        self.manifest_path = self.root / "download_manifest.json"
        self.logs_dir = self.root / "logs"
        self.log_path = self.logs_dir / SUPERVISOR_LOG_NAME
        self.logger: logging.Logger | None = None

        self.started_at = utc_now_iso()
        self.pid = os.getpid()
        self.create_time = get_process_create_time(self.pid)
        self.speed_tracker = SpeedTracker()
        self._shutdown_requested = False
        self._last_task_refresh_mono = 0.0

        # Runtime tracking
        self.state: dict = _read_json_safe(self.state_path, {})
        if not isinstance(self.state, dict):
            self.state = {}
        self.consecutive_failures = int(self.state.get("consecutive_failures", 0))
        self.supervisor_retry_count = int(self.state.get("supervisor_retry_count", 0))
        self.stall_restart_count = int(self.state.get("stall_restart_count", 0))
        self.piece_mismatch_streak = int(self.state.get("piece_mismatch_streak", 0))

    def _log(self, level: str, msg: str) -> None:
        if self.logger is not None:
            with contextlib.suppress(OSError):
                getattr(self.logger, level)(msg)

    def _is_storage_accessible(self) -> tuple[bool, str | None]:
        anchor = Path(self.root.anchor) if self.root.anchor else self.root
        try:
            if self.root.anchor and not anchor.exists():
                return False, f"Dataset drive unavailable: {anchor}"
            probe_path = self.root if self.root.exists() else anchor
            if not probe_path.exists():
                return False, f"Dataset storage path unavailable: {probe_path}"
            self.disk_usage_fn(probe_path)
            return True, None
        except OSError as exc:
            return False, f"Dataset storage inaccessible ({type(exc).__name__})"

    def _is_user_stop_pending(self) -> bool:
        if self._shutdown_requested:
            return True
        with contextlib.suppress(OSError):
            if self.stop_marker_path.exists():
                return True
            if self.downloader_stop_path.exists() and not self.state.get("stall_stop_active"):
                return True
        return False

    def _disable_scheduler_on_permanent_block(self) -> None:
        if self.use_scheduler:
            set_scheduled_task_enabled(self.task_name, False)

    def _validate_config_and_torrent(self) -> tuple[dict, dict, list[str]]:
        if self.root.is_relative_to(REPO_ROOT):
            raise download_torrent.Unsafe("Use external storage for download root")
        torrent = download_torrent.parse_torrent(self.torrent_path)
        entry = download_torrent.find_plan_entry(self.plan_path, torrent["name"])
        if torrent["name"] == DEFAULT_FILENAME and entry.get("allow_peer_wire", False) is not False:
            raise download_torrent.Unsafe(
                "Plan enables peer_wire for ILSVRC2012_img_train.tar; use tracked configs/images.plan.json"
            )
        download_torrent.validate_torrent_against_plan(torrent, entry, self.expected_info_hash or None)
        allowed_webseed_hosts = entry.get("allowed_webseed_hosts")
        approved_urls, _hosts, _rejected = download_torrent.extract_webseed_urls(
            torrent, allowed_hosts=allowed_webseed_hosts
        )
        if not approved_urls:
            raise download_torrent.Unsafe("No approved HTTPS web-seed URL")
        return torrent, entry, approved_urls

    def _persist_state(
        self,
        *,
        status: str,
        torrent: dict | None = None,
        downloader_pid: int | None = None,
        downloader_create_time: int | None = None,
        downloader_started_at: str | None = None,
        downloader_mode: str | None = None,
        last_error: str | None = None,
        blocker_reason: str | None = None,
        blocker_kind: str | None = None,
        blocker_recoverable: bool | None = None,
        next_retry_at: str | None = None,
        last_progress_at: str | None = None,
        stall_stop_active: bool | None = None,
        downloader_out_log: Path | None = None,
        downloader_err_log: Path | None = None,
        refresh_task: bool = False,
    ) -> dict:
        filename = torrent["name"] if torrent else self.state.get("filename", DEFAULT_FILENAME)
        expected_bytes = int(torrent["length"]) if torrent else int(self.state.get("expected_bytes", 147897477120))
        total_pieces = int(torrent["total_pieces"]) if torrent else int(self.state.get("total_pieces", 70524))
        piece_length = int(torrent["piece_length"]) if torrent else int(self.state.get("piece_length", 2097152))

        manifest = _read_json_safe(self.manifest_path, {})
        m_entry = manifest.get(filename, {}) if isinstance(manifest, dict) else {}
        tstate_path = self.root / "partial" / f"{filename}.torrent_state.json"
        tpart_path = self.root / "partial" / f"{filename}.torrent.part"
        final_path = self.root / "completed" / filename
        tstate = _read_json_safe(tstate_path, {})

        verified_pieces = int(tstate.get("verified_pieces", m_entry.get("verified_pieces", 0)) or 0)
        verified_bytes = int(tstate.get("current_bytes", m_entry.get("current_bytes", 0)) or 0)
        if final_path.is_file() and m_entry.get("status") == "complete" and final_path.stat().st_size == expected_bytes:
            verified_pieces = total_pieces
            verified_bytes = expected_bytes
        remaining_bytes = max(0, expected_bytes - verified_bytes)
        remaining_pieces = max(0, total_pieces - verified_pieces)
        pct = round(100.0 * verified_bytes / expected_bytes, 4) if expected_bytes > 0 else 0.0

        partial_file_bytes = 0
        with contextlib.suppress(OSError):
            if tpart_path.is_file():
                partial_file_bytes = tpart_path.stat().st_size

        writer_held = is_lock_held(self.writer_lock_path)
        dl_alive = is_process_alive(downloader_pid, downloader_create_time)
        speed_info = self.speed_tracker.record(
            self.now_mono_fn(), verified_bytes, active_downloading=(status == STATE_DOWNLOADING and dl_alive)
        )
        avg_bps = speed_info["rolling_avg_speed_bps"]
        eta_seconds = int(remaining_bytes / avg_bps) if (avg_bps and avg_bps > 0 and remaining_bytes > 0) else None

        now_mono = self.now_mono_fn()
        sched_info = self.state.get("scheduled_task")
        if refresh_task or not isinstance(sched_info, dict) or (now_mono - self._last_task_refresh_mono) >= 120.0:
            self._last_task_refresh_mono = now_mono
            sched_info = query_scheduled_task(self.task_name) if self.use_scheduler else {
                "name": self.task_name,
                "registered": False,
                "state": None,
                "enabled": None,
                "last_run_time": None,
                "next_run_time": None,
                "last_task_result": None,
            }

        prev_post = self.state.get("post_download") if isinstance(self.state.get("post_download"), dict) else {}
        post_download = {
            "download_verified": bool(prev_post.get("download_verified", False)),
            "verified_sha256": prev_post.get("verified_sha256") or m_entry.get("verified_sha256"),
            "audit_status": prev_post.get("audit_status", "not_started"),
            "audit_output": str(self.audit_output),
            "audit_summary_path": str(self.audit_output / "summary.json"),
            "inventory_status": prev_post.get("inventory_status", "not_started"),
            "external_config_path": str(self.external_config),
            "verified_inventory_path": str(self.root.parent / "inventory" / "verified.json"),
            "last_error": prev_post.get("last_error"),
        }

        prev_paths = self.state.get("paths") if isinstance(self.state.get("paths"), dict) else {}
        out_log_str = str(downloader_out_log) if downloader_out_log else prev_paths.get("downloader_log_out")
        err_log_str = str(downloader_err_log) if downloader_err_log else prev_paths.get("downloader_log_err")

        payload = {
            "schema_version": "1.0",
            "filename": filename,
            "expected_bytes": expected_bytes,
            "verified_bytes": verified_bytes,
            "remaining_bytes": remaining_bytes,
            "percent_complete": pct,
            "verified_pieces": verified_pieces,
            "total_pieces": total_pieces,
            "remaining_pieces": remaining_pieces,
            "piece_length": piece_length,
            "partial_file_bytes": partial_file_bytes,
            "status": status,
            "downloader_phase": tstate.get("status") or m_entry.get("status") or "none",
            "current_speed_bps": speed_info["current_speed_bps"],
            "rolling_avg_speed_bps": speed_info["rolling_avg_speed_bps"],
            "eta_seconds": eta_seconds,
            "manifest_retry_count": int(m_entry.get("retry_count", 0) or 0),
            "supervisor_retry_count": self.supervisor_retry_count,
            "consecutive_failures": self.consecutive_failures,
            "stall_restart_count": self.stall_restart_count,
            "piece_mismatch_streak": self.piece_mismatch_streak,
            "retry_count": int(m_entry.get("retry_count", 0) or 0) + self.supervisor_retry_count,
            "last_checkpoint_at": tstate.get("updated") or m_entry.get("updated"),
            "last_progress_at": last_progress_at or self.state.get("last_progress_at") or tstate.get("updated"),
            "last_error": last_error,
            "blocker_kind": blocker_kind,
            "blocker_reason": blocker_reason,
            "blocker_recoverable": (
                blocker_recoverable
                if blocker_recoverable is not None
                else (blocker_kind in STORAGE_RECOVERABLE_BLOCKERS if blocker_kind else None)
            ),
            "next_retry_at": next_retry_at,
            "writer_lock_held": writer_held,
            "stop_requested": self.stop_marker_path.exists(),
            "stall_stop_active": (
                bool(stall_stop_active)
                if stall_stop_active is not None
                else bool(self.state.get("stall_stop_active", False))
            ),
            "downloader": {
                "pid": downloader_pid,
                "create_time": downloader_create_time,
                "alive": dl_alive,
                "started_at": downloader_started_at,
                "command_mode": downloader_mode,
            },
            "supervisor": {
                "pid": self.pid,
                "create_time": self.create_time,
                "alive": True,
                "started_at": self.started_at,
                "heartbeat_at": utc_now_iso(),
            },
            "scheduled_task": sched_info,
            "post_download": post_download,
            "paths": {
                "root": str(self.root),
                "plan": str(self.plan_path),
                "torrent": str(self.torrent_path),
                "supervisor_state": str(self.state_path),
                "supervisor_log": str(self.log_path),
                "downloader_log_out": out_log_str,
                "downloader_log_err": err_log_str,
                "stop_marker": str(self.stop_marker_path),
            },
        }
        self.state = payload
        _save_json_atomic(self.state_path, payload)
        return payload

    def _sleep_interruptible(self, seconds: float) -> bool:
        """Sleep up to `seconds`, returning True if user stop or shutdown was requested."""
        end_ts = self.now_mono_fn() + max(0.0, seconds)
        while True:
            if self._shutdown_requested or self.stop_marker_path.exists():
                return True
            if self.downloader_stop_path.exists() and not self.state.get("stall_stop_active"):
                return True
            remaining = end_ts - self.now_mono_fn()
            if remaining <= 0:
                return False
            self.sleep_fn(min(1.0, remaining))

    def _check_user_stop_intent(self, torrent: dict | None = None) -> bool:
        if self.stop_marker_path.exists():
            self._persist_state(
                status=STATE_USER_PAUSED,
                torrent=torrent,
                last_error=self.state.get("last_error"),
                blocker_reason=None,
                blocker_kind=None,
                next_retry_at=None,
                refresh_task=True,
            )
            return True
        if self.downloader_stop_path.exists() and not self.state.get("stall_stop_active"):
            _save_json_atomic(
                self.stop_marker_path,
                {"stopped_at": utc_now_iso(), "reason": "external_downloader_stop_sentinel"},
            )
            if self.use_scheduler:
                set_scheduled_task_enabled(self.task_name, False)
            self._persist_state(
                status=STATE_USER_PAUSED,
                torrent=torrent,
                last_error=None,
                blocker_reason=None,
                blocker_kind=None,
                next_retry_at=None,
                refresh_task=True,
            )
            return True
        return False

    def _run_recheck(self, torrent: dict) -> bool:
        if self._is_user_stop_pending():
            self._log("info", "User stop or shutdown pending before recheck; skipping")
            return False
        self._log("info", "Starting download_torrent.py recheck")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        tag = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        out_p = self.logs_dir / f"recheck_supervisor_{tag}.out.log"
        err_p = self.logs_dir / f"recheck_supervisor_{tag}.err.log"
        cmd = [
            str(self.python_exe),
            "-B",
            "-u",
            str(REPO_ROOT / "scripts" / "download_torrent.py"),
            "recheck",
            "--root",
            str(self.root),
            "--plan",
            str(self.plan_path),
            "--torrent",
            str(self.torrent_path),
            "--expected-info-hash",
            self.expected_info_hash,
        ]
        creationflags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
        with out_p.open("w", encoding="utf-8") as fout, err_p.open("w", encoding="utf-8") as ferr:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=fout,
                stderr=ferr,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            proc_ct = get_process_create_time(proc.pid)
            started_iso = utc_now_iso()
            while proc.poll() is None:
                if self._is_user_stop_pending():
                    self._log("info", "Stopping download_torrent.py recheck on user stop or shutdown")
                    self._terminate_subprocess(proc)
                    lock_deadline = self.now_mono_fn() + 10.0
                    while is_lock_held(self.writer_lock_path) and self.now_mono_fn() < lock_deadline:
                        self.sleep_fn(0.25)
                    return False
                self._persist_state(
                    status=STATE_RECHECKING,
                    torrent=torrent,
                    downloader_pid=proc.pid,
                    downloader_create_time=proc_ct,
                    downloader_started_at=started_iso,
                    downloader_mode="recheck",
                    downloader_out_log=out_p,
                    downloader_err_log=err_p,
                )
                if self._sleep_interruptible(min(self.poll_seconds, 5.0)):
                    # Recheck is read-only until final save; stop immediately on user stop or shutdown
                    if self._is_user_stop_pending():
                        self._log("info", "Stopping download_torrent.py recheck on user stop or shutdown")
                        self._terminate_subprocess(proc)
                        lock_deadline = self.now_mono_fn() + 10.0
                        while is_lock_held(self.writer_lock_path) and self.now_mono_fn() < lock_deadline:
                            self.sleep_fn(0.25)
                        return False
            rc = proc.returncode
        self._log("info", f"download_torrent.py recheck exited rc={rc}")
        return rc == 0

    def _stop_owned_process_safely(
        self,
        proc: subprocess.Popen,
        proc_ct: int | None,
        torrent: dict,
        *,
        for_stall: bool,
        internal_reason: str | None = None,
    ) -> None:
        if for_stall and internal_reason is None:
            internal_reason = "Download stalled; initiating cooperative shutdown"
        preexisting_user_stop = self.stop_marker_path.exists() or (
            self.downloader_stop_path.exists() and not self.state.get("stall_stop_active")
        )
        internal_stop = bool(internal_reason) and not preexisting_user_stop
        if internal_stop:
            self._persist_state(
                status=STATE_RETRYING,
                torrent=torrent,
                downloader_pid=proc.pid,
                downloader_create_time=proc_ct,
                stall_stop_active=True,
                last_error=internal_reason,
            )
        try:
            self.downloader_stop_path.touch()
        except OSError:
            pass
        deadline = self.now_mono_fn() + self.stop_timeout
        while proc.poll() is None and self.now_mono_fn() < deadline:
            self.sleep_fn(0.5)
        if proc.poll() is None:
            self._log("warning", f"Downloader pid={proc.pid} ignored cooperative STOP for {self.stop_timeout}s; terminating owned process")
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=8.0)
            if proc.poll() is None:
                proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5.0)
        # Wait briefly for OS lock release
        lock_deadline = self.now_mono_fn() + 10.0
        while is_lock_held(self.writer_lock_path) and self.now_mono_fn() < lock_deadline:
            self.sleep_fn(0.25)
        if internal_stop and not self.stop_marker_path.exists():
            with contextlib.suppress(OSError):
                self.downloader_stop_path.unlink(missing_ok=True)
            final_msg = (
                "Stalled downloader stopped cleanly for restart"
                if for_stall
                else (internal_reason or "Supervisor shutdown requested; download paused for recovery")
            )
            self._persist_state(
                status=STATE_RETRYING,
                torrent=torrent,
                stall_stop_active=False,
                last_error=final_msg,
            )

    def _stop_adopted_writer_on_user_stop(
        self,
        ext_pid: int | None,
        ext_ct: int | None,
        torrent: dict,
    ) -> None:
        if self.downloader_stop_path.exists() and not self.stop_marker_path.exists() and not self.state.get("stall_stop_active"):
            _save_json_atomic(
                self.stop_marker_path,
                {"stopped_at": utc_now_iso(), "reason": "external_downloader_stop_sentinel"},
            )
            if self.use_scheduler:
                set_scheduled_task_enabled(self.task_name, False)
        with contextlib.suppress(OSError):
            self.downloader_stop_path.touch()
        deadline = self.now_mono_fn() + self.stop_timeout
        while is_lock_held(self.writer_lock_path) and self.now_mono_fn() < deadline:
            if ext_pid and not is_process_alive(ext_pid, ext_ct):
                break
            self.sleep_fn(0.5)
        if is_lock_held(self.writer_lock_path) and ext_pid and is_process_alive(ext_pid, ext_ct):
            self._log("warning", f"Adopted downloader pid={ext_pid} ignored cooperative STOP for {self.stop_timeout}s; terminating")
            terminate_verified_process(ext_pid, ext_ct, "download_torrent.py", self.root)
        lock_deadline = self.now_mono_fn() + 10.0
        while is_lock_held(self.writer_lock_path) and self.now_mono_fn() < lock_deadline:
            self.sleep_fn(0.25)
        self._check_user_stop_intent(torrent)

    def _monitor_existing_writer(self, torrent: dict) -> str:
        """Monitor an existing external writer.lock holder without starting a duplicate writer."""
        procs = discover_matching_python_processes("download_torrent.py", self.root)
        ext = procs[0] if procs else None
        ext_pid = ext["pid"] if ext else None
        ext_ct = ext["create_time"] if ext else None
        ext_cmd = str((ext or {}).get("command_line") or "").lower()
        self._log("info", f"Detected existing writer.lock holder pid={ext_pid}; monitoring instead of spawning duplicate")
        last_pieces = self._current_verified_pieces(torrent["name"])
        last_prog_mono = self.now_mono_fn()
        last_prog_iso = utc_now_iso()
        while is_lock_held(self.writer_lock_path):
            user_stop_only = self.stop_marker_path.exists() or (
                self.downloader_stop_path.exists() and not self.state.get("stall_stop_active")
            )
            if user_stop_only:
                self._stop_adopted_writer_on_user_stop(ext_pid, ext_ct, torrent)
                return "user_paused"
            if self._shutdown_requested:
                return "shutdown"
            now_mono = self.now_mono_fn()
            cur_pieces = self._current_verified_pieces(torrent["name"])
            progressed = cur_pieces > last_pieces
            if progressed:
                last_pieces = cur_pieces
                last_prog_mono = now_mono
                last_prog_iso = utc_now_iso()
                if self.consecutive_failures != 0 or self.piece_mismatch_streak != 0:
                    self.consecutive_failures = 0
                    self.piece_mismatch_streak = 0
            tstate = _read_json_safe(self.root / "partial" / f"{torrent['name']}.torrent_state.json", {})
            phase = tstate.get("status")
            is_verifying = phase == "verifying" or cur_pieces >= int(torrent["total_pieces"])
            is_rechecking = (" recheck " in f" {ext_cmd} ")
            if is_verifying:
                last_prog_mono = now_mono
                st = STATE_VERIFYING
            elif is_rechecking:
                last_prog_mono = now_mono
                st = STATE_RECHECKING
            elif phase == "retry":
                st = STATE_RETRYING
            else:
                st = STATE_DOWNLOADING
            self._persist_state(
                status=st,
                torrent=torrent,
                downloader_pid=ext_pid,
                downloader_create_time=ext_ct,
                downloader_mode="recheck" if is_rechecking else "external",
                last_error=tstate.get("last_error"),
                last_progress_at=last_prog_iso if progressed else None,
            )
            if (
                not is_verifying
                and not is_rechecking
                and ext_pid
                and is_process_alive(ext_pid, ext_ct)
                and (now_mono - last_prog_mono) >= self.stall_seconds
            ):
                self._log(
                    "warning",
                    f"Confirmed stall on adopted downloader pid={ext_pid} after {now_mono - last_prog_mono:.1f}s "
                    f"(pieces={cur_pieces}/{torrent['total_pieces']}, phase={phase}); initiating cooperative shutdown",
                )
                self.stall_restart_count += 1
                self._persist_state(
                    status=STATE_RETRYING,
                    torrent=torrent,
                    downloader_pid=ext_pid,
                    downloader_create_time=ext_ct,
                    stall_stop_active=True,
                    last_error="Adopted downloader stalled; initiating cooperative shutdown",
                )
                with contextlib.suppress(OSError):
                    self.downloader_stop_path.touch()
                deadline = self.now_mono_fn() + self.stop_timeout
                while is_process_alive(ext_pid, ext_ct) and self.now_mono_fn() < deadline:
                    self.sleep_fn(0.5)
                if is_process_alive(ext_pid, ext_ct):
                    terminate_verified_process(ext_pid, ext_ct, "download_torrent.py", self.root)
                lock_deadline = self.now_mono_fn() + 10.0
                while is_lock_held(self.writer_lock_path) and self.now_mono_fn() < lock_deadline:
                    self.sleep_fn(0.25)
                if not self.stop_marker_path.exists():
                    with contextlib.suppress(OSError):
                        self.downloader_stop_path.unlink(missing_ok=True)
                self.consecutive_failures += 1
                self.supervisor_retry_count += 1
                delay = compute_retry_delay(self.consecutive_failures, jitter_fraction=self.jitter_fraction)
                next_iso = (
                    datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=delay)
                ).isoformat()
                self._persist_state(
                    status=STATE_RETRYING,
                    torrent=torrent,
                    stall_stop_active=False,
                    last_error=f"Stalled adopted transfer recovered; restarting in {delay:.1f}s",
                    next_retry_at=next_iso,
                    refresh_task=True,
                )
                self._sleep_interruptible(delay)
                return "stalled"
            if self._sleep_interruptible(self.poll_seconds):
                user_stop_only = self.stop_marker_path.exists() or (
                    self.downloader_stop_path.exists() and not self.state.get("stall_stop_active")
                )
                if user_stop_only:
                    self._stop_adopted_writer_on_user_stop(ext_pid, ext_ct, torrent)
                    return "user_paused"
                return "shutdown"
            if not ext_pid or not is_process_alive(ext_pid, ext_ct):
                procs = discover_matching_python_processes("download_torrent.py", self.root)
                ext = procs[0] if procs else None
                ext_pid = ext["pid"] if ext else None
                ext_ct = ext["create_time"] if ext else None
                ext_cmd = str((ext or {}).get("command_line") or "").lower()
        return "released"

    def _current_verified_pieces(self, filename: str) -> int:
        tstate = _read_json_safe(self.root / "partial" / f"{filename}.torrent_state.json", {})
        if isinstance(tstate, dict) and "verified_pieces" in tstate:
            return int(tstate["verified_pieces"] or 0)
        manifest = _read_json_safe(self.manifest_path, {})
        if isinstance(manifest, dict) and filename in manifest:
            return int(manifest[filename].get("verified_pieces", 0) or 0)
        return 0

    def _current_verified_bytes(self, filename: str) -> int:
        tstate = _read_json_safe(self.root / "partial" / f"{filename}.torrent_state.json", {})
        if isinstance(tstate, dict) and "current_bytes" in tstate:
            return int(tstate["current_bytes"] or 0)
        manifest = _read_json_safe(self.manifest_path, {})
        if isinstance(manifest, dict) and filename in manifest:
            return int(manifest[filename].get("current_bytes", 0) or 0)
        return 0

    def _is_download_complete_on_disk(self, torrent: dict) -> tuple[bool, dict]:
        filename = torrent["name"]
        final = self.root / "completed" / filename
        manifest = _read_json_safe(self.manifest_path, {})
        m_entry = manifest.get(filename, {}) if isinstance(manifest, dict) else {}
        ok = (
            final.is_file()
            and final.stat().st_size == int(torrent["length"])
            and m_entry.get("status") == "complete"
            and bool(m_entry.get("verified_sha256"))
        )
        return ok, m_entry

    def _classify_failure(
        self,
        *,
        torrent: dict,
        entry: dict,
        approved_urls: list[str],
        diag: dict,
        rc: int | None,
    ) -> dict:
        filename = torrent["name"]
        tstate = _read_json_safe(self.root / "partial" / f"{filename}.torrent_state.json", {})
        manifest = _read_json_safe(self.manifest_path, {})
        m_entry = manifest.get(filename, {}) if isinstance(manifest, dict) else {}
        tpart = self.root / "partial" / f"{filename}.torrent.part"

        disk_ok, disk_kind, disk_msg = check_storage_ready(
            self.root,
            tpart,
            int(torrent["length"]),
            already_complete=False,
            min_free_margin_bytes=self.min_free_margin_bytes,
            disk_usage_fn=self.disk_usage_fn,
        )
        if not disk_ok:
            return {
                "state": STATE_BLOCKED,
                "recoverable": True,
                "blocker_kind": disk_kind,
                "error": disk_msg,
                "retry_after": None,
                "needs_recheck": False,
            }

        raw_errs = [
            str(x)
            for x in (
                tstate.get("last_error"),
                m_entry.get("last_error"),
                diag.get("last_exit_line"),
            )
            if x
        ]
        combined_err = " | ".join(raw_errs)

        for marker in PERMANENT_UNSAFE_MARKERS:
            if marker in combined_err:
                return {
                    "state": STATE_BLOCKED,
                    "recoverable": False,
                    "blocker_kind": "permanent_unsafe",
                    "error": combined_err[:300],
                    "retry_after": None,
                    "needs_recheck": False,
                }
        if re.search(r"\bHTTP 4(?!08\b|29\b)\d\d\b", combined_err):
            return {
                "state": STATE_BLOCKED,
                "recoverable": False,
                "blocker_kind": "permanent_http",
                "error": combined_err[:300],
                "retry_after": None,
                "needs_recheck": False,
            }

        if "Piece " in combined_err and "SHA-1 mismatch" in combined_err:
            self.piece_mismatch_streak += 1
            if self.piece_mismatch_streak >= 2:
                return {
                    "state": STATE_BLOCKED,
                    "recoverable": False,
                    "blocker_kind": "persistent_checksum_mismatch",
                    "error": f"Persistent piece SHA-1 checksum mismatch ({combined_err[:200]})",
                    "retry_after": None,
                    "needs_recheck": False,
                }
            return {
                "state": STATE_RETRYING,
                "recoverable": True,
                "blocker_kind": None,
                "error": f"Piece SHA-1 mismatch detected; scheduling recheck and retry ({combined_err[:180]})",
                "retry_after": None,
                "needs_recheck": True,
            }

        http_statuses = list(diag.get("http_statuses") or [])
        retry_after = diag.get("retry_after_seconds")
        for code in http_statuses:
            if code in (401, 403, 404, 410, 416):
                return {
                    "state": STATE_BLOCKED,
                    "recoverable": False,
                    "blocker_kind": "permanent_http",
                    "error": f"HTTP {code}",
                    "retry_after": None,
                    "needs_recheck": False,
                }

        reasons = list(diag.get("transport_reasons") or [])
        errnos = set(diag.get("errno_codes") or []) | set(diag.get("winerror_codes") or [])
        if "SSLCertVerificationError" in reasons:
            return {
                "state": STATE_BLOCKED,
                "recoverable": False,
                "blocker_kind": "tls_certificate_error",
                "error": "TLS certificate verification failed",
                "retry_after": None,
                "needs_recheck": False,
            }

        if "gaierror" in reasons or bool(errnos & NETWORK_ERRNO_CODES):
            return {
                "state": STATE_WAITING_FOR_NETWORK,
                "recoverable": True,
                "blocker_kind": None,
                "error": f"Network/DNS unavailable ({','.join(reasons) or sorted(errnos)})",
                "retry_after": None,
                "needs_recheck": False,
            }

        if any(c in (408, 429, 500, 502, 503, 504) for c in http_statuses):
            last_code = [c for c in http_statuses if c in (408, 429, 500, 502, 503, 504)][-1]
            ra_note = f" (Retry-After {retry_after}s)" if retry_after else ""
            return {
                "state": STATE_RETRYING,
                "recoverable": True,
                "blocker_kind": None,
                "error": f"HTTP {last_code}{ra_note}",
                "retry_after": retry_after,
                "needs_recheck": False,
            }

        # Run a read-only network/endpoint probe to disambiguate offline vs transient vs permanent block
        probe_off = min(
            int(tstate.get("current_bytes", 0) or 0),
            max(0, int(torrent["length"]) - 1),
        )
        allowed_redir = entry.get("allowed_webseed_redirect_hosts") or entry.get("allowed_webseed_hosts")
        probe = self.probe_fn(
            approved_urls[0],
            allowed_redirect_hosts=allowed_redir,
            probe_offset=probe_off,
            expected_bytes=int(torrent["length"]),
        )
        kind = probe.get("kind")
        if kind == "permanent_block":
            return {
                "state": STATE_BLOCKED,
                "recoverable": False,
                "blocker_kind": "remote_identity_or_auth",
                "error": str(probe.get("reason") or combined_err or f"Downloader failed rc={rc}"),
                "retry_after": None,
                "needs_recheck": False,
            }
        if kind == "network_down":
            return {
                "state": STATE_WAITING_FOR_NETWORK,
                "recoverable": True,
                "blocker_kind": None,
                "error": str(probe.get("reason") or "Network unavailable"),
                "retry_after": None,
                "needs_recheck": False,
            }
        if kind == "transient":
            return {
                "state": STATE_RETRYING,
                "recoverable": True,
                "blocker_kind": None,
                "error": str(probe.get("reason") or combined_err or f"Transient error rc={rc}"),
                "retry_after": probe.get("retry_after"),
                "needs_recheck": False,
            }

        # Endpoint reachable now -> transient failure/crash during transfer
        detail = combined_err or f"Downloader exited rc={rc}"
        return {
            "state": STATE_RETRYING,
            "recoverable": True,
            "blocker_kind": None,
            "error": detail[:300],
            "retry_after": retry_after,
            "needs_recheck": False,
        }

    def _terminate_subprocess(self, proc: subprocess.Popen, *, kill_tree: bool = False) -> None:
        if proc.poll() is not None:
            return
        with contextlib.suppress(OSError):
            proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=6.0)
        if proc.poll() is None and kill_tree and os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=10.0,
                    stdin=subprocess.DEVNULL,
                    creationflags=creationflags,
                )
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5.0)

    def _run_interruptible_command(
        self,
        cmd: list[str],
        *,
        torrent: dict,
        env: dict | None = None,
        timeout: float = 3600.0,
        log_path: Path | None = None,
        kill_tree: bool = False,
    ) -> tuple[str, int | None, str]:
        """Run a subprocess while polling user stop intent and heartbeating STATE_VERIFYING."""
        creationflags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        capture_path = log_path
        remove_capture = False
        if capture_path is None:
            capture_path = self.logs_dir / f".post_cmd_{os.getpid()}_{time.time_ns()}.log"
            remove_capture = True
        try:
            with capture_path.open("a" if log_path is not None else "w", encoding="utf-8") as flog:
                if log_path is not None:
                    flog.write(f"\n=== {Path(cmd[2]).name if len(cmd) > 2 else cmd[0]} start {utc_now_iso()} ===\n")
                    flog.flush()
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    env=env,
                    stdout=flog,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    creationflags=creationflags,
                )
                proc_ct = get_process_create_time(proc.pid)
                started_iso = utc_now_iso()
                deadline = self.now_mono_fn() + float(timeout)
                last_hb = 0.0
                while proc.poll() is None:
                    if self._is_user_stop_pending():
                        self._terminate_subprocess(proc, kill_tree=kill_tree)
                        return "stopped", proc.returncode, ""
                    now_mono = self.now_mono_fn()
                    if now_mono >= deadline:
                        self._terminate_subprocess(proc, kill_tree=kill_tree)
                        return "timeout", proc.returncode, f"Timed out after {timeout:.0f}s"
                    if (now_mono - last_hb) >= min(self.poll_seconds, 15.0):
                        last_hb = now_mono
                        self._persist_state(
                            status=STATE_VERIFYING,
                            torrent=torrent,
                            downloader_pid=proc.pid,
                            downloader_create_time=proc_ct,
                            downloader_started_at=started_iso,
                            downloader_mode="post_download",
                        )
                    self.sleep_fn(min(1.0, self.poll_seconds))
                rc = proc.returncode
            out_txt = ""
            if remove_capture and capture_path.is_file():
                out_txt = capture_path.read_text(encoding="utf-8", errors="replace").strip()[-400:]
            return ("ok" if rc == 0 else "failed"), rc, out_txt
        finally:
            if remove_capture:
                with contextlib.suppress(OSError):
                    capture_path.unlink(missing_ok=True)

    def run_post_download_pipeline(self, torrent: dict) -> bool:
        filename = torrent["name"]
        final_path = self.root / "completed" / filename
        if not final_path.is_file() or final_path.stat().st_size != int(torrent["length"]):
            raise RuntimeError(f"Completed archive missing or wrong size at {final_path}")

        if self._check_user_stop_intent(torrent) or self._shutdown_requested:
            self._log("info", "User stop or shutdown pending before post-download pipeline; staying USER_PAUSED")
            return False

        post = self.state.get("post_download") if isinstance(self.state.get("post_download"), dict) else {}
        post = dict(post)

        def _save_post():
            self.state["post_download"] = post
            self._persist_state(status=STATE_VERIFYING, torrent=torrent, refresh_task=True)

        def _handle_stop_during_post(step_key: str | None = None) -> bool:
            if not self._is_user_stop_pending():
                return False
            if step_key == "audit":
                post["audit_status"] = "paused"
            elif step_key == "inventory":
                post["inventory_status"] = "paused"
            post["last_error"] = None
            self.state["post_download"] = post
            if not self._check_user_stop_intent(torrent):
                self._persist_state(
                    status=STATE_VERIFYING,
                    torrent=torrent,
                    last_error=None,
                    refresh_task=True,
                )
            self._log("info", "Post-download pipeline paused cooperatively on user stop or shutdown")
            return True

        def _fail_post_block(blocker_kind: str, msg: str) -> bool:
            post["last_error"] = msg
            self.state["post_download"] = post
            self._disable_scheduler_on_permanent_block()
            self._persist_state(
                status=STATE_BLOCKED,
                torrent=torrent,
                blocker_kind=blocker_kind,
                blocker_reason=msg,
                blocker_recoverable=False,
                last_error=msg,
                refresh_task=True,
            )
            return False

        # 1. Verify promoted archive (exact size, MD5, SHA-256, safe tar structure, all 70,524 torrent pieces)
        if not post.get("download_verified"):
            self._log("info", "Post-download step 1/3: verifying completed archive and all torrent pieces")
            post["last_error"] = None
            _save_post()
            cmd_verify = [
                str(self.python_exe),
                "-B",
                str(REPO_ROOT / "scripts" / "download_torrent.py"),
                "verify",
                "--root",
                str(self.root),
                "--plan",
                str(self.plan_path),
                "--torrent",
                str(self.torrent_path),
                "--expected-info-hash",
                self.expected_info_hash,
            ]
            outcome, rc_v, out_v = self._run_interruptible_command(
                cmd_verify, torrent=torrent, timeout=3600.0
            )
            if outcome == "stopped":
                _handle_stop_during_post()
                return False
            if outcome != "ok":
                post["download_verified"] = False
                return _fail_post_block(
                    "post_download_verify_failed",
                    f"Archive verification failed (outcome={outcome}, rc={rc_v}): {out_v}",
                )
            manifest = _read_json_safe(self.manifest_path, {})
            post["download_verified"] = True
            post["verified_sha256"] = (manifest.get(filename) or {}).get("verified_sha256")
            _save_post()

        if _handle_stop_during_post():
            return False

        if self.skip_post_download:
            post["audit_status"] = post.get("audit_status", "skipped")
            post["inventory_status"] = post.get("inventory_status", "skipped")
            self.state["post_download"] = post
            self._persist_state(status=STATE_COMPLETE, torrent=torrent, last_error=None, refresh_task=True)
            return True

        # 2. Full dataset audit (without --audit-partial)
        if post.get("audit_status") != "complete":
            self._log("info", "Post-download step 2/3: running full audit_imagenet.py")
            if not self.validation_xml.is_file():
                post["audit_status"] = "failed"
                return _fail_post_block("missing_validation_xml", f"Missing validation XML archive: {self.validation_xml}")
            post["audit_status"] = "running"
            post["last_error"] = None
            _save_post()

            env = dict(os.environ)
            audit_deps = REPO_ROOT / ".cache" / "dataset-audit-deps"
            if audit_deps.is_dir():
                prev_pp = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = f"{audit_deps}{os.pathsep}{prev_pp}" if prev_pp else str(audit_deps)
            cmd_audit = [
                str(self.python_exe),
                "-B",
                "-u",
                str(REPO_ROOT / "scripts" / "audit_imagenet.py"),
                "--download-root",
                str(self.root),
                "--output",
                str(self.audit_output),
                "--workers",
                str(self.audit_workers),
                "--validation-xml",
                str(self.validation_xml),
            ]
            audit_log = self.logs_dir / "post_download_audit.log"
            outcome, rc_a, out_a = self._run_interruptible_command(
                cmd_audit, torrent=torrent, env=env, timeout=14400.0, log_path=audit_log, kill_tree=True
            )
            if outcome == "stopped":
                _handle_stop_during_post("audit")
                return False
            if outcome != "ok":
                post["audit_status"] = "failed"
                return _fail_post_block(
                    "audit_failed",
                    f"audit_imagenet.py failed (outcome={outcome}, rc={rc_a}, see {audit_log}) {out_a}",
                )

            summary_path = self.audit_output / "summary.json"
            summary = _read_json_safe(summary_path, {})
            audit_errors = validate_full_audit_summary(summary)
            if audit_errors:
                post["audit_status"] = "failed"
                return _fail_post_block(
                    "audit_validation_failed",
                    "Full audit validation failed: " + "; ".join(audit_errors),
                )
            post["audit_status"] = "complete"
            _save_post()

        if _handle_stop_during_post():
            return False

        # 3. Canonical external config (.cache/acquisition.yaml) + inventory_inputs.py --finalize (without approval receipt)
        if post.get("inventory_status") != "finalized":
            self._log("info", f"Post-download step 3/3: writing {self.external_config} and finalizing inventory")
            post["inventory_status"] = "running"
            post["last_error"] = None
            _save_post()
            try:
                build_canonical_external_config(
                    template_path=REPO_ROOT / "configs" / "production.yaml",
                    output_config_path=self.external_config,
                    root=self.root,
                    filename=filename,
                    validation_xml=self.validation_xml,
                    inventory_python=self.inventory_python_exe,
                )
            except Exception as exc:
                post["inventory_status"] = "failed"
                return _fail_post_block("external_config_failed", str(exc))

            if _handle_stop_during_post("inventory"):
                return False

            cmd_inv = [
                str(self.inventory_python_exe),
                "-B",
                str(REPO_ROOT / "scripts" / "inventory_inputs.py"),
                "--config",
                str(self.external_config),
                "--finalize",
            ]
            outcome, rc_inv, out_inv = self._run_interruptible_command(
                cmd_inv, torrent=torrent, timeout=3600.0
            )
            if outcome == "stopped":
                _handle_stop_during_post("inventory")
                return False
            if outcome != "ok":
                post["inventory_status"] = "failed"
                return _fail_post_block(
                    "inventory_finalize_failed",
                    f"inventory_inputs.py --finalize failed (outcome={outcome}, rc={rc_inv}): {out_inv}",
                )

            verified_path = self.root.parent / "inventory" / "verified.json"
            if not verified_path.is_file():
                post["inventory_status"] = "failed"
                return _fail_post_block(
                    "inventory_missing",
                    f"Expected finalized inventory missing: {verified_path}",
                )
            post["inventory_status"] = "finalized"
            post["verified_inventory_path"] = str(verified_path)

            durable_summary = self.root.parent / "inventory" / "post_download_completion.json"
            _save_json_atomic(
                durable_summary,
                {
                    "completed_at": utc_now_iso(),
                    "filename": filename,
                    "expected_bytes": int(torrent["length"]),
                    "verified_sha256": post.get("verified_sha256"),
                    "audit_summary_path": str(self.audit_output / "summary.json"),
                    "external_config_path": str(self.external_config),
                    "verified_inventory_path": str(verified_path),
                    "production_approval_generated": False,
                },
            )
            _save_post()

        if _handle_stop_during_post():
            return False

        self.state["post_download"] = post
        self._persist_state(
            status=STATE_COMPLETE,
            torrent=torrent,
            last_error=None,
            blocker_kind=None,
            blocker_reason=None,
            blocker_recoverable=None,
            next_retry_at=None,
            refresh_task=True,
        )
        self._log("info", "All post-download verification, full audit, and inventory finalization gates PASSED")
        return True

    def run_forever(self) -> int:
        lock_handle = None
        prev_handlers: list[tuple[int, object]] = []
        if threading.current_thread() is threading.main_thread():
            def _on_sig(_signum, _frame):
                self._shutdown_requested = True
            for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
                sig_obj = getattr(signal, sig_name, None)
                if sig_obj is not None:
                    with contextlib.suppress(ValueError, OSError):
                        prev_handlers.append((sig_obj, signal.signal(sig_obj, _on_sig)))
        try:
            startup_wait_cycles = 0
            while True:
                acc_ok, acc_msg = self._is_storage_accessible()
                if acc_ok:
                    break
                if self.max_cycles is not None and startup_wait_cycles >= self.max_cycles:
                    print(f"[ERROR] {acc_msg}; reached max_cycles={self.max_cycles}", file=sys.stderr, flush=True)
                    return 0
                startup_wait_cycles += 1
                print(f"[WARNING] {acc_msg}; rechecking in 60s without unsafe writes", file=sys.stderr, flush=True)
                self.state["status"] = STATE_BLOCKED
                self.state["blocker_kind"] = "drive_inaccessible"
                self.state["blocker_reason"] = acc_msg
                self.state["blocker_recoverable"] = True
                self.state["last_error"] = acc_msg
                if self._shutdown_requested:
                    return 0
                wait_end = self.now_mono_fn() + 60.0
                while self.now_mono_fn() < wait_end and not self._shutdown_requested:
                    self.sleep_fn(min(1.0, max(0.05, wait_end - self.now_mono_fn())))
                if self._shutdown_requested:
                    return 0

            self.root.mkdir(parents=True, exist_ok=True)
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            self.logger = setup_logger(self.log_path)

            lock_handle = _acquire_nonblocking_lock(self.supervisor_lock_path)
            if lock_handle is None:
                self._log("info", "Another supervisor already owns supervisor.lock; exiting idempotently")
                return 0

            # Reload state after lock acquisition in case storage just became accessible
            reloaded = _read_json_safe(self.state_path, {})
            if isinstance(reloaded, dict) and reloaded:
                self.state = reloaded
                self.consecutive_failures = int(self.state.get("consecutive_failures", 0))
                self.supervisor_retry_count = int(self.state.get("supervisor_retry_count", 0))
                self.stall_restart_count = int(self.state.get("stall_restart_count", 0))
                self.piece_mismatch_streak = int(self.state.get("piece_mismatch_streak", 0))

            self._log("info", f"Supervisor started pid={self.pid} root={self.root}")

            # Validate config/torrent, waiting safely if drive disappears mid-startup
            while True:
                try:
                    torrent, entry, approved_urls = self._validate_config_and_torrent()
                    break
                except Exception as exc:
                    acc_ok, acc_msg = self._is_storage_accessible()
                    if not acc_ok:
                        print(f"[WARNING] {acc_msg}; rechecking in 60s", file=sys.stderr, flush=True)
                        if self._shutdown_requested:
                            return 0
                        wait_end = self.now_mono_fn() + 60.0
                        while self.now_mono_fn() < wait_end and not self._shutdown_requested:
                            self.sleep_fn(min(1.0, max(0.05, wait_end - self.now_mono_fn())))
                        continue
                    msg = str(exc) if isinstance(exc, download_torrent.Unsafe) else f"{type(exc).__name__}: {exc}"
                    self._log("error", f"Configuration validation blocked supervisor: {msg}")
                    self._disable_scheduler_on_permanent_block()
                    self._persist_state(
                        status=STATE_BLOCKED,
                        blocker_kind="invalid_configuration",
                        blocker_reason=msg,
                        blocker_recoverable=False,
                        last_error=msg,
                        refresh_task=True,
                    )
                    return 2

            filename = torrent["name"]
            tpart_path = self.root / "partial" / f"{filename}.torrent.part"
            tstate_path = self.root / "partial" / f"{filename}.torrent_state.json"

            # Check persistent stop intent before touching anything
            if self._check_user_stop_intent(torrent):
                self._log("info", "Persistent user stop marker active; exiting cleanly in USER_PAUSED state")
                return 0

            # Never auto-retry a persisted permanent blocker under Task Scheduler until explicit resume
            if (
                self.use_scheduler
                and self.state.get("status") == STATE_BLOCKED
                and self.state.get("blocker_kind") not in STORAGE_RECOVERABLE_BLOCKERS
                and self.state.get("blocker_recoverable") is False
            ):
                self._log(
                    "warning",
                    f"Permanent blocker still active ({self.state.get('blocker_kind')}: {self.state.get('blocker_reason')}); "
                    "waiting for researcher resolution and explicit resume",
                )
                self._disable_scheduler_on_permanent_block()
                self._persist_state(
                    status=STATE_BLOCKED,
                    torrent=torrent,
                    blocker_kind=self.state.get("blocker_kind"),
                    blocker_reason=self.state.get("blocker_reason"),
                    blocker_recoverable=False,
                    last_error=self.state.get("last_error"),
                    refresh_task=True,
                )
                return 0

            # Initialize speed tracker baseline and refresh task metadata on startup
            self.speed_tracker.reset(self.now_mono_fn(), self._current_verified_bytes(filename))

            cycles = 0
            while True:
                if self.max_cycles is not None and cycles >= self.max_cycles:
                    self._log("info", f"Reached max_cycles={self.max_cycles}; exiting")
                    return 0
                cycles += 1

                if self._shutdown_requested:
                    self._log("info", "Supervisor shutdown requested")
                    return 0
                if self._check_user_stop_intent(torrent):
                    self._log("info", "User stop marker detected; staying USER_PAUSED")
                    return 0

                is_complete, _m_entry = self._is_download_complete_on_disk(torrent)
                if is_complete:
                    self._log("info", "Training archive complete on disk; checking post-download pipeline")
                    ok = self.run_post_download_pipeline(torrent)
                    if self._check_user_stop_intent(torrent) or self._shutdown_requested:
                        return 0
                    return 0 if ok else 2

                # Check storage availability and capacity
                disk_ok, disk_kind, disk_msg = check_storage_ready(
                    self.root,
                    tpart_path,
                    int(torrent["length"]),
                    already_complete=False,
                    min_free_margin_bytes=self.min_free_margin_bytes,
                    disk_usage_fn=self.disk_usage_fn,
                )
                if not disk_ok:
                    if disk_kind == "drive_inaccessible":
                        print(f"[WARNING] {disk_msg}; rechecking in 60s without unsafe writes", file=sys.stderr, flush=True)
                        self.state["status"] = STATE_BLOCKED
                        self.state["blocker_kind"] = disk_kind
                        self.state["blocker_reason"] = disk_msg
                        self.state["blocker_recoverable"] = True
                        self.state["last_error"] = disk_msg
                        wait_end = self.now_mono_fn() + 60.0
                        while self.now_mono_fn() < wait_end and not self._shutdown_requested:
                            self.sleep_fn(min(1.0, max(0.05, wait_end - self.now_mono_fn())))
                        continue
                    self._log("error", disk_msg or "Storage unavailable")
                    self._persist_state(
                        status=STATE_BLOCKED,
                        torrent=torrent,
                        blocker_kind=disk_kind,
                        blocker_reason=disk_msg,
                        blocker_recoverable=True,
                        last_error=disk_msg,
                        refresh_task=True,
                    )
                    if self._sleep_interruptible(60.0):
                        continue
                    continue

                # Avoid colliding with an already-running external downloader
                if is_lock_held(self.writer_lock_path):
                    outcome = self._monitor_existing_writer(torrent)
                    if outcome == "user_paused":
                        return 0
                    if outcome == "shutdown":
                        return 0
                    continue

                # Consistency check for partial & checkpoint state
                tstate = _read_json_safe(tstate_path, {})
                manifest = _read_json_safe(self.manifest_path, {})
                m_entry = manifest.get(filename, {}) if isinstance(manifest, dict) else {}
                needs_recheck, fatal_msg = _inspect_partial_consistency(
                    torrent, tpart_path, tstate_path, tstate, m_entry
                )
                if fatal_msg:
                    self._log("error", fatal_msg)
                    self._disable_scheduler_on_permanent_block()
                    self._persist_state(
                        status=STATE_BLOCKED,
                        torrent=torrent,
                        blocker_kind="missing_partial",
                        blocker_reason=fatal_msg,
                        blocker_recoverable=False,
                        last_error=fatal_msg,
                        refresh_task=True,
                    )
                    return 2

                if self.force_recheck or needs_recheck:
                    self.force_recheck = False
                    ok_recheck = self._run_recheck(torrent)
                    if self._shutdown_requested:
                        return 0
                    if self._check_user_stop_intent(torrent):
                        return 0
                    if not ok_recheck:
                        self.consecutive_failures += 1
                        self.supervisor_retry_count += 1
                        delay = compute_retry_delay(
                            self.consecutive_failures,
                            jitter_fraction=self.jitter_fraction,
                        )
                        next_iso = (
                            datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=delay)
                        ).isoformat()
                        self._log("warning", f"download_torrent.py recheck failed; retrying in {delay:.1f}s")
                        self._persist_state(
                            status=STATE_RETRYING,
                            torrent=torrent,
                            last_error="download_torrent.py recheck failed",
                            next_retry_at=next_iso,
                            refresh_task=True,
                        )
                        self._sleep_interruptible(delay)
                        continue

                # Clear stale stall stop marker only if we own it (not user stop)
                if self.downloader_stop_path.exists() and self.state.get("stall_stop_active") and not self.stop_marker_path.exists():
                    with contextlib.suppress(OSError):
                        self.downloader_stop_path.unlink(missing_ok=True)
                    self._persist_state(status=STATE_RETRYING, torrent=torrent, stall_stop_active=False)

                # If waiting for network recovery, probe before spawning downloader process
                if self.state.get("status") == STATE_WAITING_FOR_NETWORK:
                    allowed_redir = entry.get("allowed_webseed_redirect_hosts") or entry.get("allowed_webseed_hosts")
                    probe_off = min(self._current_verified_bytes(filename), max(0, int(torrent["length"]) - 1))
                    probe = self.probe_fn(
                        approved_urls[0],
                        allowed_redirect_hosts=allowed_redir,
                        probe_offset=probe_off,
                        expected_bytes=int(torrent["length"]),
                    )
                    if probe.get("kind") == "network_down":
                        self.consecutive_failures += 1
                        delay = compute_retry_delay(
                            self.consecutive_failures,
                            jitter_fraction=self.jitter_fraction,
                        )
                        next_iso = (
                            datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=delay)
                        ).isoformat()
                        self._log("info", f"Network still unavailable ({probe.get('reason')}); rechecking in {delay:.1f}s")
                        self._persist_state(
                            status=STATE_WAITING_FOR_NETWORK,
                            torrent=torrent,
                            last_error=str(probe.get("reason") or "Network unavailable"),
                            next_retry_at=next_iso,
                            refresh_task=True,
                        )
                        self._sleep_interruptible(delay)
                        continue
                    if probe.get("kind") == "transient":
                        self.consecutive_failures += 1
                        delay = compute_retry_delay(
                            self.consecutive_failures,
                            retry_after_seconds=probe.get("retry_after"),
                            jitter_fraction=self.jitter_fraction,
                        )
                        next_iso = (
                            datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=delay)
                        ).isoformat()
                        self._log("info", f"Endpoint still returning transient error ({probe.get('reason')}); retrying in {delay:.1f}s")
                        self._persist_state(
                            status=STATE_RETRYING,
                            torrent=torrent,
                            last_error=str(probe.get("reason") or "Transient endpoint error"),
                            next_retry_at=next_iso,
                            refresh_task=True,
                        )
                        self._sleep_interruptible(delay)
                        continue
                    if probe.get("kind") == "permanent_block":
                        err_msg = str(probe.get("reason") or "Permanent block detected on recovery probe")
                        self._log("error", f"Permanent blocker detected after network recovery: {err_msg}")
                        self._disable_scheduler_on_permanent_block()
                        self._persist_state(
                            status=STATE_BLOCKED,
                            torrent=torrent,
                            blocker_kind="remote_identity_or_auth",
                            blocker_reason=err_msg,
                            blocker_recoverable=False,
                            last_error=err_msg,
                            refresh_task=True,
                        )
                        return 2

                # Launch download_torrent.py start
                prune_child_logs(self.logs_dir)
                tag = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                out_log = self.logs_dir / f"train_supervisor_{tag}.out.log"
                err_log = self.logs_dir / f"train_supervisor_{tag}.err.log"
                cmd = [
                    str(self.python_exe),
                    "-B",
                    "-u",
                    str(REPO_ROOT / "scripts" / "download_torrent.py"),
                    "start",
                    "--root",
                    str(self.root),
                    "--plan",
                    str(self.plan_path),
                    "--torrent",
                    str(self.torrent_path),
                    "--expected-info-hash",
                    self.expected_info_hash,
                    "--retries",
                    str(self.downloader_retries),
                    "--batch-pieces",
                    str(self.batch_pieces),
                    "--approved",
                ]
                attempt_start_pieces = self._current_verified_pieces(filename)
                last_seen_pieces = attempt_start_pieces
                last_progress_mono = self.now_mono_fn()
                last_progress_iso = utc_now_iso()
                attempt_start_iso = utc_now_iso()
                stalled_triggered = False

                self._log(
                    "info",
                    f"Launching downloader start verified_pieces={attempt_start_pieces}/{torrent['total_pieces']} "
                    f"out={out_log.name} err={err_log.name}",
                )
                creationflags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
                with out_log.open("w", encoding="utf-8") as fout, err_log.open("w", encoding="utf-8") as ferr:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(REPO_ROOT),
                        stdout=fout,
                        stderr=ferr,
                        stdin=subprocess.DEVNULL,
                        creationflags=creationflags,
                    )
                    proc_ct = get_process_create_time(proc.pid)
                    first_loop = True
                    while proc.poll() is None:
                        user_stop_only = self.stop_marker_path.exists() or (
                            self.downloader_stop_path.exists() and not self.state.get("stall_stop_active")
                        )
                        if user_stop_only:
                            if self.downloader_stop_path.exists() and not self.stop_marker_path.exists():
                                _save_json_atomic(
                                    self.stop_marker_path,
                                    {"stopped_at": utc_now_iso(), "reason": "external_downloader_stop_sentinel"},
                                )
                                if self.use_scheduler:
                                    set_scheduled_task_enabled(self.task_name, False)
                            self._stop_owned_process_safely(proc, proc_ct, torrent, for_stall=False)
                            self._persist_state(
                                status=STATE_USER_PAUSED,
                                torrent=torrent,
                                last_error=None,
                                refresh_task=True,
                            )
                            return 0
                        if self._shutdown_requested:
                            self._stop_owned_process_safely(
                                proc,
                                proc_ct,
                                torrent,
                                for_stall=False,
                                internal_reason="Supervisor shutdown requested; download paused for recovery",
                            )
                            self._check_user_stop_intent(torrent)
                            return 0

                        cur_pieces = self._current_verified_pieces(filename)
                        now_mono = self.now_mono_fn()
                        if cur_pieces > last_seen_pieces:
                            last_seen_pieces = cur_pieces
                            last_progress_mono = now_mono
                            last_progress_iso = utc_now_iso()
                            if self.consecutive_failures != 0 or self.piece_mismatch_streak != 0:
                                self.consecutive_failures = 0
                                self.piece_mismatch_streak = 0

                        tstate_now = _read_json_safe(tstate_path, {})
                        phase = tstate_now.get("status")
                        is_verifying = phase == "verifying" or cur_pieces >= int(torrent["total_pieces"])
                        if is_verifying:
                            # Healthy archive checksum verification must not be restarted for unchanged bytes
                            last_progress_mono = now_mono
                            cur_status = STATE_VERIFYING
                        elif phase == "retry":
                            cur_status = STATE_RETRYING
                        else:
                            cur_status = STATE_DOWNLOADING

                        self._persist_state(
                            status=cur_status,
                            torrent=torrent,
                            downloader_pid=proc.pid,
                            downloader_create_time=proc_ct,
                            downloader_started_at=attempt_start_iso,
                            downloader_mode="start",
                            last_error=tstate_now.get("last_error"),
                            last_progress_at=last_progress_iso,
                            downloader_out_log=out_log,
                            downloader_err_log=err_log,
                            refresh_task=first_loop,
                        )
                        first_loop = False

                        if not is_verifying and (now_mono - last_progress_mono) >= self.stall_seconds:
                            self._log(
                                "warning",
                                f"Confirmed transfer stall after {now_mono - last_progress_mono:.1f}s without verified piece progress "
                                f"(pid={proc.pid}, pieces={cur_pieces}/{torrent['total_pieces']}, phase={phase})",
                            )
                            stalled_triggered = True
                            self.stall_restart_count += 1
                            self._stop_owned_process_safely(proc, proc_ct, torrent, for_stall=True)
                            break

                        # Sleep poll interval in 1s chunks so user STOP responds immediately
                        poll_end = now_mono + self.poll_seconds
                        while proc.poll() is None and self.now_mono_fn() < poll_end:
                            if self._shutdown_requested or self.stop_marker_path.exists():
                                break
                            if self.downloader_stop_path.exists() and not self.state.get("stall_stop_active"):
                                break
                            self.sleep_fn(min(1.0, max(0.05, poll_end - self.now_mono_fn())))
                    rc = proc.returncode

                end_pieces = self._current_verified_pieces(filename)
                if end_pieces > attempt_start_pieces:
                    self.consecutive_failures = 0
                    self.piece_mismatch_streak = 0
                    last_progress_iso = utc_now_iso()

                if self._check_user_stop_intent(torrent):
                    self._log("info", "Paused cooperatively on user stop request")
                    return 0

                is_complete, _ = self._is_download_complete_on_disk(torrent)
                if is_complete:
                    self._log("info", "Downloader completed and promoted archive; starting post-download verification")
                    ok = self.run_post_download_pipeline(torrent)
                    if self._check_user_stop_intent(torrent) or self._shutdown_requested:
                        return 0
                    return 0 if ok else 2

                # Zero exit code without completion & without user stop is NOT treated as success
                if stalled_triggered:
                    self.consecutive_failures += 1
                    self.supervisor_retry_count += 1
                    delay = compute_retry_delay(
                        self.consecutive_failures,
                        jitter_fraction=self.jitter_fraction,
                    )
                    next_iso = (
                        datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=delay)
                    ).isoformat()
                    self._persist_state(
                        status=STATE_RETRYING,
                        torrent=torrent,
                        last_error=f"Stalled transfer recovered; restarting in {delay:.1f}s",
                        next_retry_at=next_iso,
                        last_progress_at=last_progress_iso,
                        downloader_out_log=out_log,
                        downloader_err_log=err_log,
                        refresh_task=True,
                    )
                    self._sleep_interruptible(delay)
                    continue

                diag = parse_child_diagnostics(err_log)
                cls = self._classify_failure(
                    torrent=torrent,
                    entry=entry,
                    approved_urls=approved_urls,
                    diag=diag,
                    rc=rc,
                )
                if cls["state"] == STATE_BLOCKED and not cls["recoverable"]:
                    self._log("error", f"Permanent blocker detected: {cls['error']}")
                    self._disable_scheduler_on_permanent_block()
                    self._persist_state(
                        status=STATE_BLOCKED,
                        torrent=torrent,
                        blocker_kind=cls["blocker_kind"],
                        blocker_reason=cls["error"],
                        blocker_recoverable=False,
                        last_error=cls["error"],
                        next_retry_at=None,
                        last_progress_at=last_progress_iso,
                        downloader_out_log=out_log,
                        downloader_err_log=err_log,
                        refresh_task=True,
                    )
                    return 2

                if cls["state"] == STATE_BLOCKED and cls["recoverable"]:
                    if cls["blocker_kind"] == "drive_inaccessible":
                        print(f"[WARNING] {cls['error']}; rechecking in 60s without unsafe writes", file=sys.stderr, flush=True)
                        self.state["status"] = STATE_BLOCKED
                        self.state["blocker_kind"] = cls["blocker_kind"]
                        self.state["blocker_reason"] = cls["error"]
                        self.state["blocker_recoverable"] = True
                        self.state["last_error"] = cls["error"]
                        wait_end = self.now_mono_fn() + 60.0
                        while self.now_mono_fn() < wait_end and not self._shutdown_requested:
                            self.sleep_fn(min(1.0, max(0.05, wait_end - self.now_mono_fn())))
                        continue
                    self._log("warning", f"Temporary storage blocker: {cls['error']}; rechecking in 60s")
                    next_iso = (
                        datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=60)
                    ).isoformat()
                    self._persist_state(
                        status=STATE_BLOCKED,
                        torrent=torrent,
                        blocker_kind=cls["blocker_kind"],
                        blocker_reason=cls["error"],
                        blocker_recoverable=True,
                        last_error=cls["error"],
                        next_retry_at=next_iso,
                        last_progress_at=last_progress_iso,
                        downloader_out_log=out_log,
                        downloader_err_log=err_log,
                        refresh_task=True,
                    )
                    self._sleep_interruptible(60.0)
                    continue

                if cls.get("needs_recheck"):
                    self.force_recheck = True

                self.consecutive_failures += 1
                self.supervisor_retry_count += 1
                delay = compute_retry_delay(
                    self.consecutive_failures,
                    retry_after_seconds=cls.get("retry_after"),
                    jitter_fraction=self.jitter_fraction,
                )
                next_iso = (
                    datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=delay)
                ).isoformat()
                self._log(
                    "warning",
                    f"Recoverable failure ({cls['state']}): {cls['error']} | attempt_failures={self.consecutive_failures} "
                    f"total_supervisor_retries={self.supervisor_retry_count} retry_in={delay:.1f}s",
                )
                self._persist_state(
                    status=cls["state"],
                    torrent=torrent,
                    last_error=cls["error"],
                    blocker_kind=None,
                    blocker_reason=None,
                    blocker_recoverable=None,
                    next_retry_at=next_iso,
                    last_progress_at=last_progress_iso,
                    downloader_out_log=out_log,
                    downloader_err_log=err_log,
                    refresh_task=True,
                )
                self._sleep_interruptible(delay)
        finally:
            for sig_obj, old_h in prev_handlers:
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(sig_obj, old_h)
            _release_lock(lock_handle)
            close_logger(self.logger)
            self.logger = None


def collect_live_status(
    *,
    root: Path,
    plan: Path,
    torrent_path: Path,
    expected_info_hash: str,
    task_name: str,
    use_scheduler: bool = True,
) -> dict:
    root = download_imagenet.live_path(root)
    state_path = root / SUPERVISOR_STATE_NAME
    manifest_path = root / "download_manifest.json"
    stop_marker_path = root / SUPERVISOR_STOP_NAME
    downloader_stop_path = root / DOWNLOADER_STOP_NAME
    supervisor_lock_path = root / SUPERVISOR_LOCK_NAME
    writer_lock_path = root / "writer.lock"

    state = _read_json_safe(state_path, {})
    if not isinstance(state, dict):
        state = {}
    manifest = _read_json_safe(manifest_path, {})
    if not isinstance(manifest, dict):
        manifest = {}

    filename = state.get("filename") or DEFAULT_FILENAME
    expected_bytes = int(state.get("expected_bytes") or 147897477120)
    total_pieces = int(state.get("total_pieces") or 70524)
    piece_length = int(state.get("piece_length") or 2097152)

    if torrent_path.is_file():
        with contextlib.suppress(Exception):
            t_meta = download_torrent.parse_torrent(torrent_path)
            filename = t_meta["name"]
            expected_bytes = int(t_meta["length"])
            total_pieces = int(t_meta["total_pieces"])
            piece_length = int(t_meta["piece_length"])

    m_entry = manifest.get(filename, {}) if isinstance(manifest, dict) else {}
    tstate_path = root / "partial" / f"{filename}.torrent_state.json"
    tpart_path = root / "partial" / f"{filename}.torrent.part"
    final_path = root / "completed" / filename
    tstate = _read_json_safe(tstate_path, {})
    if not isinstance(tstate, dict):
        tstate = {}

    verified_pieces = int(tstate.get("verified_pieces", m_entry.get("verified_pieces", 0)) or 0)
    verified_bytes = int(tstate.get("current_bytes", m_entry.get("current_bytes", 0)) or 0)
    if final_path.is_file() and m_entry.get("status") == "complete" and final_path.stat().st_size == expected_bytes:
        verified_pieces = total_pieces
        verified_bytes = expected_bytes
    remaining_bytes = max(0, expected_bytes - verified_bytes)
    remaining_pieces = max(0, total_pieces - verified_pieces)
    pct = round(100.0 * verified_bytes / expected_bytes, 4) if expected_bytes > 0 else 0.0
    partial_file_bytes = tpart_path.stat().st_size if tpart_path.is_file() else 0

    sup_lock_held = is_lock_held(supervisor_lock_path)
    writer_lock_held = is_lock_held(writer_lock_path)

    sup_meta = state.get("supervisor") if isinstance(state.get("supervisor"), dict) else {}
    sup_pid = sup_meta.get("pid")
    sup_ct = sup_meta.get("create_time")
    sup_alive = bool(sup_lock_held and is_process_alive(sup_pid, sup_ct))
    if sup_lock_held and not sup_alive:
        found_sups = discover_matching_python_processes("download_supervisor.py", root)
        if found_sups:
            sup_pid = found_sups[0]["pid"]
            sup_ct = found_sups[0]["create_time"]
            sup_alive = True

    dl_meta = state.get("downloader") if isinstance(state.get("downloader"), dict) else {}
    dl_pid = dl_meta.get("pid")
    dl_ct = dl_meta.get("create_time")
    dl_mode = dl_meta.get("command_mode")
    dl_alive = bool(writer_lock_held and is_process_alive(dl_pid, dl_ct))
    if writer_lock_held and not dl_alive:
        found_dls = discover_matching_python_processes("download_torrent.py", root)
        if found_dls:
            dl_pid = found_dls[0]["pid"]
            dl_ct = found_dls[0]["create_time"]
            dl_alive = True
            found_cmd = str(found_dls[0].get("command_line") or "").lower()
            if " recheck " in f" {found_cmd} ":
                dl_mode = "recheck"
            elif " start " in f" {found_cmd} ":
                dl_mode = "start"
            else:
                dl_mode = "external"

    sched_info = query_scheduled_task(task_name) if use_scheduler else {
        "name": task_name,
        "registered": False,
        "state": None,
        "enabled": None,
        "last_run_time": None,
        "next_run_time": None,
        "last_task_result": None,
    }

    raw_sup_status = state.get("status")
    post = state.get("post_download") if isinstance(state.get("post_download"), dict) else {}
    stop_requested = stop_marker_path.exists()
    external_stop = downloader_stop_path.exists() and not bool(state.get("stall_stop_active"))

    # Never report DOWNLOADING when no downloader exists
    if stop_requested or external_stop:
        effective_status = STATE_USER_PAUSED
    elif final_path.is_file() and m_entry.get("status") == "complete" and final_path.stat().st_size == expected_bytes:
        if raw_sup_status == STATE_COMPLETE or (
            post.get("download_verified")
            and post.get("audit_status") in ("complete", "skipped")
            and post.get("inventory_status") in ("finalized", "skipped")
        ):
            effective_status = STATE_COMPLETE
        elif raw_sup_status == STATE_BLOCKED:
            effective_status = STATE_BLOCKED
        else:
            effective_status = STATE_VERIFYING if sup_alive else STATE_RETRYING
    elif raw_sup_status == STATE_BLOCKED:
        effective_status = STATE_BLOCKED
    elif dl_alive or writer_lock_held:
        dl_phase = tstate.get("status") or m_entry.get("status")
        if dl_phase == "verifying":
            effective_status = STATE_VERIFYING
        elif dl_mode == "recheck":
            effective_status = STATE_RECHECKING
        elif dl_phase == "retry":
            effective_status = STATE_RETRYING
        else:
            effective_status = STATE_DOWNLOADING
    elif sup_alive and raw_sup_status in (STATE_WAITING_FOR_NETWORK, STATE_RETRYING, STATE_RECHECKING, STATE_VERIFYING):
        effective_status = raw_sup_status
    elif sup_alive:
        effective_status = STATE_RETRYING
    else:
        effective_status = STATE_RETRYING

    return {
        "filename": filename,
        "expected_bytes": expected_bytes,
        "verified_bytes": verified_bytes,
        "remaining_bytes": remaining_bytes,
        "percent_complete": pct,
        "verified_pieces": verified_pieces,
        "total_pieces": total_pieces,
        "remaining_pieces": remaining_pieces,
        "piece_length": piece_length,
        "partial_file_bytes": partial_file_bytes,
        "status": effective_status,
        "persisted_supervisor_status": raw_sup_status,
        "downloader_phase": tstate.get("status") or m_entry.get("status") or "none",
        "current_speed_bps": state.get("current_speed_bps") if dl_alive else None,
        "rolling_avg_speed_bps": state.get("rolling_avg_speed_bps") if dl_alive else None,
        "eta_seconds": state.get("eta_seconds") if dl_alive else None,
        "retry_count": int(m_entry.get("retry_count", 0) or 0) + int(state.get("supervisor_retry_count", 0) or 0),
        "manifest_retry_count": int(m_entry.get("retry_count", 0) or 0),
        "supervisor_retry_count": int(state.get("supervisor_retry_count", 0) or 0),
        "stall_restart_count": int(state.get("stall_restart_count", 0) or 0),
        "last_checkpoint_at": tstate.get("updated") or m_entry.get("updated"),
        "last_progress_at": state.get("last_progress_at") or tstate.get("updated") or m_entry.get("updated"),
        "last_error": state.get("last_error") or tstate.get("last_error") or m_entry.get("last_error"),
        "blocker_kind": state.get("blocker_kind"),
        "blocker_reason": state.get("blocker_reason"),
        "next_retry_at": state.get("next_retry_at") if sup_alive else None,
        "writer_lock_held": writer_lock_held,
        "supervisor_lock_held": sup_lock_held,
        "stop_requested": stop_requested or external_stop,
        "downloader": {
            "pid": dl_pid if (dl_alive or writer_lock_held) else None,
            "create_time": dl_ct if (dl_alive or writer_lock_held) else None,
            "alive": dl_alive,
            "started_at": dl_meta.get("started_at") if dl_alive else None,
            "command_mode": dl_mode if dl_alive else None,
        },
        "supervisor": {
            "pid": sup_pid if sup_alive else None,
            "create_time": sup_ct if sup_alive else None,
            "alive": sup_alive,
            "started_at": sup_meta.get("started_at") if sup_alive else None,
            "heartbeat_at": sup_meta.get("heartbeat_at"),
        },
        "scheduled_task": sched_info,
        "post_download": post or {
            "download_verified": bool(final_path.is_file() and m_entry.get("status") == "complete"),
            "verified_sha256": m_entry.get("verified_sha256"),
            "audit_status": "not_started",
            "inventory_status": "not_started",
        },
        "paths": {
            "root": str(root),
            "plan": str(download_imagenet.live_path(plan)),
            "torrent": str(torrent_path.resolve()),
            "expected_info_hash": expected_info_hash,
            "supervisor_state": str(state_path),
            "supervisor_log": str(root / "logs" / SUPERVISOR_LOG_NAME),
            "stop_marker": str(stop_marker_path),
            **(state.get("paths") or {}),
        },
    }


def _fmt_bytes(n: int | float | None) -> str:
    if n is None:
        return "n/a"
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1000.0 or unit == "TB":
            return f"{val:,.2f} {unit}" if unit != "B" else f"{int(val):,} B"
        val /= 1000.0
    return f"{val:.2f} TB"


def _fmt_speed(bps: float | None) -> str:
    if bps is None:
        return "n/a"
    return f"{bps / (1024 * 1024):.2f} MiB/s ({_fmt_bytes(bps)}/s)"


def _fmt_duration(sec: int | None) -> str:
    if sec is None or sec < 0:
        return "n/a"
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_status_human(st: dict) -> str:
    sched = st.get("scheduled_task") or {}
    sup = st.get("supervisor") or {}
    dl = st.get("downloader") or {}
    post = st.get("post_download") or {}
    last_res = sched.get("last_task_result")
    last_res_str = str(last_res) if isinstance(last_res, int) and not isinstance(last_res, bool) else "n/a"
    lines = [
        f"Dataset Filename     : {st['filename']}",
        f"Status               : {st['status']} (downloader phase: {st['downloader_phase']})",
        f"Verified Progress    : {st['verified_bytes']:,} / {st['expected_bytes']:,} B ({st['percent_complete']:.2f}%)",
        f"Remaining Bytes      : {st['remaining_bytes']:,} B ({_fmt_bytes(st['remaining_bytes'])})",
        f"Verified Pieces      : {st['verified_pieces']:,} / {st['total_pieces']:,} (remaining: {st['remaining_pieces']:,})",
        f"Partial File Size    : {st['partial_file_bytes']:,} B",
        f"Current Speed        : {_fmt_speed(st.get('current_speed_bps'))}",
        f"Rolling Avg Speed    : {_fmt_speed(st.get('rolling_avg_speed_bps'))}",
        f"Estimated Remaining  : {_fmt_duration(st.get('eta_seconds'))}",
        f"Retry Count          : {st['retry_count']} (manifest={st['manifest_retry_count']}, supervisor={st['supervisor_retry_count']}, stalls={st['stall_restart_count']})",
        f"Last Checkpoint      : {st.get('last_checkpoint_at') or 'n/a'}",
        f"Last Error           : {st.get('last_error') or 'none'}",
        f"Next Retry At        : {st.get('next_retry_at') or 'n/a'}",
        f"Writer Lock Held     : {st['writer_lock_held']}",
        f"User Stop Requested  : {st['stop_requested']}",
        f"Supervisor Process   : alive={sup.get('alive')} pid={sup.get('pid')} lock={st['supervisor_lock_held']}",
        f"Downloader Process   : alive={dl.get('alive')} pid={dl.get('pid')} mode={dl.get('command_mode')}",
        f"Scheduled Task       : {sched.get('name')} registered={sched.get('registered')} state={sched.get('state')} enabled={sched.get('enabled')} last_result={last_res_str}",
        f"Post-Download        : verified={post.get('download_verified')} audit={post.get('audit_status')} inventory={post.get('inventory_status')}",
    ]
    if st.get("blocker_reason"):
        lines.append(f"Blocker Reason       : [{st.get('blocker_kind')}] {st['blocker_reason']}")
    return "\n".join(lines)


def _cmd_stop(args) -> int:
    root = download_imagenet.live_path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    stop_marker = root / SUPERVISOR_STOP_NAME
    dl_stop = root / DOWNLOADER_STOP_NAME

    _save_json_atomic(stop_marker, {"stopped_at": utc_now_iso(), "reason": "user_stop"})
    dl_stop.touch()

    if not args.no_scheduler:
        set_scheduled_task_enabled(args.task_name, False)

    # Wait cooperatively for downloader & supervisor to exit and release locks
    base_wait = float(args.stop_timeout)
    grace_wait = 12.0 if base_wait >= 30.0 else 0.0
    deadline = time.monotonic() + base_wait
    max_deadline = deadline + grace_wait
    while True:
        sup_held = is_lock_held(root / SUPERVISOR_LOCK_NAME)
        writer_held = is_lock_held(root / "writer.lock")
        if not sup_held and not writer_held:
            break
        now_m = time.monotonic()
        if now_m >= max_deadline or (now_m >= deadline and not sup_held):
            break
        time.sleep(0.5)

    st = collect_live_status(
        root=root,
        plan=args.plan,
        torrent_path=args.torrent,
        expected_info_hash=args.expected_info_hash,
        task_name=args.task_name,
        use_scheduler=not args.no_scheduler,
    )
    # Persist paused status if supervisor is stopped
    if not st["supervisor"]["alive"] and not st["downloader"]["alive"]:
        state_path = root / SUPERVISOR_STATE_NAME
        cur = _read_json_safe(state_path, {})
        if isinstance(cur, dict):
            cur["status"] = STATE_USER_PAUSED
            cur["stop_requested"] = True
            cur["stall_stop_active"] = False
            cur["writer_lock_held"] = st["writer_lock_held"]
            cur["scheduled_task"] = st["scheduled_task"]
            cur["last_error"] = None
            cur.setdefault("supervisor", {})["alive"] = False
            cur.setdefault("downloader", {})["alive"] = False
            _save_json_atomic(state_path, cur)
            st["status"] = STATE_USER_PAUSED

    if args.json:
        print(json.dumps(st, indent=2))
    else:
        print(format_status_human(st))
    return 0


def _cmd_resume(args) -> int:
    root = download_imagenet.live_path(args.root)
    stop_marker = root / SUPERVISOR_STOP_NAME
    dl_stop = root / DOWNLOADER_STOP_NAME
    stop_marker.unlink(missing_ok=True)
    dl_stop.unlink(missing_ok=True)

    state_path = root / SUPERVISOR_STATE_NAME
    cur_state = _read_json_safe(state_path, {})
    if isinstance(cur_state, dict) and cur_state:
        if cur_state.get("status") in (STATE_BLOCKED, STATE_USER_PAUSED):
            cur_state["status"] = STATE_RETRYING
        cur_state["stop_requested"] = False
        cur_state["stall_stop_active"] = False
        cur_state["blocker_kind"] = None
        cur_state["blocker_reason"] = None
        cur_state["blocker_recoverable"] = None
        cur_state["last_error"] = None
        cur_state["piece_mismatch_streak"] = 0
        cur_state["consecutive_failures"] = 0
        _save_json_atomic(state_path, cur_state)

    python_exe = resolve_python_exe(args.python)
    inv_python = resolve_inventory_python_exe(args.inventory_python, fallback=python_exe)
    sup = DownloadSupervisor(
        root=root,
        plan=args.plan,
        torrent=args.torrent,
        expected_info_hash=args.expected_info_hash,
        python_exe=python_exe,
        inventory_python_exe=inv_python,
        audit_output=args.audit_output,
        audit_workers=args.audit_workers,
        validation_xml=args.validation_xml,
        external_config=args.external_config,
        task_name=args.task_name,
        use_scheduler=not args.no_scheduler,
    )
    torrent, _entry, _urls = sup._validate_config_and_torrent()
    tstate_path = root / "partial" / f"{torrent['name']}.torrent_state.json"
    tpart_path = root / "partial" / f"{torrent['name']}.torrent.part"
    tstate = _read_json_safe(tstate_path, {})
    manifest = _read_json_safe(root / "download_manifest.json", {})
    m_entry = manifest.get(torrent["name"], {}) if isinstance(manifest, dict) else {}
    writer_held = is_lock_held(root / "writer.lock")
    needs_recheck, fatal_msg = _inspect_partial_consistency(
        torrent, tpart_path, tstate_path, tstate, m_entry, writer_held=writer_held
    )
    if fatal_msg:
        print(f"ERROR: {fatal_msg}", file=sys.stderr)
        return 2
    if (args.recheck or needs_recheck) and not is_lock_held(root / "writer.lock"):
        ok_recheck = sup._run_recheck(torrent)
        if not ok_recheck:
            if sup._check_user_stop_intent(torrent):
                st = collect_live_status(
                    root=root,
                    plan=args.plan,
                    torrent_path=args.torrent,
                    expected_info_hash=args.expected_info_hash,
                    task_name=args.task_name,
                    use_scheduler=not args.no_scheduler,
                )
                print(json.dumps(st, indent=2) if args.json else format_status_human(st))
                return 0
            print("ERROR: Recheck failed", file=sys.stderr)
            return 1

    if not args.no_scheduler:
        ok_en, msg_en = set_scheduled_task_enabled(args.task_name, True)
        if ok_en and not args.no_launch and not is_lock_held(root / SUPERVISOR_LOCK_NAME):
            ok_st, msg_st = start_scheduled_task(args.task_name)
            if not ok_st:
                print(f"WARNING: Unable to start scheduled task {args.task_name}: {msg_st}", file=sys.stderr)
            else:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if is_lock_held(root / SUPERVISOR_LOCK_NAME) and is_lock_held(root / "writer.lock"):
                        break
                    time.sleep(0.25)
        elif not ok_en and not args.no_launch:
            print(f"WARNING: Scheduled task {args.task_name} not enabled ({msg_en})", file=sys.stderr)

    st = collect_live_status(
        root=root,
        plan=args.plan,
        torrent_path=args.torrent,
        expected_info_hash=args.expected_info_hash,
        task_name=args.task_name,
        use_scheduler=not args.no_scheduler,
    )
    if args.json:
        print(json.dumps(st, indent=2))
    else:
        print(format_status_human(st))
    return 0


def _cmd_start(args) -> int:
    root = download_imagenet.live_path(args.root)
    stop_marker = root / SUPERVISOR_STOP_NAME
    dl_stop = root / DOWNLOADER_STOP_NAME
    if stop_marker.exists() or dl_stop.exists():
        print(
            "Download is explicitly paused by persistent user stop marker. Run 'resume' to clear stop intent and resume.",
            file=sys.stderr,
        )
        return 2

    cur_state = _read_json_safe(root / SUPERVISOR_STATE_NAME, {})
    if (
        isinstance(cur_state, dict)
        and cur_state.get("status") == STATE_BLOCKED
        and cur_state.get("blocker_kind") not in STORAGE_RECOVERABLE_BLOCKERS
        and cur_state.get("blocker_recoverable") is False
    ):
        print(
            f"Supervisor is BLOCKED ({cur_state.get('blocker_kind')}: {cur_state.get('blocker_reason')}). "
            "Resolve the issue and run 'resume'.",
            file=sys.stderr,
        )
        return 2

    if is_lock_held(root / SUPERVISOR_LOCK_NAME):
        st = collect_live_status(
            root=root,
            plan=args.plan,
            torrent_path=args.torrent,
            expected_info_hash=args.expected_info_hash,
            task_name=args.task_name,
            use_scheduler=not args.no_scheduler,
        )
        print(json.dumps(st, indent=2) if args.json else format_status_human(st))
        return 0

    if not args.no_scheduler:
        sched = query_scheduled_task(args.task_name)
        if not sched.get("registered"):
            print(
                f"Scheduled task {args.task_name} is not registered. Run scripts/install_download_supervisor.ps1 first.",
                file=sys.stderr,
            )
            return 2
        ok, msg = start_scheduled_task(args.task_name)
        if not ok:
            print(f"Failed to start scheduled task {args.task_name}: {msg}", file=sys.stderr)
            return 1
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if is_lock_held(root / SUPERVISOR_LOCK_NAME) and is_lock_held(root / "writer.lock"):
                break
            time.sleep(0.25)

    st = collect_live_status(
        root=root,
        plan=args.plan,
        torrent_path=args.torrent,
        expected_info_hash=args.expected_info_hash,
        task_name=args.task_name,
        use_scheduler=not args.no_scheduler,
    )
    print(json.dumps(st, indent=2) if args.json else format_status_human(st))
    return 0


def _cmd_verify(args) -> int:
    root = download_imagenet.live_path(args.root)
    python_exe = resolve_python_exe(args.python)
    inv_python = resolve_inventory_python_exe(args.inventory_python, fallback=python_exe)
    sup = DownloadSupervisor(
        root=root,
        plan=args.plan,
        torrent=args.torrent,
        expected_info_hash=args.expected_info_hash,
        python_exe=python_exe,
        inventory_python_exe=inv_python,
        audit_output=args.audit_output,
        audit_workers=args.audit_workers,
        validation_xml=args.validation_xml,
        external_config=args.external_config,
        task_name=args.task_name,
        use_scheduler=not args.no_scheduler,
    )
    torrent, _entry, approved_urls = sup._validate_config_and_torrent()
    tpart_path = root / "partial" / f"{torrent['name']}.torrent.part"
    tstate_path = root / "partial" / f"{torrent['name']}.torrent_state.json"
    tstate = _read_json_safe(tstate_path, {})
    manifest = _read_json_safe(root / "download_manifest.json", {})
    m_entry = manifest.get(torrent["name"], {}) if isinstance(manifest, dict) else {}
    is_complete, _ = sup._is_download_complete_on_disk(torrent)
    writer_held = is_lock_held(root / "writer.lock")
    if is_complete:
        needs_recheck, fatal_msg, in_flight_bytes = False, None, 0
    else:
        needs_recheck, fatal_msg, in_flight_bytes = _compute_partial_consistency(
            torrent, tpart_path, tstate_path, tstate, m_entry, writer_held=writer_held
        )
        # Re-read once on mismatch while writer is active to avoid false positives across a concurrent checkpoint/promotion
        if writer_held and (needs_recheck or fatal_msg is not None):
            is_complete, _ = sup._is_download_complete_on_disk(torrent)
            if is_complete:
                needs_recheck, fatal_msg, in_flight_bytes = False, None, 0
            else:
                writer_held = is_lock_held(root / "writer.lock")
                tstate = _read_json_safe(tstate_path, {})
                manifest = _read_json_safe(root / "download_manifest.json", {})
                m_entry = manifest.get(torrent["name"], {}) if isinstance(manifest, dict) else {}
                needs_recheck, fatal_msg, in_flight_bytes = _compute_partial_consistency(
                    torrent, tpart_path, tstate_path, tstate, m_entry, writer_held=writer_held
                )
    disk_ok, disk_kind, disk_msg = check_storage_ready(
        root,
        tpart_path,
        int(torrent["length"]),
        already_complete=is_complete,
        min_free_margin_bytes=args.min_free_margin_bytes,
    )
    sched = query_scheduled_task(args.task_name) if not args.no_scheduler else {"registered": False}

    report = {
        "config_valid": True,
        "filename": torrent["name"],
        "info_hash": torrent["info_hash"],
        "approved_webseed_count": len(approved_urls),
        "python_exe": str(python_exe),
        "inventory_python_exe": str(inv_python),
        "storage_ready": disk_ok,
        "storage_issue": None if disk_ok else {"kind": disk_kind, "message": disk_msg},
        "complete_on_disk": is_complete,
        "writer_lock_held": writer_held,
        "in_flight_uncheckpointed_bytes": in_flight_bytes,
        "checkpoint_consistent": (not needs_recheck and fatal_msg is None),
        "checkpoint_issue": fatal_msg or ("partial_needs_recheck" if needs_recheck else None),
        "scheduled_task": sched,
    }
    if is_complete:
        cmd_v = [
            str(python_exe),
            "-B",
            str(REPO_ROOT / "scripts" / "download_torrent.py"),
            "verify",
            "--root",
            str(root),
            "--plan",
            str(args.plan),
            "--torrent",
            str(args.torrent),
            "--expected-info-hash",
            args.expected_info_hash,
        ]
        res = subprocess.run(cmd_v, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=3600, stdin=subprocess.DEVNULL)
        report["completed_archive_verified"] = res.returncode == 0
        if res.returncode != 0:
            report["completed_archive_error"] = (res.stdout + "\n" + res.stderr).strip()
    print(json.dumps(report, indent=2))
    ok = (
        report["config_valid"]
        and report["storage_ready"]
        and (report["checkpoint_consistent"] or is_complete or (bool(getattr(args, "allow_recheck", False)) and fatal_msg is None))
        and (not is_complete or report.get("completed_archive_verified", False))
    )
    return 0 if ok else 1


def _cmd_logs(args) -> int:
    root = download_imagenet.live_path(args.root)
    logs_dir = root / "logs"
    sup_log = logs_dir / SUPERVISOR_LOG_NAME
    tail = max(1, int(args.tail))

    def _tail_file(path: Path, label: str):
        print(f"=== {label}: {path} ===")
        if not path.is_file():
            print("(not found)")
            return
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for ln in lines[-tail:]:
            print(ln)

    if args.which in ("supervisor", "all"):
        _tail_file(sup_log, "Supervisor Log")
    if args.which in ("downloader", "all"):
        err_logs = sorted(logs_dir.glob("train_supervisor_*.err.log"), key=lambda p: p.name)
        out_logs = sorted(logs_dir.glob("train_supervisor_*.out.log"), key=lambda p: p.name)
        if err_logs:
            _tail_file(err_logs[-1], "Latest Downloader Stderr")
        if out_logs:
            _tail_file(out_logs[-1], "Latest Downloader Stdout")
        if not err_logs and not out_logs:
            print("=== Downloader Logs ===\n(no supervisor-managed downloader logs yet)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["run", "start", "stop", "resume", "status", "verify", "logs", "post-check"],
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--torrent", type=Path, default=DEFAULT_TORRENT)
    parser.add_argument("--expected-info-hash", type=str, default=DEFAULT_INFO_HASH)
    parser.add_argument("--python", type=Path, default=None)
    parser.add_argument("--inventory-python", type=Path, default=None)
    parser.add_argument("--audit-output", type=Path, default=DEFAULT_AUDIT_OUTPUT)
    parser.add_argument("--audit-workers", type=int, default=10)
    parser.add_argument("--validation-xml", type=Path, default=DEFAULT_VALIDATION_XML)
    parser.add_argument("--external-config", type=Path, default=DEFAULT_EXTERNAL_CONFIG)
    parser.add_argument("--task-name", type=str, default=DEFAULT_TASK_NAME)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--stall-seconds", type=float, default=600.0)
    parser.add_argument("--stop-timeout", type=float, default=60.0)
    parser.add_argument("--downloader-retries", type=int, default=2)
    parser.add_argument("--batch-pieces", type=int, default=32)
    parser.add_argument("--min-free-margin-bytes", type=int, default=256 * 1024 * 1024)
    parser.add_argument("--recheck", action="store_true")
    parser.add_argument("--allow-recheck", action="store_true")
    parser.add_argument("--skip-post-download", action="store_true")
    parser.add_argument("--no-scheduler", action="store_true")
    parser.add_argument("--no-launch", action="store_true")
    parser.add_argument("--max-cycles", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--tail", type=int, default=60)
    parser.add_argument("--which", choices=["supervisor", "downloader", "all"], default="all")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    for key in ("root", "plan", "torrent", "python", "inventory_python", "audit_output", "validation_xml", "external_config"):
        if getattr(args, key) is not None:
            download_imagenet.live_path(getattr(args, key))
    if args.action == "status":
        st = collect_live_status(
            root=args.root,
            plan=args.plan,
            torrent_path=args.torrent,
            expected_info_hash=args.expected_info_hash,
            task_name=args.task_name,
            use_scheduler=not args.no_scheduler,
        )
        print(json.dumps(st, indent=2) if args.json else format_status_human(st))
        return 0
    if args.action == "stop":
        return _cmd_stop(args)
    if args.action == "resume":
        return _cmd_resume(args)
    if args.action == "start":
        return _cmd_start(args)
    if args.action == "verify":
        return _cmd_verify(args)
    if args.action == "logs":
        return _cmd_logs(args)

    python_exe = resolve_python_exe(args.python)
    inv_python = resolve_inventory_python_exe(args.inventory_python, fallback=python_exe)
    sup = DownloadSupervisor(
        root=args.root,
        plan=args.plan,
        torrent=args.torrent,
        expected_info_hash=args.expected_info_hash,
        python_exe=python_exe,
        inventory_python_exe=inv_python,
        audit_output=args.audit_output,
        audit_workers=args.audit_workers,
        validation_xml=args.validation_xml,
        external_config=args.external_config,
        task_name=args.task_name,
        poll_seconds=args.poll_seconds,
        stall_seconds=args.stall_seconds,
        stop_timeout=args.stop_timeout,
        downloader_retries=args.downloader_retries,
        batch_pieces=args.batch_pieces,
        min_free_margin_bytes=args.min_free_margin_bytes,
        force_recheck=args.recheck,
        skip_post_download=args.skip_post_download,
        use_scheduler=not args.no_scheduler,
        max_cycles=args.max_cycles,
    )
    if args.action == "post-check":
        sup.root.mkdir(parents=True, exist_ok=True)
        sup.logs_dir.mkdir(parents=True, exist_ok=True)
        sup.logger = setup_logger(sup.log_path)
        lock_handle = None
        try:
            lock_handle = _acquire_nonblocking_lock(sup.supervisor_lock_path)
            if lock_handle is None:
                sup._log("info", "Another supervisor owns supervisor.lock; skipping duplicate post-check")
                return 0
            torrent, _entry, _urls = sup._validate_config_and_torrent()
            if sup._check_user_stop_intent(torrent):
                return 0
            ok = sup.run_post_download_pipeline(torrent)
            if sup._check_user_stop_intent(torrent) or sup._shutdown_requested:
                return 0
            return 0 if ok else 2
        finally:
            _release_lock(lock_handle)
            close_logger(sup.logger)
            sup.logger = None
    return sup.run_forever()


if __name__ == "__main__":
    sys.exit(main())
