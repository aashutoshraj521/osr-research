"""Persistent, self-recovering build supervisor for OSR ImageNet-1K v1.3 (C0 + D_adapt) construction.

Wraps ``src/build.py --config configs/production.yaml`` independently of any AI session or
interactive terminal via Windows Task Scheduler (``OSR-ImageNet-Build-v13-C0-Supervisor``).
Enforces single-instance ``supervisor.lock``, adopts active ``writer.lock`` holders via
``Win32_Process`` + ``GetProcessTimes`` verification without ever auto-clearing locks,
handles cooperative ``STOP_EXIT_CODE = 75`` and transient OS-shutdown ``STOP`` cleanup,
monitors ``state.sqlite`` read-only via O(1)/bounded queries, distinguishes all 4 build
phases, applies bounded exponential retry/backoff (halting in ``FAILED`` after
``max_consecutive_failures``), and automates post-extraction verification and geometry
analysis upon completion.
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
import ctypes
from ctypes import wintypes
import datetime
import hashlib
from importlib import metadata
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import random
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from workspace import build_destination, check_config_paths, live_path
from completion import CONSTRUCTION_RECEIPT, SIGNATURE_KEYS, read_construction

DEFAULT_CONFIG = REPO_ROOT / "configs" / "production.yaml"
DEFAULT_ROOT = None
DEFAULT_ANALYSIS_OUTPUT = Path("C:/OSR-Training/analysis/builds")
DEFAULT_V12_ANALYSIS_DIR = Path("C:/OSR-Training/analysis/v1.2")
DEFAULT_AUDIT_SUMMARY = Path("C:/OSR-Training/acquisition/inventory/dataset-audit/summary.json")
DEFAULT_TASK_NAME = "OSR-ImageNet-Build-v13-C0-Supervisor"
DEFAULT_VENV_PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"

STOP_EXIT_CODE = 75
BACKOFF_STEPS_SECONDS = (15.0, 30.0, 60.0, 120.0, 300.0)
MIN_RESERVE_BYTES = 100 * 1024**3  # 100 GiB reserve after projected peak footprint

SUPERVISOR_LOCK_NAME = "supervisor.lock"
WRITER_LOCK_NAME = "writer.lock"
SUPERVISOR_STATE_NAME = "supervisor_state.json"
BUILD_PROGRESS_NAME = "build_progress.json"
PROGRESS_REPORT_NAME = "PROGRESS_REPORT.md"
SUPERVISOR_STOP_NAME = "SUPERVISOR_STOP"
BUILD_STOP_NAME = "STOP"
SUPERVISOR_LOG_NAME = "supervisor.log"
MAX_CHILD_LOG_PAIRS = 30

STATE_READINESS = "READINESS"
STATE_INGESTING = "INGESTING"
STATE_EXTRACTING = "EXTRACTING"
STATE_VERIFYING = "VERIFYING"
STATE_RETRYING = "RETRYING"
STATE_USER_PAUSED = "USER_PAUSED"
STATE_BLOCKED = "BLOCKED"
STATE_FAILED = "FAILED"
STATE_COMPLETE = "COMPLETE"

VALID_STATES = (
    STATE_READINESS,
    STATE_INGESTING,
    STATE_EXTRACTING,
    STATE_VERIFYING,
    STATE_RETRYING,
    STATE_USER_PAUSED,
    STATE_BLOCKED,
    STATE_FAILED,
    STATE_COMPLETE,
)

PHASE_READINESS = "readiness_verification"
PHASE_INGESTION = "original_image_ingestion"
PHASE_EXTRACTION = "foreground_extraction"
PHASE_FINAL_VERIFICATION = "final_dataset_verification"

VALID_PHASES = (
    PHASE_READINESS,
    PHASE_INGESTION,
    PHASE_EXTRACTION,
    PHASE_FINAL_VERIFICATION,
)

CANONICAL_TOTAL_INVENTORIED_SOURCES = 594_546
CANONICAL_EXPECTED_ELIGIBLE_SOURCES = 573_036
CANONICAL_EXPECTED_ELIGIBLE_INSTANCES = 672_578

EXPECTED_HQ_REVISION = "e696978d60352dc9a26b12631cd91781502c6546"
EXPECTED_SAM_NAME = "sam2.1_hq_hiera_large.pt"
EXPECTED_DINO_NAME = "vit_giant_patch14_dinov2.safetensors"
EXPECTED_SAM_HASHES = {
    EXPECTED_SAM_NAME: "03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05",
}
EXPECTED_WEIGHT_HASHES = {
    "sam2.1_hq_hiera_large.pt": "03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05",
    "vit_giant_patch14_dinov2.safetensors": "949077749c7a414f3443a007cf021d085bc11deb0b08959a6e32e170b1e8e359",
}
PROVENANCE_SIGNATURE_KEYS = SIGNATURE_KEYS

STORAGE_RECOVERABLE_BLOCKERS = {"drive_inaccessible", "insufficient_disk_space"}

PERMANENT_BLOCKER_MARKERS = (
    "Unsupported storage configuration",
    "Production runs require C0 + D_adapt",
    "Unsupported component_filtering_strategy",
    "Unsupported boundary_expansion_strategy",
    "C2 smoke proof rejected",
    "C0 requires",
    "Smoke proof weights mismatch",
    "Smoke proof methodology_sha256 mismatch",
    "Invalid schema path",
    "Master seed",
    "HQ source mismatch",
    "Smoke verification required before production",
    "Repeat smoke with current configuration",
    "Smoke regression required",
    "Input mismatch",
    "Devkit mismatch",
    "Run signature changed",
    "Unmanaged dataset at destination",
    "Unsafe destination",
    "Noncanonical validation archive",
    "Unexpected XML inventory",
    "Final inventory required",
    "Checkpoint SHA-256 mismatch",
    "Wrong SAM package",
    "sam2.1_hq_hiera_large.pt",
    "vit_giant_patch14_dinov2.safetensors",
)


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def resolve_python_exe(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return live_path(explicit)
    exe = Path(sys.executable)
    if (
        exe.name.lower() == "pythonw.exe"
        and exe.parent.name.lower() == "scripts"
        and exe.parent.parent.name.lower() == ".venv"
    ):
        sibling = exe.with_name("python.exe")
        if sibling.is_file():
            return sibling.resolve()
    if DEFAULT_VENV_PYTHON.is_file():
        return DEFAULT_VENV_PYTHON.resolve()
    return exe.resolve()


def _child_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    src_str = str(SRC_DIR)
    prev = env.get("PYTHONPATH", "")
    parts = [p for p in prev.split(os.pathsep) if p] if prev else []
    if src_str not in parts:
        parts.insert(0, src_str)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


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


def _save_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(content)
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


def _save_json_atomic(path: Path, value: object) -> None:
    _save_text_atomic(path, json.dumps(value, indent=2) + "\n")


def _load_yaml_safe(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _resolve_root_from_config(config_path: Path, explicit_root: Path | None = None) -> Path:
    cfg = _load_yaml_safe(live_path(config_path))
    check_config_paths(cfg)
    root = build_destination(cfg)
    if explicit_root is not None and live_path(explicit_root) != root:
        raise ValueError("Supervisor root must match the explicit YAML destination")
    return root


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


def _norm_resolved_path(path_str: str) -> str:
    p = Path(path_str)
    try:
        return os.path.normcase(str(live_path(p)))
    except (OSError, ValueError):
        return os.path.normcase(os.path.abspath(path_str))


def cmd_matches_script_and_config(
    cmd: str,
    script_name: str,
    config_path: Path,
    *,
    allow_smoke: bool = False,
) -> bool:
    tokens = _split_cmdline_tokens(cmd)
    if len(tokens) < 2:
        return False

    target_script = Path(script_name).name.lower()
    script_idx: int | None = None
    i = 1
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

    tail = tokens[script_idx + 1 :]
    if target_script == "build.py" and not allow_smoke and "--smoke" in tail:
        return False

    config_arg: str | None = None
    j = 0
    while j < len(tail):
        arg = tail[j]
        if arg == "--config" and j + 1 < len(tail):
            config_arg = tail[j + 1]
            break
        if arg.startswith("--config="):
            config_arg = arg.split("=", 1)[1]
            break
        j += 1

    target_cfg_norm = _norm_resolved_path(str(config_path))
    if config_arg is not None:
        if _norm_resolved_path(config_arg) == target_cfg_norm:
            return True
        if not Path(config_arg).is_absolute():
            if _norm_resolved_path(str(REPO_ROOT / config_arg)) == target_cfg_norm:
                return True
        return False

    if target_script == "build_supervisor.py":
        return target_cfg_norm == _norm_resolved_path(str(DEFAULT_CONFIG))
    if target_script == "build.py":
        return target_cfg_norm == _norm_resolved_path(str(REPO_ROOT / "configs" / "production.yaml"))
    return False


def discover_matching_python_processes(
    script_name: str,
    config_path: Path,
    *,
    require_action: str | None = None,
) -> list[dict]:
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
    self_pid = os.getpid()
    matches = []
    for row in rows:
        pid = int(row.get("ProcessId") or 0)
        if pid <= 0 or pid == self_pid:
            continue
        cmd = str(row.get("CommandLine") or "")
        if not cmd_matches_script_and_config(cmd, script_name, config_path):
            continue
        if require_action is not None:
            tokens = _split_cmdline_tokens(cmd)
            target_script = Path(script_name).name.lower()
            action_tok = None
            for idx, tok in enumerate(tokens[1:], start=1):
                if Path(tok).name.lower() == target_script and idx + 1 < len(tokens):
                    for nxt in tokens[idx + 1 :]:
                        if not nxt.startswith("-"):
                            action_tok = nxt
                            break
                    break
            if action_tok != require_action:
                continue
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


def terminate_verified_process(
    pid: int,
    expected_create_time: int | None,
    script_name: str,
    config_path: Path,
) -> bool:
    if not pid or pid <= 0 or expected_create_time is None:
        return False
    if not is_process_alive(pid, expected_create_time):
        return False
    matching = {p["pid"]: p for p in discover_matching_python_processes(script_name, config_path)}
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


def _expected_c0_methodology() -> tuple[dict, str]:
    methodology = {
        "schema_version": "1.3.0",
        "preprocessing_version": "1.3",
        "component_filtering_strategy": "C0",
        "boundary_expansion_strategy": "D_adapt",
        "segmentation_model": EXPECTED_SAM_NAME,
        "segmentation_checkpoint_sha256": EXPECTED_SAM_HASHES[EXPECTED_SAM_NAME],
        "feature_extractor_architecture": "none",
        "feature_extractor_checkpoint": "none",
        "similarity_threshold": None,
    }
    digest = hashlib.sha256(
        json.dumps(methodology, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")
    ).hexdigest()
    return methodology, digest


def _validate_c0_config(cfg: dict, root: Path) -> None:
    schema_version = str(cfg.get("schema_version"))
    preprocessing_version = str(cfg.get("preprocessing_version"))
    parquet_compression = str(cfg.get("parquet_compression"))
    smoke_dir_name = str(cfg.get("smoke_dir"))
    source_link_mode = str(cfg.get("source_link_mode"))
    filtering_strategy = str(cfg.get("component_filtering_strategy") or "")
    expansion_strategy = str(cfg.get("boundary_expansion_strategy") or "")
    active_tuple = (
        schema_version,
        preprocessing_version,
        parquet_compression,
        smoke_dir_name,
        source_link_mode,
        filtering_strategy,
        expansion_strategy,
    )
    expected_tuple = ("1.3.0", "1.3", "zstd", "smoke-v1.3-c0", "copy", "C0", "D_adapt")
    if active_tuple != expected_tuple:
        raise ValueError(
            f"Production runs require C0 + D_adapt {expected_tuple!r}; got {active_tuple!r}"
        )
    if (cfg.get("reproducibility") or {}).get("master_seed") != 42:
        raise ValueError("Master seed must be 42")
    if root.is_relative_to(REPO_ROOT):
        raise ValueError("Unsafe destination inside repository")


def _validate_c0_smoke_proof_and_regression(
    cfg: dict,
    config_path: Path,
    root: Path,
    *,
    python_exe: Path | None = None,
) -> list[str]:
    issues: list[str] = []
    smoke_dir_name = str(cfg.get("smoke_dir", "smoke-v1.3-c0"))
    if smoke_dir_name == "smoke-v1.3":
        issues.append("C2 smoke proof rejected: smoke_dir cannot be 'smoke-v1.3' for C0 builds")
        return issues

    smoke_root = root / smoke_dir_name
    proof_path = smoke_root / "passed.json"
    reg_path = smoke_root / "regression.json"
    _, expected_meth_sha = _expected_c0_methodology()

    proof: dict = {}
    if not proof_path.is_file():
        issues.append(f"Smoke verification required before production: missing {proof_path}")
    else:
        proof = _read_json_safe(proof_path, {})
        if not isinstance(proof, dict) or proof.get("smoke") is not True:
            issues.append(f"Invalid smoke proof: {proof_path}")
        else:
            proof_pv = proof.get("preprocessing_version")
            proof_strat = proof.get("component_filtering_strategy")
            proof_weights = proof.get("weights")
            proof_root_str = str(proof.get("root", "")).rstrip("/\\")
            if (
                proof_pv == "1.2"
                or proof_strat == "C2"
                or (isinstance(proof_weights, dict) and EXPECTED_DINO_NAME in proof_weights)
                or proof_root_str.endswith("smoke-v1.3")
            ):
                issues.append(
                    f"C2 smoke proof rejected under C0 production config: {proof_path} "
                    f"(preprocessing_version={proof_pv!r}, component_filtering_strategy={proof_strat!r})"
                )
            schema_raw = cfg.get("schema_path", "configs/METADATA_SCHEMA.json")
            schema_p = Path(schema_raw)
            if not schema_p.is_absolute():
                schema_p = REPO_ROOT / schema_p
            cur_source = {
                str(p.relative_to(REPO_ROOT)): _sha256_file(p)
                for p in sorted((REPO_ROOT / "src").glob("*.py"))
            }
            if proof.get("schema_version") != "1.3.0":
                issues.append(f"C0 requires schema_version=='1.3.0' in smoke proof, got {proof.get('schema_version')!r}")
            if proof_pv != "1.3":
                issues.append(f"C0 requires preprocessing_version=='1.3' in smoke proof, got {proof_pv!r}")
            if proof_strat != "C0":
                issues.append(f"C0 requires component_filtering_strategy=='C0' in smoke proof, got {proof_strat!r}")
            if proof.get("boundary_expansion_strategy") != "D_adapt":
                issues.append(
                    f"C0 requires boundary_expansion_strategy=='D_adapt' in smoke proof, "
                    f"got {proof.get('boundary_expansion_strategy')!r}"
                )
            if proof.get("feature_extractor_architecture") != "none" or proof.get("feature_extractor_checkpoint") != "none":
                issues.append("C0 requires feature_extractor_architecture=='none' and feature_extractor_checkpoint=='none'")
            if proof.get("similarity_threshold") is not None:
                issues.append("C0 requires similarity_threshold=None in smoke proof")
            if proof.get("methodology_sha256") != expected_meth_sha:
                issues.append("Smoke proof methodology_sha256 mismatch")
            if proof.get("source") != cur_source:
                issues.append("Smoke proof source hashes do not match current src/*.py")
            if not schema_p.is_file() or proof.get("schema_sha256") != _sha256_file(schema_p):
                issues.append("Smoke proof schema_sha256 mismatch")
            if proof.get("config_sha256") != _sha256_file(config_path):
                issues.append("Smoke proof config_sha256 mismatch")
            if proof.get("hq_revision") != EXPECTED_HQ_REVISION:
                issues.append("Smoke proof hq_revision mismatch")
            if proof_weights != EXPECTED_SAM_HASHES:
                issues.append("Smoke proof weights mismatch (expected SAM-only weights under C0)")
            if isinstance(proof.get("packages"), dict) and (
                python_exe is None or python_exe.resolve() == Path(sys.executable).resolve()
            ):
                cur_pkgs = {d.name: d.version for d in metadata.distributions() if d.name}
                if proof["packages"] != cur_pkgs:
                    issues.append("Smoke proof packages mismatch with current Python environment")

    if not reg_path.is_file():
        issues.append(f"Smoke regression required: missing {reg_path}")
    else:
        reg = _read_json_safe(reg_path, {})
        if not isinstance(reg, dict):
            issues.append(f"Invalid smoke regression report: {reg_path}")
        else:
            reg_strat = reg.get("component_filtering_strategy")
            reg_pv = reg.get("preprocessing_version")
            if reg_strat == "C2" or reg_pv == "1.2":
                issues.append(
                    f"C2 smoke proof rejected in regression report {reg_path} "
                    f"(component_filtering_strategy={reg_strat!r}, preprocessing_version={reg_pv!r})"
                )
            if reg_strat != "C0":
                issues.append(f"C0 requires component_filtering_strategy=='C0' in regression.json, got {reg_strat!r}")
            if reg_pv != "1.3":
                issues.append(f"C0 requires preprocessing_version=='1.3' in regression.json, got {reg_pv!r}")
            if reg.get("zero_dinov2") is not True:
                issues.append("C0 requires zero_dinov2==true in regression.json")
            if reg.get("matched") != 7:
                issues.append(f"Invalid smoke regression report (matched={reg.get('matched')})")
            if proof and reg.get("run_id") != proof.get("run_id"):
                issues.append(
                    f"Smoke regression run_id mismatch: {reg.get('run_id')!r} != {proof.get('run_id')!r}"
                )
    return issues


def _derive_expected_signature_and_run_id(
    cfg: dict,
    config_path: Path,
    root: Path,
) -> tuple[str | None, str | None]:
    """Derive production signature & run_id cleanly without importing torch."""
    smoke_dir_name = str(cfg.get("smoke_dir", "smoke-v1.3-c0"))
    smoke_root = root / smoke_dir_name
    proof = _read_json_safe(smoke_root / "passed.json", {})
    if not isinstance(proof, dict) or not proof:
        return None, None
    if not all(k in proof for k in PROVENANCE_SIGNATURE_KEYS):
        return None, None
    prov = {k: proof[k] for k in PROVENANCE_SIGNATURE_KEYS}
    prov["smoke"] = False
    prov["root"] = str(root)
    if config_path.is_file():
        with contextlib.suppress(OSError):
            prov["config_sha256"] = _sha256_file(config_path)
    schema_raw = cfg.get("schema_path")
    if schema_raw:
        sp = Path(schema_raw)
        if not sp.is_absolute():
            sp = REPO_ROOT / sp
        if sp.is_file():
            with contextlib.suppress(OSError):
                prov["schema_sha256"] = _sha256_file(sp)
    if cfg.get("verified_inventory"):
        vp = Path(cfg["verified_inventory"])
        if vp.is_file():
            with contextlib.suppress(OSError):
                prov["inventory_sha256"] = _sha256_file(vp)
    src_map = {}
    for p in sorted((REPO_ROOT / "src").glob("*.py")):
        src_map[str(p.relative_to(REPO_ROOT))] = _sha256_file(p)
    if src_map:
        prov["source"] = src_map
    sig = hashlib.sha256(json.dumps(prov, sort_keys=True).encode("utf8")).hexdigest()
    return sig, f"run_prod_{sig[:12]}"


def _load_expected_totals(cfg: dict, audit_summary_path: Path | None = None) -> dict[str, int]:
    total_inventoried = CANONICAL_TOTAL_INVENTORIED_SOURCES
    expected_elig_src = CANONICAL_EXPECTED_ELIGIBLE_SOURCES
    expected_elig_inst = CANONICAL_EXPECTED_ELIGIBLE_INSTANCES

    verified_path = Path(cfg["verified_inventory"]) if cfg.get("verified_inventory") else None
    verified = _read_json_safe(verified_path, {}) if verified_path is not None else {}
    if isinstance(verified, dict) and verified:
        tr_xml = verified.get("train_xml_count")
        va_xml = verified.get("validation_xml_count")
        if isinstance(tr_xml, int) and isinstance(va_xml, int) and (tr_xml + va_xml) > 0:
            total_inventoried = tr_xml + va_xml

    cand_audits = []
    if audit_summary_path is not None:
        cand_audits.append(Path(audit_summary_path))
    if verified_path is not None:
        cand_audits.append(verified_path.parent / "dataset-audit" / "summary.json")
    if DEFAULT_AUDIT_SUMMARY not in cand_audits:
        cand_audits.append(DEFAULT_AUDIT_SUMMARY)

    loaded_audit = False
    for ap in cand_audits:
        if ap.is_file():
            summary = _read_json_safe(ap, {})
            if isinstance(summary, dict) and isinstance(summary.get("splits"), dict):
                splits = summary["splits"]
                tr_ann = ((splits.get("train") or {}).get("annotations") or {}).get("counts") or {}
                va_ann = ((splits.get("validation") or {}).get("annotations") or {}).get("counts") or {}
                tr_src = tr_ann.get("policy_eligible_images")
                va_src = va_ann.get("policy_eligible_images")
                tr_box = tr_ann.get("policy_eligible_boxes")
                va_box = va_ann.get("policy_eligible_boxes")
                if all(isinstance(v, int) and v >= 0 for v in (tr_src, va_src, tr_box, va_box)) and (tr_src + va_src) > 0:
                    expected_elig_src = tr_src + va_src
                    expected_elig_inst = tr_box + va_box
                    loaded_audit = True
                    break

    if not loaded_audit and isinstance(verified, dict) and verified:
        # Custom test inventory fallback when full audit summary is not used
        if total_inventoried != CANONICAL_TOTAL_INVENTORIED_SOURCES:
            tr_c = verified.get("train_candidate_eligible_images")
            va_c = verified.get("val_candidate_eligible_images")
            tr_b = verified.get("train_candidate_valid_boxes")
            va_b = verified.get("val_candidate_valid_boxes")
            if isinstance(tr_c, int) and isinstance(va_c, int) and (tr_c + va_c) > 0:
                expected_elig_src = tr_c + va_c
            if isinstance(tr_b, int) and isinstance(va_b, int) and (tr_b + va_b) > 0:
                expected_elig_inst = tr_b + va_b

    return {
        "total_inventoried_sources": total_inventoried,
        "expected_eligible_sources": expected_elig_src,
        "expected_eligible_instances": expected_elig_inst,
    }


def _poll_sqlite_readonly(
    db_path: Path,
    *,
    last_inst_count_for_distinct: int | None = None,
    cached_distinct_sources: int = 0,
) -> dict:
    """Poll state.sqlite strictly read-only (?mode=ro) using O(1)/bounded queries only."""
    result: dict = {
        "exists": db_path.is_file(),
        "readable": False,
        "signature": None,
        "ingested_sources_total": 0,
        "extracted_instances_total": 0,
        "distinct_extracted_sources": 0,
        "sqlite_error_count": 0,
        "recent_errors": [],
        "latest_source_id": None,
        "latest_instance_id": None,
        "state_sqlite_bytes": 0,
        "duplicate_bands_active": False,
        "pairs_count": 0,
    }
    if not db_path.is_file():
        return result
    with contextlib.suppress(OSError):
        result["state_sqlite_bytes"] = int(db_path.stat().st_size)

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=1.0)
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        result["readable"] = True
        if "signature" in tables:
            sig_row = conn.execute("SELECT value FROM signature LIMIT 1").fetchone()
            if sig_row and sig_row[0]:
                result["signature"] = str(sig_row[0])
        if "sources" in tables:
            cnt = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            result["ingested_sources_total"] = int(cnt or 0)
            max_rid = conn.execute("SELECT MAX(rowid) FROM sources").fetchone()[0]
            if max_rid is not None:
                sid_row = conn.execute("SELECT id FROM sources WHERE rowid = ?", (max_rid,)).fetchone()
                if sid_row:
                    result["latest_source_id"] = str(sid_row[0])
        if "instances" in tables:
            icnt = int(conn.execute("SELECT COUNT(*) FROM instances").fetchone()[0] or 0)
            result["extracted_instances_total"] = icnt
            max_irid = conn.execute("SELECT MAX(rowid) FROM instances").fetchone()[0]
            if max_irid is not None:
                iid_row = conn.execute("SELECT id FROM instances WHERE rowid = ?", (max_irid,)).fetchone()
                if iid_row:
                    result["latest_instance_id"] = str(iid_row[0])
            if icnt == 0:
                result["distinct_extracted_sources"] = 0
            elif last_inst_count_for_distinct is not None and icnt == last_inst_count_for_distinct:
                result["distinct_extracted_sources"] = int(cached_distinct_sources)
            else:
                dcnt = int(conn.execute("SELECT COUNT(DISTINCT sid) FROM instances").fetchone()[0] or 0)
                result["distinct_extracted_sources"] = dcnt
        if "errors" in tables:
            ecnt = int(conn.execute("SELECT COUNT(*) FROM errors").fetchone()[0] or 0)
            result["sqlite_error_count"] = ecnt
            if ecnt > 0:
                rows = conn.execute("SELECT id, error FROM errors ORDER BY rowid DESC LIMIT 10").fetchall()
                result["recent_errors"] = [
                    {"id": str(r[0]), "error": str(r[1])[:500]} for r in rows
                ]
        result["duplicate_bands_active"] = "bands" in tables
        if "pairs" in tables:
            result["pairs_count"] = int(conn.execute("SELECT COUNT(*) FROM pairs").fetchone()[0] or 0)
    except (sqlite3.OperationalError, sqlite3.DatabaseError, OSError):
        pass
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()
    return result


def _tail_lines(path: Path | None, max_bytes: int = 32768) -> list[str]:
    if path is None or not path.is_file():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
            txt = f.read().decode("utf-8", errors="replace")
        return [ln.strip() for ln in txt.splitlines() if ln.strip()]
    except OSError:
        return []


def _parse_build_stdout_markers(out_log_path: Path | None) -> dict:
    lines = _tail_lines(out_log_path)
    info = {
        "inventory_count": None,
        "last_marker": None,
        "ingest_verify_count": None,
        "extract_verify_count": None,
        "inferred_seen": False,
        "audit_passed_seen": False,
    }
    for ln in lines:
        if ln.startswith("Inventory "):
            parts = ln.split()
            if len(parts) >= 2 and parts[1].isdigit():
                info["inventory_count"] = int(parts[1])
            info["last_marker"] = "Inventory"
        elif ln.startswith("IngestVerify "):
            parts = ln.split()
            if len(parts) >= 2 and parts[1].isdigit():
                info["ingest_verify_count"] = int(parts[1])
            info["last_marker"] = "IngestVerify"
        elif ln.startswith("Ingest "):
            info["last_marker"] = "Ingest"
        elif ln.startswith("ExtractVerify "):
            parts = ln.split()
            if len(parts) >= 2 and parts[1].isdigit():
                info["extract_verify_count"] = int(parts[1])
            info["last_marker"] = "ExtractVerify"
        elif " new " in ln and " reused " in ln and " objects/s" in ln:
            info["last_marker"] = "Extract"
        elif ln.startswith("Inferred "):
            info["inferred_seen"] = True
            info["last_marker"] = "Inferred"
        elif ln.startswith("# Production — checks passed"):
            info["audit_passed_seen"] = True
            info["last_marker"] = "AuditPassed"
    return info


def _has_active_part_files(root: Path) -> bool:
    for sub in ("ImageNet-BBox", "ImageNet-Instance-Foreground"):
        base = root / sub
        if not base.is_dir():
            continue
        for rel_dir in (
            "metadata",
            "annotations",
            "reports",
            "quality_control",
            "splits",
            "components/metadata",
        ):
            d = base / rel_dir
            if not d.is_dir():
                continue
            with contextlib.suppress(OSError):
                for entry in d.iterdir():
                    if entry.name.endswith(".part"):
                        return True
    return False


def _is_build_complete_on_disk(root: Path, expected_signature=None, *, deep=True) -> tuple[bool, dict]:
    if is_lock_held(root / WRITER_LOCK_NAME):
        return False, {}
    try:
        _, repro = read_construction(root, expected_signature, deep=deep)
    except (OSError, ValueError, KeyError, TypeError):
        return False, {}
    if repro.get("counts", {}).get("failed", 0) != 0 or is_lock_held(root / WRITER_LOCK_NAME):
        return False, {}
    return True, repro


def _verification_current(root, report_path, run_id):
    report = _read_json_safe(report_path, {})
    try:
        return (isinstance(report, dict) and report.get("passed") is True
                and report.get("smoke") is False and report.get("run_id") == run_id
                and report.get("status") == "PRODUCTION_COMPLETE_AND_VERIFIED"
                and report.get("integrity_checks", {}).get("mode") == "full"
                and report.get("construction_receipt_sha256") == _sha256_file(root / CONSTRUCTION_RECEIPT)
                and report.get("verifier_sha256") == _sha256_file(REPO_ROOT / "scripts/verify_constructed_datasets.py"))
    except OSError:
        return False


def _geometry_completion(root, analysis_output, run_id):
    return {
        "run_id": run_id,
        "construction_receipt_sha256": _sha256_file(root / CONSTRUCTION_RECEIPT),
        "verification_sha256": _sha256_file(analysis_output / "post_build_verification.json"),
        "geometry_sha256": _sha256_file(analysis_output / "geometry_analysis_summary.json"),
        "geometry_script_sha256": _sha256_file(REPO_ROOT / "scripts/analyze_geometry.py"),
    }


def _post_completion_current(root, analysis_output, run_id):
    if not _verification_current(root, analysis_output / "post_build_verification.json", run_id):
        return False
    try:
        return _read_json_safe(analysis_output / "post_build_complete.json", {}) == _geometry_completion(root, analysis_output, run_id)
    except OSError:
        return False


def _latest_child_logs(logs_dir: Path) -> tuple[Path | None, Path | None]:
    if not logs_dir.is_dir():
        return None, None
    out_logs = sorted(logs_dir.glob("build_supervisor_*.out.log"), key=lambda p: p.name)
    err_logs = sorted(logs_dir.glob("build_supervisor_*.err.log"), key=lambda p: p.name)
    return (out_logs[-1] if out_logs else None), (err_logs[-1] if err_logs else None)


def prune_child_logs(logs_dir: Path, keep: int = MAX_CHILD_LOG_PAIRS) -> None:
    if not logs_dir.is_dir():
        return
    out_logs = sorted(logs_dir.glob("build_supervisor_*.out.log"), key=lambda p: p.name, reverse=True)
    for old_out in out_logs[keep:]:
        err_pair = old_out.with_name(old_out.name[:-8] + ".err.log")
        with contextlib.suppress(OSError):
            old_out.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            err_pair.unlink(missing_ok=True)


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"osr.build_supervisor.{log_path}")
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


class BuildThroughputTracker:
    def __init__(self, rolling_window_seconds: float = 600.0):
        self.rolling_window_seconds = float(rolling_window_seconds)
        self.img_samples: deque[tuple[float, int]] = deque()
        self.inst_samples: deque[tuple[float, int]] = deque()

    def reset(self, now_mono: float, ingested_sources: int, extracted_instances: int) -> None:
        self.img_samples.clear()
        self.inst_samples.clear()
        self.img_samples.append((now_mono, int(ingested_sources)))
        self.inst_samples.append((now_mono, int(extracted_instances)))

    def record(
        self,
        now_mono: float,
        *,
        ingested_sources: int,
        extracted_instances: int,
        phase: str,
        active: bool,
    ) -> dict:
        s_cnt = int(ingested_sources)
        i_cnt = int(extracted_instances)

        if not self.img_samples or s_cnt < self.img_samples[-1][1]:
            self.img_samples.clear()
            self.img_samples.append((now_mono, s_cnt))
        elif s_cnt > self.img_samples[-1][1]:
            self.img_samples.append((now_mono, s_cnt))

        if not self.inst_samples or i_cnt < self.inst_samples[-1][1]:
            self.inst_samples.clear()
            self.inst_samples.append((now_mono, i_cnt))
        elif i_cnt > self.inst_samples[-1][1]:
            self.inst_samples.append((now_mono, i_cnt))

        cutoff = now_mono - self.rolling_window_seconds
        while len(self.img_samples) > 2 and self.img_samples[1][0] <= cutoff:
            self.img_samples.popleft()
        while len(self.inst_samples) > 2 and self.inst_samples[1][0] <= cutoff:
            self.inst_samples.popleft()

        images_per_hour: float | None = None
        if active and len(self.img_samples) >= 2:
            dt = self.img_samples[-1][0] - self.img_samples[0][0]
            ds = self.img_samples[-1][1] - self.img_samples[0][1]
            if dt > 0 and ds > 0:
                images_per_hour = round((ds / dt) * 3600.0, 2)

        instances_per_second: float | None = None
        if active and len(self.inst_samples) >= 2:
            dt_i = self.inst_samples[-1][0] - self.inst_samples[0][0]
            di = self.inst_samples[-1][1] - self.inst_samples[0][1]
            if dt_i > 0 and di > 0:
                instances_per_second = round(di / dt_i, 4)

        return {
            "images_per_hour": images_per_hour,
            "instances_per_second": instances_per_second,
            "rolling_window_seconds": self.rolling_window_seconds,
        }


def _fmt_duration(sec: int | float | None) -> str:
    if sec is None or sec < 0:
        return "n/a"
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def render_progress_markdown(progress: dict) -> str:
    sup = progress.get("supervisor") or {}
    bp = progress.get("build_process") or {}
    fe = progress.get("failures_and_errors") or {}
    tp = progress.get("throughput") or {}
    ckpt = progress.get("latest_checkpoint") or {}
    post = progress.get("post_extraction") or {}

    tot_inv = int(progress.get("total_inventoried_sources") or 0)
    ing_tot = int(progress.get("ingested_sources_total") or 0)
    exp_src = int(progress.get("expected_eligible_sources") or 0)
    dist_src = int(progress.get("distinct_extracted_sources") or 0)
    exp_inst = int(progress.get("expected_eligible_instances") or 0)
    ext_inst = int(progress.get("extracted_instances_total") or 0)

    ing_pct = min(100.0, round(100.0 * ing_tot / tot_inv, 2)) if tot_inv > 0 else 0.0
    src_pct = min(100.0, round(100.0 * dist_src / exp_src, 2)) if exp_src > 0 else 0.0
    inst_pct = min(100.0, round(100.0 * ext_inst / exp_inst, 2)) if exp_inst > 0 else 0.0

    lines = [
        f"# OSR v1.3 Build Progress — `{progress.get('status', 'UNKNOWN')}`",
        "",
        f"- **Run ID**: `{progress.get('run_id') or 'pending'}`",
        f"- **Phase**: `{progress.get('phase') or 'unknown'}`",
        f"- **Status**: `{progress.get('status') or 'unknown'}`",
        f"- **Updated At (UTC)**: `{progress.get('updated_at') or utc_now_iso()}`",
        "",
        "## Process Health",
        "",
        f"- **Supervisor**: `alive={sup.get('alive')}` | `pid={sup.get('pid')}` | `heartbeat={sup.get('heartbeat_at') or 'n/a'}`",
        f"- **Build Process**: `alive={bp.get('alive')}` | `pid={bp.get('pid')}` | `writer_lock_held={bp.get('writer_lock_held')}`",
        "",
        "## Construction Progress",
        "",
        "| Stage | Processed | Expected | Percent |",
        "| --- | ---: | ---: | ---: |",
        f"| Original Image Ingestion (`sources`) | {ing_tot:,} | {tot_inv:,} | {ing_pct:.2f}% |",
        f"| Foreground Extracted Sources (`distinct sid`) | {dist_src:,} | {exp_src:,} | {src_pct:.2f}% |",
        f"| Foreground Extracted Instances (`instances`) | {ext_inst:,} | {exp_inst:,} | {inst_pct:.2f}% |",
        "",
        "## Throughput & ETA",
        "",
        f"- **Ingestion Rate**: `{tp.get('images_per_hour') if tp.get('images_per_hour') is not None else 'n/a'}` images/hour",
        f"- **Extraction Rate**: `{tp.get('instances_per_second') if tp.get('instances_per_second') is not None else 'n/a'}` instances/second",
        f"- **Rolling Window**: `{tp.get('rolling_window_seconds', 600.0)}s`",
        f"- **Estimated Remaining**: `{_fmt_duration(progress.get('estimated_remaining_seconds'))}` (`eta_iso={progress.get('eta_iso') or 'n/a'}`)",
        "",
        "## Latest Checkpoint",
        "",
        f"- **Last Checkpoint At**: `{ckpt.get('last_checkpoint_at') or 'n/a'}`",
        f"- **Latest Source ID**: `{ckpt.get('latest_source_id') or 'n/a'}`",
        f"- **Latest Instance ID**: `{ckpt.get('latest_instance_id') or 'n/a'}`",
        f"- **SQLite Size**: `{int(ckpt.get('state_sqlite_bytes') or 0):,}` bytes",
        "",
        "## Failures & Retries",
        "",
        f"- **SQLite Errors**: `{fe.get('sqlite_error_count', 0)}`",
        f"- **Consecutive Failures**: `{fe.get('consecutive_failures', 0)}` | **Supervisor Retries**: `{fe.get('supervisor_retry_count', 0)}` | **Stall Restarts**: `{fe.get('stall_restart_count', 0)}`",
        f"- **Last Error**: `{fe.get('last_error') or 'none'}`",
    ]
    recent = fe.get("recent_errors") or []
    if recent:
        lines.append("- **Recent SQLite Errors**:")
        for item in recent[:5]:
            lines.append(f"  - `{item.get('id')}`: `{str(item.get('error', '')).splitlines()[0][:160]}`")
    lines.extend(
        [
            "",
            "## Post-Extraction Verification",
            "",
            f"- **Dataset Verification**: `{post.get('verify_status', 'not_started')}` (`{post.get('verify_output_json') or 'n/a'}`)",
            f"- **Geometry Analysis**: `{post.get('geometry_analysis_status', 'not_started')}` (`{post.get('geometry_output_dir') or 'n/a'}`)",
        ]
    )
    if progress.get("blocker_reason"):
        lines.extend(
            [
                "",
                "## Blocker",
                "",
                f"- **Kind**: `{progress.get('blocker_kind')}` (`recoverable={progress.get('blocker_recoverable')}`)",
                f"- **Reason**: `{progress.get('blocker_reason')}`",
            ]
        )
    return "\n".join(lines) + "\n"


def _infer_phase_and_exemption(
    *,
    sq: dict,
    totals: dict[str, int],
    markers: dict,
    root: Path,
    complete_on_disk: bool,
    status_hint: str | None = None,
) -> tuple[str, bool, str | None]:
    """Return (phase, stall_exempt, exempt_reason)."""
    if complete_on_disk or status_hint in (STATE_VERIFYING, STATE_COMPLETE):
        return PHASE_FINAL_VERIFICATION, True, "final_dataset_verification"
    if status_hint in (STATE_USER_PAUSED, STATE_BLOCKED, STATE_FAILED):
        # Preserve most accurate phase from disk
        if sq.get("extracted_instances_total", 0) > 0 or markers.get("inferred_seen"):
            return PHASE_EXTRACTION, True, status_hint
        if sq.get("exists"):
            return PHASE_INGESTION, True, status_hint
        return PHASE_READINESS, True, status_hint

    if not sq.get("exists") and status_hint == STATE_READINESS:
        return PHASE_READINESS, True, "readiness_verification"

    inst_tot = int(sq.get("extracted_instances_total") or 0)
    src_tot = int(sq.get("ingested_sources_total") or 0)
    inv_target = markers.get("inventory_count") or totals["total_inventoried_sources"]
    elig_inst_target = totals["expected_eligible_instances"]
    last_m = markers.get("last_marker")

    if inst_tot > 0 or last_m in ("ExtractVerify", "Extract", "Inferred", "AuditPassed") or markers.get("inferred_seen"):
        if markers.get("inferred_seen") or last_m in ("Inferred", "AuditPassed") or (elig_inst_target > 0 and inst_tot >= elig_inst_target) or _has_active_part_files(root):
            return PHASE_EXTRACTION, True, "review_audit_or_parquet"
        if last_m == "ExtractVerify":
            return PHASE_EXTRACTION, True, "ExtractVerify"
        return PHASE_EXTRACTION, False, None

    # Instances == 0 -> ingestion / duplicate_index / readiness
    if sq.get("exists") or last_m in ("Inventory", "IngestVerify", "Ingest"):
        if last_m == "IngestVerify":
            return PHASE_INGESTION, True, "IngestVerify"
        if sq.get("duplicate_bands_active") or sq.get("pairs_count", 0) > 0 or (inv_target > 0 and src_tot >= inv_target):
            return PHASE_INGESTION, True, "duplicate_index"
        return PHASE_INGESTION, False, None

    return PHASE_READINESS, True, "readiness_verification"


class BuildSupervisor:
    def __init__(
        self,
        *,
        config: Path = DEFAULT_CONFIG,
        root: Path | None = None,
        python_exe: Path | None = None,
        analysis_output: Path = DEFAULT_ANALYSIS_OUTPUT,
        v12_analysis_dir: Path = DEFAULT_V12_ANALYSIS_DIR,
        audit_summary_path: Path = DEFAULT_AUDIT_SUMMARY,
        task_name: str = DEFAULT_TASK_NAME,
        poll_seconds: float = 30.0,
        stall_seconds: float = 1800.0,
        stop_timeout: float = 60.0,
        max_consecutive_failures: int = 5,
        min_free_reserve_bytes: int = MIN_RESERVE_BYTES,
        use_scheduler: bool = True,
        skip_post_build: bool = False,
        max_cycles: int | None = None,
        jitter_fraction: float = 0.15,
        disk_usage_fn=None,
        sleep_fn=None,
        now_mono_fn=None,
    ):
        self.config_path = live_path(config)
        self.root = _resolve_root_from_config(self.config_path, root)
        self.python_exe = resolve_python_exe(python_exe)
        self.analysis_output = live_path(analysis_output)
        self.v12_analysis_dir = live_path(v12_analysis_dir)
        self.audit_summary_path = live_path(audit_summary_path)
        self.task_name = task_name
        self.poll_seconds = max(0.05, float(poll_seconds))
        self.stall_seconds = max(0.5, float(stall_seconds))
        self.stop_timeout = max(1.0, float(stop_timeout))
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.min_free_reserve_bytes = max(0, int(min_free_reserve_bytes))
        self.use_scheduler = bool(use_scheduler)
        self.skip_post_build = bool(skip_post_build)
        self.max_cycles = max_cycles
        self.jitter_fraction = float(jitter_fraction)
        self.disk_usage_fn = disk_usage_fn or shutil.disk_usage
        self.sleep_fn = sleep_fn or time.sleep
        self.now_mono_fn = now_mono_fn or time.monotonic

        self.supervisor_lock_path = self.root / SUPERVISOR_LOCK_NAME
        self.writer_lock_path = self.root / WRITER_LOCK_NAME
        self.state_path = self.root / SUPERVISOR_STATE_NAME
        self.progress_path = self.root / BUILD_PROGRESS_NAME
        self.report_path = self.root / PROGRESS_REPORT_NAME
        self.stop_marker_path = self.root / SUPERVISOR_STOP_NAME
        self.build_stop_path = self.root / BUILD_STOP_NAME
        self.state_sqlite_path = self.root / "state.sqlite"
        self.logs_dir = self.root / "logs"
        self.log_path = self.logs_dir / SUPERVISOR_LOG_NAME
        self.logger: logging.Logger | None = None

        self.started_at = utc_now_iso()
        self.pid = os.getpid()
        self.create_time = get_process_create_time(self.pid)
        self.tracker = BuildThroughputTracker()
        self._shutdown_requested = False
        self._internal_stop_active = False
        self._last_task_refresh_mono = 0.0
        self._last_inst_count_for_distinct: int | None = None
        self._cached_distinct_sources = 0

        self.cfg = _load_yaml_safe(self.config_path)
        self.expected_totals = _load_expected_totals(self.cfg, self.audit_summary_path)
        self._expected_sig, self._expected_run_id = _derive_expected_signature_and_run_id(
            self.cfg, self.config_path, self.root
        )

        self.state: dict = _read_json_safe(self.state_path, {})
        if not isinstance(self.state, dict):
            self.state = {}
        self.consecutive_failures = int(self.state.get("consecutive_failures", 0) or 0)
        self.supervisor_retry_count = int(self.state.get("supervisor_retry_count", 0) or 0)
        self.stall_restart_count = int(self.state.get("stall_restart_count", 0) or 0)

    def _log(self, level: str, msg: str) -> None:
        if self.logger is not None:
            with contextlib.suppress(OSError):
                getattr(self.logger, level)(msg)

    def _is_storage_accessible(self) -> tuple[bool, str | None]:
        anchor = Path(self.root.anchor) if self.root.anchor else self.root
        try:
            if self.root.anchor and not anchor.exists():
                return False, f"Dataset drive unavailable: {anchor}"
            probe = self.root if self.root.exists() else anchor
            if not probe.exists():
                return False, f"Dataset storage path unavailable: {probe}"
            self.disk_usage_fn(probe)
            return True, None
        except OSError as exc:
            return False, f"Dataset storage inaccessible ({type(exc).__name__})"

    def _has_external_user_stop(self) -> bool:
        with contextlib.suppress(OSError):
            if self.stop_marker_path.exists():
                return True
            if (
                self.build_stop_path.exists()
                and not self.state.get("stall_stop_active")
                and not self._internal_stop_active
            ):
                return True
        return False

    def _is_stop_or_shutdown_pending(self) -> bool:
        return self._shutdown_requested or self._has_external_user_stop()

    def _disable_scheduler_on_halt(self) -> None:
        if self.use_scheduler:
            set_scheduled_task_enabled(self.task_name, False)

    def _persist_all(
        self,
        *,
        status: str,
        phase: str | None = None,
        build_pid: int | None = None,
        build_create_time: int | None = None,
        build_started_at: str | None = None,
        build_mode: str | None = None,
        last_error: str | None = None,
        blocker_kind: str | None = None,
        blocker_reason: str | None = None,
        blocker_recoverable: bool | None = None,
        next_retry_at: str | None = None,
        last_checkpoint_at: str | None = None,
        stall_stop_active: bool | None = None,
        build_out_log: Path | None = None,
        build_err_log: Path | None = None,
        refresh_task: bool = False,
        sq_override: dict | None = None,
    ) -> tuple[dict, dict]:
        sq = sq_override if sq_override is not None else _poll_sqlite_readonly(
            self.state_sqlite_path,
            last_inst_count_for_distinct=self._last_inst_count_for_distinct,
            cached_distinct_sources=self._cached_distinct_sources,
        )
        if sq.get("readable"):
            self._last_inst_count_for_distinct = sq["extracted_instances_total"]
            self._cached_distinct_sources = sq["distinct_extracted_sources"]

        out_p = build_out_log
        if out_p is None:
            prev_out = (self.state.get("paths") or {}).get("build_log_out")
            out_p = Path(prev_out) if prev_out else None
        markers = _parse_build_stdout_markers(out_p)
        complete_on_disk, repro = _is_build_complete_on_disk(self.root, self._expected_sig, deep=False)

        if phase is None:
            phase, _, _ = _infer_phase_and_exemption(
                sq=sq,
                totals=self.expected_totals,
                markers=markers,
                root=self.root,
                complete_on_disk=complete_on_disk,
                status_hint=status,
            )

        run_id = (
            repro.get("run_id")
            or (f"run_prod_{sq['signature'][:12]}" if sq.get("signature") else None)
            or self._expected_run_id
            or self.state.get("run_id")
        )

        tot_inv = int(self.expected_totals["total_inventoried_sources"])
        exp_src = int(self.expected_totals["expected_eligible_sources"])
        exp_inst = int(self.expected_totals["expected_eligible_instances"])

        ing_tot = min(int(sq["ingested_sources_total"]), tot_inv) if tot_inv > 0 else int(sq["ingested_sources_total"])
        ext_inst = min(int(sq["extracted_instances_total"]), exp_inst) if exp_inst > 0 else int(sq["extracted_instances_total"])
        dist_src = min(int(sq["distinct_extracted_sources"]), exp_src) if exp_src > 0 else int(sq["distinct_extracted_sources"])

        writer_held = is_lock_held(self.writer_lock_path)
        build_alive = is_process_alive(build_pid, build_create_time)
        active_build = status in (STATE_INGESTING, STATE_EXTRACTING) and (build_alive or writer_held)

        now_mono = self.now_mono_fn()
        tp = self.tracker.record(
            now_mono,
            ingested_sources=ing_tot,
            extracted_instances=ext_inst,
            phase=phase,
            active=active_build,
        )

        est_rem_sec: int | None = None
        eta_iso: str | None = None
        if active_build:
            if phase == PHASE_EXTRACTION and tp["instances_per_second"] and tp["instances_per_second"] > 0:
                rem_inst = max(0, exp_inst - ext_inst)
                est_rem_sec = int(rem_inst / tp["instances_per_second"])
            elif phase == PHASE_INGESTION and tp["images_per_hour"] and tp["images_per_hour"] > 0:
                rem_src = max(0, tot_inv - ing_tot)
                est_rem_sec = int((rem_src / tp["images_per_hour"]) * 3600.0)
            if est_rem_sec is not None:
                eta_iso = (
                    datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=est_rem_sec)
                ).isoformat()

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

        prev_post = self.state.get("post_extraction") if isinstance(self.state.get("post_extraction"), dict) else {}
        post_extraction = {
            "verify_status": prev_post.get("verify_status", "not_started"),
            "verify_output_json": prev_post.get("verify_output_json") or str(self.analysis_output / "post_build_verification.json"),
            "geometry_analysis_status": prev_post.get("geometry_analysis_status", "not_started"),
            "geometry_output_dir": prev_post.get("geometry_output_dir") or str(self.analysis_output),
        }

        prev_paths = self.state.get("paths") if isinstance(self.state.get("paths"), dict) else {}
        out_log_str = str(build_out_log) if build_out_log else prev_paths.get("build_log_out")
        err_log_str = str(build_err_log) if build_err_log else prev_paths.get("build_log_err")
        now_iso = utc_now_iso()
        ckpt_at = last_checkpoint_at or self.state.get("last_checkpoint_at")
        if sq.get("exists") and sq.get("readable") and (ing_tot > 0 or ext_inst > 0):
            ckpt_at = last_checkpoint_at or now_iso

        sup_meta = {
            "pid": self.pid,
            "create_time": self.create_time,
            "alive": True,
            "started_at": self.started_at,
            "heartbeat_at": now_iso,
        }
        bp_meta = {
            "pid": build_pid,
            "create_time": build_create_time,
            "alive": build_alive,
            "writer_lock_held": writer_held,
            "started_at": build_started_at,
            "command_mode": build_mode,
        }

        progress_payload = {
            "schema_version": "1.0",
            "run_id": run_id,
            "status": status,
            "phase": phase,
            "updated_at": now_iso,
            "supervisor": sup_meta,
            "build_process": bp_meta,
            "total_inventoried_sources": tot_inv,
            "expected_eligible_sources": exp_src,
            "expected_eligible_instances": exp_inst,
            "ingested_sources_total": ing_tot,
            "distinct_extracted_sources": dist_src,
            "extracted_instances_total": ext_inst,
            "ingestion_percent": min(100.0, round(100.0 * ing_tot / tot_inv, 4)) if tot_inv > 0 else 0.0,
            "source_extraction_percent": min(100.0, round(100.0 * dist_src / exp_src, 4)) if exp_src > 0 else 0.0,
            "extraction_percent": min(100.0, round(100.0 * ext_inst / exp_inst, 4)) if exp_inst > 0 else 0.0,
            "failures_and_errors": {
                "sqlite_error_count": sq["sqlite_error_count"],
                "recent_errors": sq["recent_errors"],
                "consecutive_failures": self.consecutive_failures,
                "supervisor_retry_count": self.supervisor_retry_count,
                "stall_restart_count": self.stall_restart_count,
                "last_error": last_error,
            },
            "throughput": tp,
            "estimated_remaining_seconds": est_rem_sec,
            "eta_iso": eta_iso,
            "latest_checkpoint": {
                "last_checkpoint_at": ckpt_at,
                "latest_source_id": sq["latest_source_id"],
                "latest_instance_id": sq["latest_instance_id"],
                "state_sqlite_bytes": sq["state_sqlite_bytes"],
            },
            "post_extraction": post_extraction,
            "blocker_kind": blocker_kind,
            "blocker_reason": blocker_reason,
            "blocker_recoverable": blocker_recoverable,
        }

        state_payload = {
            "schema_version": "1.0",
            "run_id": run_id,
            "status": status,
            "phase": phase,
            "updated_at": now_iso,
            "consecutive_failures": self.consecutive_failures,
            "supervisor_retry_count": self.supervisor_retry_count,
            "stall_restart_count": self.stall_restart_count,
            "last_checkpoint_at": ckpt_at,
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
            "supervisor": sup_meta,
            "build_process": bp_meta,
            "scheduled_task": sched_info,
            "post_extraction": post_extraction,
            "paths": {
                "config": str(self.config_path),
                "root": str(self.root),
                "analysis_output": str(self.analysis_output),
                "supervisor_state": str(self.state_path),
                "build_progress": str(self.progress_path),
                "progress_report": str(self.report_path),
                "supervisor_log": str(self.log_path),
                "build_log_out": out_log_str,
                "build_log_err": err_log_str,
                "stop_marker": str(self.stop_marker_path),
            },
        }
        self.state = state_payload
        _save_json_atomic(self.state_path, state_payload)
        _save_json_atomic(self.progress_path, progress_payload)
        _save_text_atomic(self.report_path, render_progress_markdown(progress_payload))
        return state_payload, progress_payload

    def _sleep_interruptible(self, seconds: float) -> bool:
        """Sleep up to `seconds`, returning True if user stop or shutdown requested."""
        end_ts = self.now_mono_fn() + max(0.0, seconds)
        while True:
            if self._is_stop_or_shutdown_pending():
                return True
            remaining = end_ts - self.now_mono_fn()
            if remaining <= 0:
                return False
            self.sleep_fn(min(1.0, remaining))

    def _check_user_stop_intent(self) -> bool:
        if self.stop_marker_path.exists():
            self._persist_all(
                status=STATE_USER_PAUSED,
                last_error=self.state.get("last_error"),
                blocker_kind=None,
                blocker_reason=None,
                blocker_recoverable=None,
                next_retry_at=None,
                stall_stop_active=False,
                refresh_task=True,
            )
            return True
        if (
            self.build_stop_path.exists()
            and not self.state.get("stall_stop_active")
            and not self._internal_stop_active
        ):
            _save_json_atomic(
                self.stop_marker_path,
                {"stopped_at": utc_now_iso(), "reason": "external_build_stop_sentinel"},
            )
            self._disable_scheduler_on_halt()
            self._persist_all(
                status=STATE_USER_PAUSED,
                last_error=None,
                blocker_kind=None,
                blocker_reason=None,
                blocker_recoverable=None,
                next_retry_at=None,
                stall_stop_active=False,
                refresh_task=True,
            )
            return True
        return False

    def _stop_owned_process_safely(
        self,
        proc: subprocess.Popen,
        proc_ct: int | None,
        *,
        for_stall: bool,
        internal_reason: str | None = None,
    ) -> None:
        preexisting_user_stop = self._has_external_user_stop()
        internal_stop = (for_stall or bool(internal_reason)) and not preexisting_user_stop
        if internal_stop:
            self._internal_stop_active = True
            self._persist_all(
                status=STATE_RETRYING,
                build_pid=proc.pid,
                build_create_time=proc_ct,
                stall_stop_active=for_stall,
                last_error=internal_reason or "Build stalled; initiating cooperative shutdown",
            )
        with contextlib.suppress(OSError):
            self.build_stop_path.touch()

        deadline = self.now_mono_fn() + self.stop_timeout
        while proc.poll() is None and self.now_mono_fn() < deadline:
            self.sleep_fn(0.5)
        if proc.poll() is None:
            self._log(
                "warning",
                f"build.py pid={proc.pid} ignored cooperative STOP for {self.stop_timeout}s; terminating owned process",
            )
            with contextlib.suppress(OSError):
                proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=8.0)
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5.0)

        lock_deadline = self.now_mono_fn() + 10.0
        while is_lock_held(self.writer_lock_path) and self.now_mono_fn() < lock_deadline:
            self.sleep_fn(0.25)

        if internal_stop and not self.stop_marker_path.exists():
            with contextlib.suppress(OSError):
                self.build_stop_path.unlink(missing_ok=True)
            self._internal_stop_active = False
            msg = (
                "Stalled build process stopped cleanly for restart"
                if for_stall
                else (internal_reason or "Supervisor shutdown requested; build paused for recovery")
            )
            self._persist_all(
                status=STATE_RETRYING,
                stall_stop_active=False,
                last_error=msg,
            )
        else:
            self._internal_stop_active = False

    def _stop_adopted_writer(
        self,
        ext_pid: int | None,
        ext_ct: int | None,
        *,
        user_stop: bool,
        internal_reason: str | None = None,
    ) -> None:
        if user_stop and self.build_stop_path.exists() and not self.stop_marker_path.exists():
            _save_json_atomic(
                self.stop_marker_path,
                {"stopped_at": utc_now_iso(), "reason": "external_build_stop_sentinel"},
            )
            self._disable_scheduler_on_halt()
        internal_stop = (not user_stop) and not self._has_external_user_stop()
        if internal_stop:
            self._internal_stop_active = True
            self._persist_all(
                status=STATE_RETRYING,
                build_pid=ext_pid,
                build_create_time=ext_ct,
                stall_stop_active=False,
                last_error=internal_reason or "Supervisor shutdown requested; build paused for recovery",
            )
        with contextlib.suppress(OSError):
            self.build_stop_path.touch()

        deadline = self.now_mono_fn() + self.stop_timeout
        while is_lock_held(self.writer_lock_path) and self.now_mono_fn() < deadline:
            if ext_pid and not is_process_alive(ext_pid, ext_ct):
                break
            self.sleep_fn(0.5)
        if is_lock_held(self.writer_lock_path) and ext_pid and is_process_alive(ext_pid, ext_ct):
            self._log("warning", f"Adopted build.py pid={ext_pid} ignored STOP for {self.stop_timeout}s; terminating")
            terminate_verified_process(ext_pid, ext_ct, "build.py", self.config_path)

        lock_deadline = self.now_mono_fn() + 10.0
        while is_lock_held(self.writer_lock_path) and self.now_mono_fn() < lock_deadline:
            self.sleep_fn(0.25)

        if internal_stop and not self.stop_marker_path.exists():
            with contextlib.suppress(OSError):
                self.build_stop_path.unlink(missing_ok=True)
            self._internal_stop_active = False
            self._persist_all(
                status=STATE_RETRYING,
                stall_stop_active=False,
                last_error=internal_reason or "Supervisor shutdown requested; build paused for recovery",
            )
        else:
            self._internal_stop_active = False
            self._check_user_stop_intent()

    def _monitor_existing_writer(self) -> str:
        """Adopt and monitor an active writer.lock holder without spawning a duplicate."""
        procs = discover_matching_python_processes("build.py", self.config_path)
        ext = procs[0] if procs else None
        ext_pid = ext["pid"] if ext else None
        ext_ct = ext["create_time"] if ext else None
        self._log("info", f"Adopted active writer.lock holder pid={ext_pid}; monitoring instead of spawning duplicate")

        sq_init = _poll_sqlite_readonly(self.state_sqlite_path)
        last_src = sq_init["ingested_sources_total"]
        last_inst = sq_init["extracted_instances_total"]
        last_prog_mono = self.now_mono_fn()
        last_ckpt_iso = utc_now_iso() if (last_src > 0 or last_inst > 0) else None
        last_verify_marker = None

        while is_lock_held(self.writer_lock_path):
            if self._has_external_user_stop():
                self._stop_adopted_writer(ext_pid, ext_ct, user_stop=True)
                return "user_paused"
            if self._shutdown_requested:
                self._stop_adopted_writer(
                    ext_pid,
                    ext_ct,
                    user_stop=False,
                    internal_reason="Supervisor shutdown requested; build paused for recovery",
                )
                return "shutdown"

            sq = _poll_sqlite_readonly(
                self.state_sqlite_path,
                last_inst_count_for_distinct=self._last_inst_count_for_distinct,
                cached_distinct_sources=self._cached_distinct_sources,
            )
            now_mono = self.now_mono_fn()
            progressed = (
                sq["ingested_sources_total"] > last_src
                or sq["extracted_instances_total"] > last_inst
            )
            if progressed:
                last_src = max(last_src, sq["ingested_sources_total"])
                last_inst = max(last_inst, sq["extracted_instances_total"])
                last_prog_mono = now_mono
                last_ckpt_iso = utc_now_iso()
                if self.consecutive_failures != 0:
                    self.consecutive_failures = 0

            out_log, err_log = _latest_child_logs(self.logs_dir)
            markers = _parse_build_stdout_markers(out_log)
            cur_vm = (markers.get("ingest_verify_count"), markers.get("extract_verify_count"))
            if cur_vm != last_verify_marker and any(v is not None for v in cur_vm):
                last_verify_marker = cur_vm
                last_prog_mono = now_mono

            phase, stall_exempt, _ = _infer_phase_and_exemption(
                sq=sq,
                totals=self.expected_totals,
                markers=markers,
                root=self.root,
                complete_on_disk=False,
            )
            if stall_exempt:
                last_prog_mono = now_mono

            st_val = STATE_EXTRACTING if phase == PHASE_EXTRACTION else STATE_INGESTING
            self._persist_all(
                status=st_val,
                phase=phase,
                build_pid=ext_pid,
                build_create_time=ext_ct,
                build_mode="external",
                last_checkpoint_at=last_ckpt_iso,
                build_out_log=out_log,
                build_err_log=err_log,
                sq_override=sq,
            )

            if (
                not stall_exempt
                and ext_pid
                and is_process_alive(ext_pid, ext_ct)
                and (now_mono - last_prog_mono) >= self.stall_seconds
            ):
                self._log(
                    "warning",
                    f"Confirmed stall on adopted build.py pid={ext_pid} after {now_mono - last_prog_mono:.1f}s "
                    f"(sources={last_src}, instances={last_inst}, phase={phase}); initiating cooperative shutdown",
                )
                self.stall_restart_count += 1
                self._internal_stop_active = True
                self._persist_all(
                    status=STATE_RETRYING,
                    phase=phase,
                    build_pid=ext_pid,
                    build_create_time=ext_ct,
                    stall_stop_active=True,
                    last_error="Adopted build.py stalled; initiating cooperative shutdown",
                )
                with contextlib.suppress(OSError):
                    self.build_stop_path.touch()
                deadline = self.now_mono_fn() + self.stop_timeout
                while is_process_alive(ext_pid, ext_ct) and self.now_mono_fn() < deadline:
                    self.sleep_fn(0.5)
                if is_process_alive(ext_pid, ext_ct):
                    terminate_verified_process(ext_pid, ext_ct, "build.py", self.config_path)
                lock_deadline = self.now_mono_fn() + 10.0
                while is_lock_held(self.writer_lock_path) and self.now_mono_fn() < lock_deadline:
                    self.sleep_fn(0.25)
                if not self.stop_marker_path.exists():
                    with contextlib.suppress(OSError):
                        self.build_stop_path.unlink(missing_ok=True)
                self._internal_stop_active = False

                self.consecutive_failures += 1
                self.supervisor_retry_count += 1
                if self.consecutive_failures > self.max_consecutive_failures:
                    msg = f"Retries exhausted after stall ({self.consecutive_failures} consecutive failures)"
                    self._log("error", msg)
                    self._disable_scheduler_on_halt()
                    self._persist_all(
                        status=STATE_FAILED,
                        phase=phase,
                        blocker_kind="retries_exhausted",
                        blocker_reason=msg,
                        blocker_recoverable=False,
                        stall_stop_active=False,
                        last_error=msg,
                        refresh_task=True,
                    )
                    return "failed"

                delay = compute_retry_delay(self.consecutive_failures, jitter_fraction=self.jitter_fraction)
                next_iso = (
                    datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=delay)
                ).isoformat()
                self._persist_all(
                    status=STATE_RETRYING,
                    phase=phase,
                    stall_stop_active=False,
                    last_error=f"Stalled adopted build recovered; restarting in {delay:.1f}s",
                    next_retry_at=next_iso,
                    refresh_task=True,
                )
                self._sleep_interruptible(delay)
                return "stalled"

            if self._sleep_interruptible(self.poll_seconds):
                if self._has_external_user_stop():
                    self._stop_adopted_writer(ext_pid, ext_ct, user_stop=True)
                    return "user_paused"
                if self._shutdown_requested:
                    self._stop_adopted_writer(
                        ext_pid,
                        ext_ct,
                        user_stop=False,
                        internal_reason="Supervisor shutdown requested; build paused for recovery",
                    )
                    return "shutdown"
                return "shutdown"

            if not ext_pid or not is_process_alive(ext_pid, ext_ct):
                procs = discover_matching_python_processes("build.py", self.config_path)
                ext = procs[0] if procs else None
                ext_pid = ext["pid"] if ext else None
                ext_ct = ext["create_time"] if ext else None

        return "released"

    def _classify_failure(self, err_log: Path | None, out_log: Path | None, rc: int | None) -> dict:
        acc_ok, acc_msg = self._is_storage_accessible()
        if not acc_ok:
            return {
                "state": STATE_BLOCKED,
                "recoverable": True,
                "blocker_kind": "drive_inaccessible",
                "error": acc_msg or "Dataset drive inaccessible",
            }
        try:
            probe = self.root if self.root.exists() else Path(self.root.anchor or self.root)
            free_b = int(self.disk_usage_fn(probe).free)
            if free_b < 512 * 1024 * 1024:
                return {
                    "state": STATE_BLOCKED,
                    "recoverable": True,
                    "blocker_kind": "insufficient_disk_space",
                    "error": f"Insufficient disk space: {free_b:,} bytes free < 536,870,912 bytes minimum",
                }
        except OSError as exc:
            return {
                "state": STATE_BLOCKED,
                "recoverable": True,
                "blocker_kind": "drive_inaccessible",
                "error": f"Dataset storage inaccessible ({type(exc).__name__})",
            }

        err_lines = _tail_lines(err_log, max_bytes=65536)
        out_lines = _tail_lines(out_log, max_bytes=32768)
        combined = "\n".join(err_lines + out_lines)
        last_line = err_lines[-1] if err_lines else (out_lines[-1] if out_lines else f"build.py exited rc={rc}")

        if "Insufficient projected space" in combined or "No space left on device" in combined:
            return {
                "state": STATE_BLOCKED,
                "recoverable": True,
                "blocker_kind": "insufficient_disk_space",
                "error": last_line[:400],
            }

        for marker in PERMANENT_BLOCKER_MARKERS:
            if marker in combined:
                return {
                    "state": STATE_BLOCKED,
                    "recoverable": False,
                    "blocker_kind": "permanent_blocker",
                    "error": f"{marker}: {last_line[:300]}",
                }

        if re.search(r"weight.*mismatch|mismatch.*weight|checkpoint.*sha-?256 mismatch", combined, re.IGNORECASE):
            return {
                "state": STATE_BLOCKED,
                "recoverable": False,
                "blocker_kind": "permanent_blocker",
                "error": last_line[:400],
            }

        return {
            "state": STATE_RETRYING,
            "recoverable": True,
            "blocker_kind": None,
            "error": last_line[:400],
        }

    def _terminate_subprocess(self, proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        with contextlib.suppress(OSError):
            proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=6.0)
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5.0)

    def _run_interruptible_command(
        self,
        cmd: list[str],
        *,
        log_path: Path,
        timeout: float = 14400.0,
    ) -> tuple[str, int | None, str]:
        creationflags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as flog:
            flog.write(f"\n=== {Path(cmd[2] if len(cmd) > 2 else cmd[0]).name} start {utc_now_iso()} ===\n")
            flog.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=_child_env(),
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
                if self._is_stop_or_shutdown_pending():
                    self._terminate_subprocess(proc)
                    return "stopped", proc.returncode, ""
                now_mono = self.now_mono_fn()
                if now_mono >= deadline:
                    self._terminate_subprocess(proc)
                    return "timeout", proc.returncode, f"Timed out after {timeout:.0f}s"
                if (now_mono - last_hb) >= min(self.poll_seconds, 15.0):
                    last_hb = now_mono
                    self._persist_all(
                        status=STATE_VERIFYING,
                        phase=PHASE_FINAL_VERIFICATION,
                        build_pid=proc.pid,
                        build_create_time=proc_ct,
                        build_started_at=started_iso,
                        build_mode="post_extraction",
                    )
                self.sleep_fn(min(1.0, self.poll_seconds))
            rc = proc.returncode
        tail = "\n".join(_tail_lines(log_path, max_bytes=4096)[-5:])
        return ("ok" if rc == 0 else "failed"), rc, tail

    def run_post_extraction_pipeline(self) -> bool:
        if self._check_user_stop_intent() or self._shutdown_requested:
            self._log("info", "User stop or shutdown pending before post-extraction pipeline")
            return False

        post = dict(self.state.get("post_extraction") or {})
        verify_json_path = self.analysis_output / "post_build_verification.json"
        # The entry points validate the full artifact snapshot before invoking
        # this pipeline; repeat the full check after geometry publication.
        complete, repro = _is_build_complete_on_disk(self.root, self._expected_sig, deep=False)
        if not complete:
            return False
        run_id = repro["run_id"]
        post.setdefault("verify_status", "not_started")
        post["verify_output_json"] = str(verify_json_path)
        post.setdefault("geometry_analysis_status", "not_started")
        post["geometry_output_dir"] = str(self.analysis_output)

        def _save_post(status_val: str = STATE_VERIFYING, **kw) -> None:
            self.state["post_extraction"] = post
            self._persist_all(
                status=status_val,
                phase=PHASE_FINAL_VERIFICATION,
                refresh_task=True,
                **kw,
            )

        def _fail_post(blocker_kind: str, msg: str) -> bool:
            self._disable_scheduler_on_halt()
            _save_post(
                status_val=STATE_BLOCKED,
                blocker_kind=blocker_kind,
                blocker_reason=msg,
                blocker_recoverable=False,
                last_error=msg,
            )
            return False

        if self.skip_post_build:
            post["verify_status"] = post.get("verify_status", "skipped")
            post["geometry_analysis_status"] = post.get("geometry_analysis_status", "skipped")
            _save_post(status_val=STATE_COMPLETE, last_error=None)
            return True

        # 1. Full constructed dataset verification
        verify_current = _verification_current(self.root, verify_json_path, run_id)
        if not verify_current:
            (self.analysis_output / "post_build_complete.json").unlink(missing_ok=True)
            verify_json_path.unlink(missing_ok=True)
            post["geometry_analysis_status"] = "not_started"
            self._log("info", "Post-extraction step 1/2: running verify_constructed_datasets.py --full-pixel-check")
            post["verify_status"] = "running"
            _save_post(last_error=None)
            verify_log = self.logs_dir / "post_build_verify.log"
            cmd_verify = [
                str(self.python_exe),
                "-B",
                "-u",
                str(REPO_ROOT / "scripts" / "verify_constructed_datasets.py"),
                "--config",
                str(self.config_path),
                "--full-pixel-check",
                "--analysis-dir",
                str(self.v12_analysis_dir),
                "--output-json",
                str(verify_json_path),
            ]
            outcome, rc_v, tail_v = self._run_interruptible_command(
                cmd_verify, log_path=verify_log, timeout=86400.0
            )
            if outcome == "stopped":
                post["verify_status"] = "paused"
                self.state["post_extraction"] = post
                if not self._check_user_stop_intent():
                    _save_post(status_val=STATE_VERIFYING, last_error="Paused during post-extraction verify")
                return False
            if outcome != "ok":
                post["verify_status"] = "failed"
                return _fail_post(
                    "post_build_verify_failed",
                    f"verify_constructed_datasets.py failed (outcome={outcome}, rc={rc_v}): {tail_v}",
                )
            if not _verification_current(self.root, verify_json_path, run_id):
                post["verify_status"] = "failed"
                return _fail_post(
                    "post_build_verify_failed",
                    f"post_build_verification.json missing or passed != true at {verify_json_path}",
                )
            post["verify_status"] = "complete"
            _save_post(last_error=None)
        else:
            post["verify_status"] = "complete"

        if self._is_stop_or_shutdown_pending():
            if not self._check_user_stop_intent():
                _save_post(status_val=STATE_VERIFYING, last_error="Paused before geometry analysis")
            return False

        # 2. Descriptive geometry analysis (final_buckets_fitted=false, class_noise_atlases_published=false)
        if not _post_completion_current(self.root, self.analysis_output, run_id):
            (self.analysis_output / "geometry_analysis_summary.json").unlink(missing_ok=True)
            self._log("info", "Post-extraction step 2/2: running analyze_geometry.py --reuse-cached-parquet")
            post["geometry_analysis_status"] = "running"
            _save_post(last_error=None)
            smoke_dir_name = str(self.cfg.get("smoke_dir", "smoke-v1.3-c0"))
            fg_parquet = self.root / "ImageNet-Instance-Foreground" / "annotations" / "metadata.parquet"
            smoke_parquet = (
                self.root / smoke_dir_name / "ImageNet-Instance-Foreground" / "annotations" / "metadata.parquet"
            )
            geom_log = self.logs_dir / "post_build_geometry.log"
            cmd_geom = [
                str(self.python_exe),
                "-B",
                "-u",
                str(REPO_ROOT / "scripts" / "analyze_geometry.py"),
                "--reuse-cached-parquet",
                "--foreground-parquet",
                str(fg_parquet),
                "--smoke-parquet",
                str(smoke_parquet),
                "--output-dir",
                str(self.analysis_output),
            ]
            outcome, rc_g, tail_g = self._run_interruptible_command(
                cmd_geom, log_path=geom_log, timeout=14400.0
            )
            if outcome == "stopped":
                post["geometry_analysis_status"] = "paused"
                self.state["post_extraction"] = post
                if not self._check_user_stop_intent():
                    _save_post(status_val=STATE_VERIFYING, last_error="Paused during post-extraction geometry analysis")
                return False
            if outcome != "ok":
                post["geometry_analysis_status"] = "failed"
                return _fail_post(
                    "post_build_geometry_failed",
                    f"analyze_geometry.py failed (outcome={outcome}, rc={rc_g}): {tail_g}",
                )
            summary_path = self.analysis_output / "geometry_analysis_summary.json"
            summary = _read_json_safe(summary_path, {})
            opt_fg = ((summary.get("overall_geometry") or {}).get("optional_foreground_parquet")) if isinstance(summary, dict) else None
            if (
                not isinstance(opt_fg, dict)
                or opt_fg.get("final_buckets_fitted") is not False
                or opt_fg.get("class_noise_atlases_published") is not False
            ):
                post["geometry_analysis_status"] = "failed"
                return _fail_post(
                    "post_build_geometry_failed",
                    f"geometry_analysis_summary.json missing or unexpected final_buckets_fitted / class_noise_atlases_published at {summary_path}",
                )
            if not _is_build_complete_on_disk(self.root, self._expected_sig)[0] or not _verification_current(self.root, verify_json_path, run_id):
                return _fail_post("post_build_verify_failed", "Construction or verification evidence changed during geometry analysis")
            _save_json_atomic(self.analysis_output / "post_build_complete.json", _geometry_completion(self.root, self.analysis_output, run_id))
            post["geometry_analysis_status"] = "complete"
            _save_post(last_error=None)
        else:
            post["geometry_analysis_status"] = "complete"

        self.state["post_extraction"] = post
        self._persist_all(
            status=STATE_COMPLETE,
            phase=PHASE_FINAL_VERIFICATION,
            last_error=None,
            blocker_kind=None,
            blocker_reason=None,
            blocker_recoverable=None,
            next_retry_at=None,
            refresh_task=True,
        )
        self._log("info", "All post-extraction verification and geometry analysis gates PASSED")
        if self.use_scheduler:
            set_scheduled_task_enabled(self.task_name, False)
        return True

    def _run_readiness_preflight(self) -> tuple[bool, str | None, bool]:
        """Validate config, C0 smoke proof, readiness, and fresh-start reserve without importing torch/pyarrow in daemon."""
        if not self.config_path.is_file():
            return False, f"Missing config file: {self.config_path}", False
        cfg = _load_yaml_safe(self.config_path)
        if not cfg:
            return False, f"Invalid or empty YAML config: {self.config_path}", False
        self.cfg = cfg

        try:
            _validate_c0_config(cfg, self.root)
        except ValueError as exc:
            return False, str(exc), False

        if not self.state_sqlite_path.exists():
            smoke_issues = _validate_c0_smoke_proof_and_regression(
                cfg,
                self.config_path,
                self.root,
                python_exe=self.python_exe,
            )
            if smoke_issues:
                return False, "; ".join(smoke_issues), False

        # Run readiness.preflight + capacity check in a short-lived child python so daemon keeps zero torch/pyarrow imports
        probe_code = (
            "import json, sys; from pathlib import Path; import yaml; "
            "sys.path.insert(0, str(Path(sys.argv[1]))); "
            "cfg = yaml.safe_load(Path(sys.argv[2]).read_text(encoding='utf8')); "
            "from readiness import preflight; verified = preflight(cfg); "
            "from capacity import estimate_storage; "
            "est = estimate_storage(cfg, smoke=False, destination=Path(sys.argv[3]), annotation_counts=verified); "
            "print(json.dumps({'fits': bool(est['fits_on_destination']), 'avail': int(est['available_disk_bytes']), 'peak': int(est['peak_simultaneous_disk_bytes'])}))"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            res = subprocess.run(
                [str(self.python_exe), "-B", "-c", probe_code, str(SRC_DIR), str(self.config_path), str(self.root)],
                cwd=str(REPO_ROOT),
                env=_child_env(),
                capture_output=True,
                text=True,
                timeout=60,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"Readiness probe failed: {type(exc).__name__}: {exc}", True
        if res.returncode != 0:
            err_txt = (res.stderr or res.stdout).strip()
            for marker in PERMANENT_BLOCKER_MARKERS:
                if marker in err_txt:
                    return False, err_txt[-400:], False
            return False, err_txt[-400:] or f"Readiness preflight exited rc={res.returncode}", False
        if not self.state_sqlite_path.exists():
            try:
                est_info = json.loads(res.stdout.strip().splitlines()[-1])
                avail = int(est_info["avail"])
                peak = int(est_info["peak"])
                reserve = avail - peak
                if not est_info["fits"] or reserve < self.min_free_reserve_bytes:
                    return (
                        False,
                        f"Insufficient disk reserve on {self.root}: free={avail:,}, peak={peak:,}, reserve={reserve:,} < {self.min_free_reserve_bytes:,}",
                        True,
                    )
            except (ValueError, KeyError, IndexError):
                pass
        return True, None, False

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
                self._log("info", "Another build supervisor already owns supervisor.lock; exiting idempotently")
                return 0

            reloaded = _read_json_safe(self.state_path, {})
            if isinstance(reloaded, dict) and reloaded:
                self.state = reloaded
                self.consecutive_failures = int(self.state.get("consecutive_failures", 0) or 0)
                self.supervisor_retry_count = int(self.state.get("supervisor_retry_count", 0) or 0)
                self.stall_restart_count = int(self.state.get("stall_restart_count", 0) or 0)

            self._log("info", f"BuildSupervisor started pid={self.pid} config={self.config_path} root={self.root}")

            if self._check_user_stop_intent():
                self._log("info", "Persistent user stop marker active; exiting cleanly in USER_PAUSED state")
                return 0

            # Refuse auto-relaunch if halted in permanent BLOCKED or FAILED state until explicit resume
            if (
                self.state.get("status") in (STATE_BLOCKED, STATE_FAILED)
                and self.state.get("blocker_recoverable") is False
            ):
                self._log(
                    "warning",
                    f"Halted state {self.state.get('status')} active ({self.state.get('blocker_kind')}: {self.state.get('blocker_reason')}); "
                    "waiting for researcher resolution and explicit resume",
                )
                self._disable_scheduler_on_halt()
                self._persist_all(
                    status=str(self.state.get("status")),
                    blocker_kind=self.state.get("blocker_kind"),
                    blocker_reason=self.state.get("blocker_reason"),
                    blocker_recoverable=False,
                    last_error=self.state.get("last_error"),
                    refresh_task=True,
                )
                return 2

            sq_start = _poll_sqlite_readonly(self.state_sqlite_path)
            self.tracker.reset(
                self.now_mono_fn(),
                sq_start["ingested_sources_total"],
                sq_start["extracted_instances_total"],
            )

            cycles = 0
            while True:
                if self.max_cycles is not None and cycles >= self.max_cycles:
                    self._log("info", f"Reached max_cycles={self.max_cycles}; exiting")
                    return 0
                cycles += 1

                if self._shutdown_requested:
                    self._log("info", "Supervisor shutdown requested before cycle")
                    return 0
                if self._check_user_stop_intent():
                    self._log("info", "User stop marker detected; staying USER_PAUSED")
                    return 0

                complete_on_disk, _ = _is_build_complete_on_disk(self.root, self._expected_sig)
                if complete_on_disk:
                    self._log("info", "Production extraction complete on disk; checking post-extraction pipeline")
                    ok = self.run_post_extraction_pipeline()
                    if self._check_user_stop_intent() or self._shutdown_requested:
                        return 0
                    return 0 if ok else 2

                acc_ok, acc_msg = self._is_storage_accessible()
                if not acc_ok:
                    print(f"[WARNING] {acc_msg}; rechecking in 60s without unsafe writes", file=sys.stderr, flush=True)
                    self.state["status"] = STATE_BLOCKED
                    self.state["blocker_kind"] = "drive_inaccessible"
                    self.state["blocker_reason"] = acc_msg
                    self.state["blocker_recoverable"] = True
                    self.state["last_error"] = acc_msg
                    wait_end = self.now_mono_fn() + 60.0
                    while self.now_mono_fn() < wait_end and not self._shutdown_requested:
                        self.sleep_fn(min(1.0, max(0.05, wait_end - self.now_mono_fn())))
                    continue

                # Avoid colliding with an already-running writer.lock holder
                if is_lock_held(self.writer_lock_path):
                    outcome = self._monitor_existing_writer()
                    if outcome in ("user_paused", "shutdown"):
                        return 0
                    if outcome == "failed":
                        return 2
                    continue

                # Check Win32_Process for active build.py even during brief lock transitions
                active_builds = discover_matching_python_processes("build.py", self.config_path)
                if active_builds:
                    self._log(
                        "info",
                        f"Discovered active build.py pid={active_builds[0]['pid']} without writer.lock held yet; waiting briefly before re-checking",
                    )
                    if self._sleep_interruptible(min(self.poll_seconds, 5.0)):
                        if self._check_user_stop_intent():
                            return 0
                        return 0
                    continue

                # Clear stale stall stop marker only if we own it (not user stop)
                if self.build_stop_path.exists() and self.state.get("stall_stop_active") and not self.stop_marker_path.exists():
                    with contextlib.suppress(OSError):
                        self.build_stop_path.unlink(missing_ok=True)
                    self._persist_all(status=STATE_RETRYING, stall_stop_active=False)

                # Phase 1: readiness verification before launching build.py
                self._persist_all(status=STATE_READINESS, phase=PHASE_READINESS, refresh_task=(cycles == 1))
                ready_ok, ready_msg, ready_recoverable = self._run_readiness_preflight()
                if not ready_ok:
                    if ready_recoverable:
                        self._log("warning", f"Recoverable readiness blocker: {ready_msg}; rechecking in 60s")
                        next_iso = (
                            datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=60)
                        ).isoformat()
                        self._persist_all(
                            status=STATE_BLOCKED,
                            phase=PHASE_READINESS,
                            blocker_kind="insufficient_disk_space",
                            blocker_reason=ready_msg,
                            blocker_recoverable=True,
                            last_error=ready_msg,
                            next_retry_at=next_iso,
                            refresh_task=True,
                        )
                        self._sleep_interruptible(60.0)
                        continue
                    self._log("error", f"Permanent readiness blocker: {ready_msg}")
                    self._disable_scheduler_on_halt()
                    self._persist_all(
                        status=STATE_BLOCKED,
                        phase=PHASE_READINESS,
                        blocker_kind="permanent_blocker",
                        blocker_reason=ready_msg,
                        blocker_recoverable=False,
                        last_error=ready_msg,
                        refresh_task=True,
                    )
                    return 2

                # Launch src/build.py --config <config_path>
                prune_child_logs(self.logs_dir)
                tag = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                out_log = self.logs_dir / f"build_supervisor_{tag}.out.log"
                err_log = self.logs_dir / f"build_supervisor_{tag}.err.log"
                cmd = [
                    str(self.python_exe),
                    "-B",
                    "-u",
                    str(REPO_ROOT / "src" / "build.py"),
                    "--config",
                    str(self.config_path),
                ]

                sq_before = _poll_sqlite_readonly(self.state_sqlite_path)
                start_src = sq_before["ingested_sources_total"]
                start_inst = sq_before["extracted_instances_total"]
                last_src = start_src
                last_inst = start_inst
                last_prog_mono = self.now_mono_fn()
                last_ckpt_iso = utc_now_iso() if (start_src > 0 or start_inst > 0) else None
                attempt_start_iso = utc_now_iso()
                stalled_triggered = False
                last_verify_marker = None

                self._log(
                    "info",
                    f"Launching build.py config={self.config_path} sources={start_src} instances={start_inst} "
                    f"out={out_log.name} err={err_log.name}",
                )
                creationflags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
                with out_log.open("w", encoding="utf-8") as fout, err_log.open("w", encoding="utf-8") as ferr:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(REPO_ROOT),
                        env=_child_env(),
                        stdout=fout,
                        stderr=ferr,
                        stdin=subprocess.DEVNULL,
                        creationflags=creationflags,
                    )
                    proc_ct = get_process_create_time(proc.pid)
                    first_loop = True
                    while proc.poll() is None:
                        if self._has_external_user_stop():
                            if self.build_stop_path.exists() and not self.stop_marker_path.exists():
                                _save_json_atomic(
                                    self.stop_marker_path,
                                    {"stopped_at": utc_now_iso(), "reason": "external_build_stop_sentinel"},
                                )
                                self._disable_scheduler_on_halt()
                            self._stop_owned_process_safely(proc, proc_ct, for_stall=False)
                            self._persist_all(
                                status=STATE_USER_PAUSED,
                                last_error=None,
                                stall_stop_active=False,
                                build_out_log=out_log,
                                build_err_log=err_log,
                                refresh_task=True,
                            )
                            return 0
                        if self._shutdown_requested:
                            self._stop_owned_process_safely(
                                proc,
                                proc_ct,
                                for_stall=False,
                                internal_reason="Supervisor shutdown requested; build paused for recovery",
                            )
                            self._check_user_stop_intent()
                            return 0

                        sq_now = _poll_sqlite_readonly(
                            self.state_sqlite_path,
                            last_inst_count_for_distinct=self._last_inst_count_for_distinct,
                            cached_distinct_sources=self._cached_distinct_sources,
                        )
                        now_mono = self.now_mono_fn()
                        if (
                            sq_now["ingested_sources_total"] > last_src
                            or sq_now["extracted_instances_total"] > last_inst
                        ):
                            last_src = max(last_src, sq_now["ingested_sources_total"])
                            last_inst = max(last_inst, sq_now["extracted_instances_total"])
                            last_prog_mono = now_mono
                            last_ckpt_iso = utc_now_iso()
                            if self.consecutive_failures != 0:
                                self.consecutive_failures = 0

                        markers = _parse_build_stdout_markers(out_log)
                        cur_vm = (markers.get("ingest_verify_count"), markers.get("extract_verify_count"))
                        if cur_vm != last_verify_marker and any(v is not None for v in cur_vm):
                            last_verify_marker = cur_vm
                            last_prog_mono = now_mono

                        phase, stall_exempt, _ = _infer_phase_and_exemption(
                            sq=sq_now,
                            totals=self.expected_totals,
                            markers=markers,
                            root=self.root,
                            complete_on_disk=False,
                        )
                        if stall_exempt:
                            last_prog_mono = now_mono

                        st_val = STATE_EXTRACTING if phase == PHASE_EXTRACTION else STATE_INGESTING
                        self._persist_all(
                            status=st_val,
                            phase=phase,
                            build_pid=proc.pid,
                            build_create_time=proc_ct,
                            build_started_at=attempt_start_iso,
                            build_mode="build",
                            last_checkpoint_at=last_ckpt_iso,
                            build_out_log=out_log,
                            build_err_log=err_log,
                            refresh_task=first_loop,
                            sq_override=sq_now,
                        )
                        first_loop = False

                        if not stall_exempt and (now_mono - last_prog_mono) >= self.stall_seconds:
                            self._log(
                                "warning",
                                f"Confirmed build stall after {now_mono - last_prog_mono:.1f}s without progress "
                                f"(pid={proc.pid}, sources={last_src}, instances={last_inst}, phase={phase})",
                            )
                            stalled_triggered = True
                            self.stall_restart_count += 1
                            self._stop_owned_process_safely(proc, proc_ct, for_stall=True)
                            break

                        poll_end = now_mono + self.poll_seconds
                        while proc.poll() is None and self.now_mono_fn() < poll_end:
                            if self._is_stop_or_shutdown_pending():
                                break
                            self.sleep_fn(min(1.0, max(0.05, poll_end - self.now_mono_fn())))
                    rc = proc.returncode

                sq_end = _poll_sqlite_readonly(self.state_sqlite_path)
                progressed_attempt = (
                    sq_end["ingested_sources_total"] > start_src
                    or sq_end["extracted_instances_total"] > start_inst
                )
                if progressed_attempt:
                    self.consecutive_failures = 0
                    last_ckpt_iso = utc_now_iso()

                if self._check_user_stop_intent():
                    self._log("info", "Paused cooperatively on user stop request")
                    return 0

                if self._shutdown_requested:
                    self._log("info", "Supervisor shutdown requested after child exit")
                    return 0

                complete_on_disk, _ = _is_build_complete_on_disk(self.root, self._expected_sig)
                if complete_on_disk:
                    self._log("info", "build.py completed production extraction; starting post-extraction verification")
                    ok = self.run_post_extraction_pipeline()
                    if self._check_user_stop_intent() or self._shutdown_requested:
                        return 0
                    return 0 if ok else 2

                # Handle cooperative STOP_EXIT_CODE=75 when not caused by stall or user stop
                if rc == STOP_EXIT_CODE and not stalled_triggered:
                    self._log("info", "build.py exited cleanly with STOP_EXIT_CODE=75; retrying without failure penalty")
                    self._persist_all(
                        status=STATE_RETRYING,
                        last_error="Cooperative pause (exit 75); resuming",
                        last_checkpoint_at=last_ckpt_iso,
                        build_out_log=out_log,
                        build_err_log=err_log,
                        refresh_task=True,
                    )
                    self._sleep_interruptible(min(self.poll_seconds, 5.0))
                    continue

                if stalled_triggered:
                    self.consecutive_failures += 1
                    self.supervisor_retry_count += 1
                    if self.consecutive_failures > self.max_consecutive_failures:
                        msg = f"Retries exhausted after stall ({self.consecutive_failures} consecutive failures)"
                        self._log("error", msg)
                        self._disable_scheduler_on_halt()
                        self._persist_all(
                            status=STATE_FAILED,
                            blocker_kind="retries_exhausted",
                            blocker_reason=msg,
                            blocker_recoverable=False,
                            last_error=msg,
                            last_checkpoint_at=last_ckpt_iso,
                            build_out_log=out_log,
                            build_err_log=err_log,
                            refresh_task=True,
                        )
                        return 2
                    delay = compute_retry_delay(self.consecutive_failures, jitter_fraction=self.jitter_fraction)
                    next_iso = (
                        datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=delay)
                    ).isoformat()
                    self._persist_all(
                        status=STATE_RETRYING,
                        last_error=f"Stalled build recovered; restarting in {delay:.1f}s",
                        next_retry_at=next_iso,
                        last_checkpoint_at=last_ckpt_iso,
                        build_out_log=out_log,
                        build_err_log=err_log,
                        refresh_task=True,
                    )
                    self._sleep_interruptible(delay)
                    continue

                cls = self._classify_failure(err_log, out_log, rc)
                if cls["state"] == STATE_BLOCKED and not cls["recoverable"]:
                    self._log("error", f"Permanent blocker detected: {cls['error']}")
                    self._disable_scheduler_on_halt()
                    self._persist_all(
                        status=STATE_BLOCKED,
                        blocker_kind=cls["blocker_kind"],
                        blocker_reason=cls["error"],
                        blocker_recoverable=False,
                        last_error=cls["error"],
                        next_retry_at=None,
                        last_checkpoint_at=last_ckpt_iso,
                        build_out_log=out_log,
                        build_err_log=err_log,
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
                    self._persist_all(
                        status=STATE_BLOCKED,
                        blocker_kind=cls["blocker_kind"],
                        blocker_reason=cls["error"],
                        blocker_recoverable=True,
                        last_error=cls["error"],
                        next_retry_at=next_iso,
                        last_checkpoint_at=last_ckpt_iso,
                        build_out_log=out_log,
                        build_err_log=err_log,
                        refresh_task=True,
                    )
                    self._sleep_interruptible(60.0)
                    continue

                self.consecutive_failures += 1
                self.supervisor_retry_count += 1
                if self.consecutive_failures > self.max_consecutive_failures:
                    msg = f"Retries exhausted ({self.consecutive_failures} consecutive failures): {cls['error']}"
                    self._log("error", msg)
                    self._disable_scheduler_on_halt()
                    self._persist_all(
                        status=STATE_FAILED,
                        blocker_kind="retries_exhausted",
                        blocker_reason=msg,
                        blocker_recoverable=False,
                        last_error=cls["error"],
                        next_retry_at=None,
                        last_checkpoint_at=last_ckpt_iso,
                        build_out_log=out_log,
                        build_err_log=err_log,
                        refresh_task=True,
                    )
                    return 2

                delay = compute_retry_delay(self.consecutive_failures, jitter_fraction=self.jitter_fraction)
                next_iso = (
                    datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=delay)
                ).isoformat()
                self._log(
                    "warning",
                    f"Recoverable build failure rc={rc}: {cls['error']} | consecutive_failures={self.consecutive_failures}/{self.max_consecutive_failures} "
                    f"retry_in={delay:.1f}s",
                )
                self._persist_all(
                    status=STATE_RETRYING,
                    last_error=cls["error"],
                    blocker_kind=None,
                    blocker_reason=None,
                    blocker_recoverable=None,
                    next_retry_at=next_iso,
                    last_checkpoint_at=last_ckpt_iso,
                    build_out_log=out_log,
                    build_err_log=err_log,
                    refresh_task=True,
                )
                self._sleep_interruptible(delay)
        finally:
            if self._internal_stop_active and not self.stop_marker_path.exists():
                with contextlib.suppress(OSError):
                    self.build_stop_path.unlink(missing_ok=True)
                self._internal_stop_active = False
            for sig_obj, old_h in prev_handlers:
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(sig_obj, old_h)
            _release_lock(lock_handle)
            close_logger(self.logger)
            self.logger = None


def collect_live_status(
    *,
    config: Path = DEFAULT_CONFIG,
    root: Path | None = None,
    analysis_output: Path = DEFAULT_ANALYSIS_OUTPUT,
    audit_summary_path: Path = DEFAULT_AUDIT_SUMMARY,
    task_name: str = DEFAULT_TASK_NAME,
    use_scheduler: bool = True,
) -> dict:
    config_path = live_path(config)
    resolved_root = _resolve_root_from_config(config_path, root)
    cfg = _load_yaml_safe(config_path)
    totals = _load_expected_totals(cfg, audit_summary_path)
    expected_signature, expected_run_id = _derive_expected_signature_and_run_id(cfg, config_path, resolved_root)

    state_path = resolved_root / SUPERVISOR_STATE_NAME
    progress_path = resolved_root / BUILD_PROGRESS_NAME
    stop_marker_path = resolved_root / SUPERVISOR_STOP_NAME
    build_stop_path = resolved_root / BUILD_STOP_NAME
    supervisor_lock_path = resolved_root / SUPERVISOR_LOCK_NAME
    writer_lock_path = resolved_root / WRITER_LOCK_NAME
    state_sqlite_path = resolved_root / "state.sqlite"

    state = _read_json_safe(state_path, {})
    if not isinstance(state, dict):
        state = {}
    progress = _read_json_safe(progress_path, {})
    if not isinstance(progress, dict):
        progress = {}

    sq = _poll_sqlite_readonly(state_sqlite_path)
    out_log_str = (state.get("paths") or {}).get("build_log_out")
    out_log_p = Path(out_log_str) if out_log_str else _latest_child_logs(resolved_root / "logs")[0]
    markers = _parse_build_stdout_markers(out_log_p)
    complete_on_disk, repro = _is_build_complete_on_disk(resolved_root, expected_signature)

    sup_lock_held = is_lock_held(supervisor_lock_path)
    writer_lock_held = is_lock_held(writer_lock_path)

    sup_meta = state.get("supervisor") if isinstance(state.get("supervisor"), dict) else {}
    sup_pid = sup_meta.get("pid")
    sup_ct = sup_meta.get("create_time")
    sup_alive = bool(sup_lock_held and is_process_alive(sup_pid, sup_ct))
    if sup_lock_held and not sup_alive:
        found_sups = discover_matching_python_processes("build_supervisor.py", config_path, require_action="run")
        if found_sups:
            sup_pid = found_sups[0]["pid"]
            sup_ct = found_sups[0]["create_time"]
            sup_alive = True

    bp_meta = state.get("build_process") if isinstance(state.get("build_process"), dict) else {}
    bp_pid = bp_meta.get("pid")
    bp_ct = bp_meta.get("create_time")
    bp_mode = bp_meta.get("command_mode")
    bp_alive = bool(writer_lock_held and is_process_alive(bp_pid, bp_ct))
    if writer_lock_held and not bp_alive:
        found_bs = discover_matching_python_processes("build.py", config_path)
        if found_bs:
            bp_pid = found_bs[0]["pid"]
            bp_ct = found_bs[0]["create_time"]
            bp_alive = True
            bp_mode = "external"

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
    post = state.get("post_extraction") if isinstance(state.get("post_extraction"), dict) else {}
    stop_requested = stop_marker_path.exists()
    external_stop = build_stop_path.exists() and not bool(state.get("stall_stop_active"))

    inferred_phase, _, _ = _infer_phase_and_exemption(
        sq=sq,
        totals=totals,
        markers=markers,
        root=resolved_root,
        complete_on_disk=complete_on_disk,
        status_hint=raw_sup_status,
    )

    if stop_requested or external_stop:
        effective_status = STATE_USER_PAUSED
    elif complete_on_disk:
        if _post_completion_current(resolved_root, Path(analysis_output), repro.get("run_id")):
            effective_status = STATE_COMPLETE
        elif raw_sup_status == STATE_BLOCKED:
            effective_status = STATE_BLOCKED
        else:
            effective_status = STATE_VERIFYING if sup_alive else STATE_RETRYING
    elif raw_sup_status == STATE_FAILED:
        effective_status = STATE_FAILED
    elif raw_sup_status == STATE_BLOCKED:
        effective_status = STATE_BLOCKED
    elif bp_alive or writer_lock_held:
        effective_status = STATE_EXTRACTING if inferred_phase == PHASE_EXTRACTION else STATE_INGESTING
    elif sup_alive and raw_sup_status in (STATE_READINESS, STATE_RETRYING, STATE_VERIFYING):
        effective_status = raw_sup_status
    elif sup_alive:
        effective_status = STATE_RETRYING
    else:
        effective_status = STATE_RETRYING if sq.get("exists") else STATE_READINESS

    run_id = (
        repro.get("run_id")
        or (f"run_prod_{sq['signature'][:12]}" if sq.get("signature") else None)
        or expected_run_id
        or state.get("run_id")
    )

    tot_inv = int(totals["total_inventoried_sources"])
    exp_src = int(totals["expected_eligible_sources"])
    exp_inst = int(totals["expected_eligible_instances"])
    ing_tot = min(int(sq["ingested_sources_total"]), tot_inv) if tot_inv > 0 else int(sq["ingested_sources_total"])
    ext_inst = min(int(sq["extracted_instances_total"]), exp_inst) if exp_inst > 0 else int(sq["extracted_instances_total"])
    dist_src = min(int(sq["distinct_extracted_sources"]), exp_src) if exp_src > 0 else int(sq["distinct_extracted_sources"])

    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "status": effective_status,
        "persisted_supervisor_status": raw_sup_status,
        "phase": inferred_phase,
        "updated_at": utc_now_iso(),
        "total_inventoried_sources": tot_inv,
        "expected_eligible_sources": exp_src,
        "expected_eligible_instances": exp_inst,
        "ingested_sources_total": ing_tot,
        "distinct_extracted_sources": dist_src,
        "extracted_instances_total": ext_inst,
        "ingestion_percent": min(100.0, round(100.0 * ing_tot / tot_inv, 4)) if tot_inv > 0 else 0.0,
        "source_extraction_percent": min(100.0, round(100.0 * dist_src / exp_src, 4)) if exp_src > 0 else 0.0,
        "extraction_percent": min(100.0, round(100.0 * ext_inst / exp_inst, 4)) if exp_inst > 0 else 0.0,
        "supervisor": {
            "pid": sup_pid if sup_alive else None,
            "create_time": sup_ct if sup_alive else None,
            "alive": sup_alive,
            "started_at": sup_meta.get("started_at") if sup_alive else None,
            "heartbeat_at": sup_meta.get("heartbeat_at"),
        },
        "build_process": {
            "pid": bp_pid if (bp_alive or writer_lock_held) else None,
            "create_time": bp_ct if (bp_alive or writer_lock_held) else None,
            "alive": bp_alive,
            "writer_lock_held": writer_lock_held,
            "started_at": bp_meta.get("started_at") if bp_alive else None,
            "command_mode": bp_mode if bp_alive else None,
        },
        "failures_and_errors": {
            "sqlite_error_count": sq["sqlite_error_count"],
            "recent_errors": sq["recent_errors"],
            "consecutive_failures": int(state.get("consecutive_failures", 0) or 0),
            "supervisor_retry_count": int(state.get("supervisor_retry_count", 0) or 0),
            "stall_restart_count": int(state.get("stall_restart_count", 0) or 0),
            "last_error": state.get("last_error"),
        },
        "throughput": progress.get("throughput") if bp_alive else {
            "images_per_hour": None,
            "instances_per_second": None,
            "rolling_window_seconds": 600.0,
        },
        "estimated_remaining_seconds": progress.get("estimated_remaining_seconds") if bp_alive else None,
        "eta_iso": progress.get("eta_iso") if bp_alive else None,
        "latest_checkpoint": {
            "last_checkpoint_at": state.get("last_checkpoint_at"),
            "latest_source_id": sq["latest_source_id"],
            "latest_instance_id": sq["latest_instance_id"],
            "state_sqlite_bytes": sq["state_sqlite_bytes"],
        },
        "post_extraction": post or {
            "verify_status": "not_started",
            "verify_output_json": str(live_path(analysis_output) / "post_build_verification.json"),
            "geometry_analysis_status": "not_started",
            "geometry_output_dir": str(live_path(analysis_output)),
        },
        "writer_lock_held": writer_lock_held,
        "supervisor_lock_held": sup_lock_held,
        "stop_requested": stop_requested or external_stop,
        "blocker_kind": state.get("blocker_kind"),
        "blocker_reason": state.get("blocker_reason"),
        "blocker_recoverable": state.get("blocker_recoverable"),
        "next_retry_at": state.get("next_retry_at") if sup_alive else None,
        "scheduled_task": sched_info,
        "paths": {
            "config": str(config_path),
            "root": str(resolved_root),
            "analysis_output": str(live_path(analysis_output)),
            "supervisor_state": str(state_path),
            "build_progress": str(progress_path),
            "progress_report": str(resolved_root / PROGRESS_REPORT_NAME),
            "supervisor_log": str(resolved_root / "logs" / SUPERVISOR_LOG_NAME),
            "stop_marker": str(stop_marker_path),
            **(state.get("paths") or {}),
        },
    }


def format_status_human(st: dict) -> str:
    sched = st.get("scheduled_task") or {}
    sup = st.get("supervisor") or {}
    bp = st.get("build_process") or {}
    fe = st.get("failures_and_errors") or {}
    tp = st.get("throughput") or {}
    ckpt = st.get("latest_checkpoint") or {}
    post = st.get("post_extraction") or {}
    last_res = sched.get("last_task_result")
    last_res_str = str(last_res) if isinstance(last_res, int) and not isinstance(last_res, bool) else "n/a"
    lines = [
        f"Run ID               : {st.get('run_id') or 'pending'}",
        f"Status / Phase       : {st['status']} ({st['phase']})",
        f"Ingested Sources     : {st['ingested_sources_total']:,} / {st['total_inventoried_sources']:,} ({st['ingestion_percent']:.2f}%)",
        f"Extracted Sources    : {st['distinct_extracted_sources']:,} / {st['expected_eligible_sources']:,} ({st['source_extraction_percent']:.2f}%)",
        f"Extracted Instances  : {st['extracted_instances_total']:,} / {st['expected_eligible_instances']:,} ({st['extraction_percent']:.2f}%)",
        f"Throughput           : img/hr={tp.get('images_per_hour')}, inst/s={tp.get('instances_per_second')}",
        f"Estimated Remaining  : {_fmt_duration(st.get('estimated_remaining_seconds'))} (eta={st.get('eta_iso') or 'n/a'})",
        f"Retries / Stalls     : consecutive={fe.get('consecutive_failures', 0)}, supervisor={fe.get('supervisor_retry_count', 0)}, stalls={fe.get('stall_restart_count', 0)}, sqlite_errors={fe.get('sqlite_error_count', 0)}",
        f"Latest Checkpoint    : at={ckpt.get('last_checkpoint_at') or 'n/a'} sid={ckpt.get('latest_source_id') or 'n/a'} iid={ckpt.get('latest_instance_id') or 'n/a'} sqlite={int(ckpt.get('state_sqlite_bytes') or 0):,} B",
        f"Last Error           : {fe.get('last_error') or 'none'}",
        f"Next Retry At        : {st.get('next_retry_at') or 'n/a'}",
        f"Writer Lock Held     : {st['writer_lock_held']}",
        f"User Stop Requested  : {st['stop_requested']}",
        f"Supervisor Process   : alive={sup.get('alive')} pid={sup.get('pid')} lock={st['supervisor_lock_held']}",
        f"Build Process        : alive={bp.get('alive')} pid={bp.get('pid')} mode={bp.get('command_mode')}",
        f"Scheduled Task       : {sched.get('name')} registered={sched.get('registered')} state={sched.get('state')} enabled={sched.get('enabled')} last_result={last_res_str}",
        f"Post-Extraction      : verify={post.get('verify_status')} geometry={post.get('geometry_analysis_status')}",
    ]
    if st.get("blocker_reason"):
        lines.append(f"Blocker Reason       : [{st.get('blocker_kind')}] {st['blocker_reason']}")
    return "\n".join(lines)


def _cmd_stop(args) -> int:
    config_path = live_path(args.config)
    root = _resolve_root_from_config(config_path, args.root)
    root.mkdir(parents=True, exist_ok=True)
    stop_marker = root / SUPERVISOR_STOP_NAME
    build_stop = root / BUILD_STOP_NAME

    _save_json_atomic(stop_marker, {"stopped_at": utc_now_iso(), "reason": "user_stop"})
    build_stop.touch()

    if not args.no_scheduler:
        set_scheduled_task_enabled(args.task_name, False)

    base_wait = float(args.stop_timeout)
    grace_wait = 12.0 if base_wait >= 30.0 else 0.0
    deadline = time.monotonic() + base_wait
    max_deadline = deadline + grace_wait
    while True:
        sup_held = is_lock_held(root / SUPERVISOR_LOCK_NAME)
        writer_held = is_lock_held(root / WRITER_LOCK_NAME)
        if not sup_held and not writer_held:
            break
        now_m = time.monotonic()
        if now_m >= max_deadline or (now_m >= deadline and not sup_held):
            break
        time.sleep(0.5)

    st = collect_live_status(
        config=config_path,
        root=root,
        analysis_output=args.analysis_output,
        audit_summary_path=args.audit_summary,
        task_name=args.task_name,
        use_scheduler=not args.no_scheduler,
    )
    if not st["supervisor"]["alive"] and not st["build_process"]["alive"]:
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
            cur.setdefault("build_process", {})["alive"] = False
            _save_json_atomic(state_path, cur)
            st["status"] = STATE_USER_PAUSED
        progress_path = root / BUILD_PROGRESS_NAME
        cur_p = _read_json_safe(progress_path, {})
        if isinstance(cur_p, dict) and cur_p:
            cur_p["status"] = STATE_USER_PAUSED
            cur_p["updated_at"] = utc_now_iso()
            cur_p.setdefault("supervisor", {})["alive"] = False
            cur_p.setdefault("build_process", {})["alive"] = False
            cur_p.setdefault("build_process", {})["writer_lock_held"] = st["writer_lock_held"]
            _save_json_atomic(progress_path, cur_p)
            _save_text_atomic(root / PROGRESS_REPORT_NAME, render_progress_markdown(cur_p))

    print(json.dumps(st, indent=2) if args.json else format_status_human(st))
    return 0


def _cmd_resume(args) -> int:
    config_path = live_path(args.config)
    root = _resolve_root_from_config(config_path, args.root)
    (root / SUPERVISOR_STOP_NAME).unlink(missing_ok=True)
    (root / BUILD_STOP_NAME).unlink(missing_ok=True)

    state_path = root / SUPERVISOR_STATE_NAME
    cur_state = _read_json_safe(state_path, {})
    if isinstance(cur_state, dict) and cur_state:
        if cur_state.get("status") in (STATE_BLOCKED, STATE_USER_PAUSED, STATE_FAILED):
            cur_state["status"] = STATE_RETRYING
        cur_state["stop_requested"] = False
        cur_state["stall_stop_active"] = False
        cur_state["blocker_kind"] = None
        cur_state["blocker_reason"] = None
        cur_state["blocker_recoverable"] = None
        cur_state["last_error"] = None
        cur_state["consecutive_failures"] = 0
        _save_json_atomic(state_path, cur_state)

    progress_path = root / BUILD_PROGRESS_NAME
    cur_prog = _read_json_safe(progress_path, {})
    if isinstance(cur_prog, dict) and cur_prog:
        if cur_prog.get("status") in (STATE_BLOCKED, STATE_USER_PAUSED, STATE_FAILED):
            cur_prog["status"] = STATE_RETRYING
        cur_prog["blocker_kind"] = None
        cur_prog["blocker_reason"] = None
        cur_prog["blocker_recoverable"] = None
        fe = cur_prog.setdefault("failures_and_errors", {})
        fe["consecutive_failures"] = 0
        fe["last_error"] = None
        _save_json_atomic(progress_path, cur_prog)
        _save_text_atomic(root / PROGRESS_REPORT_NAME, render_progress_markdown(cur_prog))

    if not args.no_scheduler:
        ok_en, msg_en = set_scheduled_task_enabled(args.task_name, True)
        if ok_en and not args.no_launch and not is_lock_held(root / SUPERVISOR_LOCK_NAME):
            ok_st, msg_st = start_scheduled_task(args.task_name)
            if not ok_st:
                print(f"WARNING: Unable to start scheduled task {args.task_name}: {msg_st}", file=sys.stderr)
            else:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    if is_lock_held(root / SUPERVISOR_LOCK_NAME):
                        break
                    time.sleep(0.25)
        elif not ok_en and not args.no_launch:
            print(f"WARNING: Scheduled task {args.task_name} not enabled ({msg_en})", file=sys.stderr)

    st = collect_live_status(
        config=config_path,
        root=root,
        analysis_output=args.analysis_output,
        audit_summary_path=args.audit_summary,
        task_name=args.task_name,
        use_scheduler=not args.no_scheduler,
    )
    print(json.dumps(st, indent=2) if args.json else format_status_human(st))
    return 0


def _cmd_start(args) -> int:
    config_path = live_path(args.config)
    root = _resolve_root_from_config(config_path, args.root)
    if (root / SUPERVISOR_STOP_NAME).exists() or (root / BUILD_STOP_NAME).exists():
        print(
            "Build is explicitly paused by persistent stop marker. Run 'resume' to clear stop intent and resume.",
            file=sys.stderr,
        )
        return 2

    cur_state = _read_json_safe(root / SUPERVISOR_STATE_NAME, {})
    if isinstance(cur_state, dict) and cur_state.get("status") in (STATE_BLOCKED, STATE_FAILED):
        if (
            cur_state.get("status") == STATE_FAILED
            or (
                cur_state.get("blocker_kind") not in STORAGE_RECOVERABLE_BLOCKERS
                and cur_state.get("blocker_recoverable") is False
            )
        ):
            print(
                f"Build supervisor is {cur_state.get('status')} ({cur_state.get('blocker_kind')}: {cur_state.get('blocker_reason')}). "
                "Resolve the issue and run 'resume'.",
                file=sys.stderr,
            )
            return 2

    if is_lock_held(root / SUPERVISOR_LOCK_NAME):
        st = collect_live_status(
            config=config_path,
            root=root,
            analysis_output=args.analysis_output,
            audit_summary_path=args.audit_summary,
            task_name=args.task_name,
            use_scheduler=not args.no_scheduler,
        )
        print(json.dumps(st, indent=2) if args.json else format_status_human(st))
        return 0

    if not args.no_scheduler:
        sched = query_scheduled_task(args.task_name)
        if not sched.get("registered"):
            print(
                f"Scheduled task {args.task_name} is not registered. Run scripts/install_build_supervisor.ps1 first.",
                file=sys.stderr,
            )
            return 2
        ok, msg = start_scheduled_task(args.task_name)
        if not ok:
            print(f"Failed to start scheduled task {args.task_name}: {msg}", file=sys.stderr)
            return 1
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if is_lock_held(root / SUPERVISOR_LOCK_NAME):
                break
            time.sleep(0.25)

    st = collect_live_status(
        config=config_path,
        root=root,
        analysis_output=args.analysis_output,
        audit_summary_path=args.audit_summary,
        task_name=args.task_name,
        use_scheduler=not args.no_scheduler,
    )
    print(json.dumps(st, indent=2) if args.json else format_status_human(st))
    return 0


def _cmd_verify(args) -> int:
    config_path = live_path(args.config)
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    issues: list[str] = []
    if not config_path.is_file():
        issues.append(f"Missing config file: {config_path}")
        report = {"config_valid": False, "passed": False, "issues": issues}
        print(json.dumps(report, indent=2))
        return 1

    cfg = _load_yaml_safe(config_path)
    root = _resolve_root_from_config(config_path, args.root)
    python_exe = resolve_python_exe(args.python)

    config_valid = True
    try:
        _validate_c0_config(cfg, root)
    except Exception as exc:
        config_valid = False
        issues.append(f"Config validation failed: {exc}")

    # Smoke passed.json & regression.json (strict C0 provenance; reject C2 proofs)
    smoke_issues = _validate_c0_smoke_proof_and_regression(
        cfg,
        config_path,
        root,
        python_exe=python_exe,
    )
    smoke_valid = len(smoke_issues) == 0
    issues.extend(smoke_issues)

    # readiness.preflight(cfg)
    preflight_ok = True
    verified: dict | None = None
    try:
        from readiness import preflight
        verified = preflight(cfg)
    except Exception as exc:
        preflight_ok = False
        issues.append(f"readiness.preflight failed: {exc}")

    # Storage capacity via estimate_storage
    storage_ready = True
    available_disk_bytes = None
    peak_disk_bytes = None
    remaining_reserve_bytes = None
    has_state_db = (root / "state.sqlite").exists()
    try:
        from capacity import estimate_storage
        est = estimate_storage(cfg, smoke=False, destination=root, annotation_counts=verified)
        available_disk_bytes = int(est["available_disk_bytes"])
        peak_disk_bytes = int(est["peak_simultaneous_disk_bytes"])
        remaining_reserve_bytes = available_disk_bytes - peak_disk_bytes
        if not has_state_db:
            if not est["fits_on_destination"] or remaining_reserve_bytes < int(args.min_free_reserve_bytes):
                storage_ready = False
                issues.append(
                    f"Insufficient disk reserve for fresh start: free={available_disk_bytes:,}, "
                    f"peak={peak_disk_bytes:,}, reserve={remaining_reserve_bytes:,} < {int(args.min_free_reserve_bytes):,}"
                )
    except Exception as exc:
        storage_ready = False
        issues.append(f"Storage estimation failed: {exc}")

    # Signature consistency if resuming state.sqlite
    expected_sig, expected_run_id = _derive_expected_signature_and_run_id(cfg, config_path, root)
    signature_consistent = True
    observed_sig = None
    if has_state_db:
        sq = _poll_sqlite_readonly(root / "state.sqlite")
        if not sq["readable"]:
            signature_consistent = False
            issues.append("Existing state.sqlite is unreadable")
        else:
            observed_sig = sq["signature"]
            if expected_sig is not None and observed_sig != expected_sig:
                signature_consistent = False
                issues.append(f"state.sqlite signature mismatch: {observed_sig} != {expected_sig}")

    # writer.lock vs active Win32_Process consistency (fail closed without auto-clearing locks)
    writer_lock_held = is_lock_held(root / WRITER_LOCK_NAME)
    matching_writers = discover_matching_python_processes("build.py", config_path)
    lock_consistent = True
    if writer_lock_held and not matching_writers:
        lock_consistent = False
        issues.append("writer.lock is held without a matching active build.py Win32_Process (refusing auto-clear)")
    elif not writer_lock_held and matching_writers:
        lock_consistent = False
        issues.append(f"Active build.py pid={matching_writers[0]['pid']} detected while writer.lock is free")

    sched = query_scheduled_task(args.task_name) if not args.no_scheduler else {"registered": False}
    passed = config_valid and smoke_valid and preflight_ok and storage_ready and signature_consistent and lock_consistent
    report = {
        "passed": passed,
        "config_valid": config_valid,
        "smoke_valid": smoke_valid,
        "preflight_ok": preflight_ok,
        "storage_ready": storage_ready,
        "signature_consistent": signature_consistent,
        "lock_consistent": lock_consistent,
        "resuming_existing_db": has_state_db,
        "expected_run_id": expected_run_id,
        "expected_signature": expected_sig,
        "observed_signature": observed_sig,
        "python_exe": str(python_exe),
        "config_path": str(config_path),
        "dataset_root": str(root),
        "available_disk_bytes": available_disk_bytes,
        "peak_simultaneous_disk_bytes": peak_disk_bytes,
        "remaining_reserve_bytes": remaining_reserve_bytes,
        "min_free_reserve_bytes": int(args.min_free_reserve_bytes),
        "writer_lock_held": writer_lock_held,
        "matching_writer_pids": [p["pid"] for p in matching_writers],
        "scheduled_task": sched,
        "issues": issues,
    }
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


def _cmd_logs(args) -> int:
    config_path = live_path(args.config)
    root = _resolve_root_from_config(config_path, args.root)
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
    if args.which in ("build", "all"):
        out_p, err_p = _latest_child_logs(logs_dir)
        if err_p:
            _tail_file(err_p, "Latest Build Stderr")
        if out_p:
            _tail_file(out_p, "Latest Build Stdout")
        if not err_p and not out_p:
            print("=== Build Logs ===\n(no supervisor-managed build logs yet)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["run", "start", "stop", "resume", "status", "verify", "logs", "post-check"],
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--python", type=Path, default=None)
    parser.add_argument("--analysis-output", type=Path, default=DEFAULT_ANALYSIS_OUTPUT)
    parser.add_argument("--v12-analysis-dir", type=Path, default=DEFAULT_V12_ANALYSIS_DIR)
    parser.add_argument("--audit-summary", type=Path, default=DEFAULT_AUDIT_SUMMARY)
    parser.add_argument("--task-name", type=str, default=DEFAULT_TASK_NAME)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--stall-seconds", type=float, default=1800.0)
    parser.add_argument("--stop-timeout", type=float, default=60.0)
    parser.add_argument("--max-consecutive-failures", type=int, default=5)
    parser.add_argument("--min-free-reserve-bytes", type=int, default=MIN_RESERVE_BYTES)
    parser.add_argument("--no-scheduler", action="store_true")
    parser.add_argument("--no-launch", action="store_true")
    parser.add_argument("--skip-post-build", action="store_true")
    parser.add_argument("--max-cycles", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--tail", type=int, default=60)
    parser.add_argument("--which", choices=["supervisor", "build", "all"], default="all")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for key in ("config", "root", "analysis_output", "v12_analysis_dir", "audit_summary", "python"):
        if getattr(args, key) is not None:
            live_path(getattr(args, key))
    if args.skip_post_build:
        parser.error("Production completion requires full post-build verification")

    if args.action == "status":
        st = collect_live_status(
            config=args.config,
            root=args.root,
            analysis_output=args.analysis_output,
            audit_summary_path=args.audit_summary,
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

    sup = BuildSupervisor(
        config=args.config,
        root=args.root,
        python_exe=args.python,
        analysis_output=args.analysis_output,
        v12_analysis_dir=args.v12_analysis_dir,
        audit_summary_path=args.audit_summary,
        task_name=args.task_name,
        poll_seconds=args.poll_seconds,
        stall_seconds=args.stall_seconds,
        stop_timeout=args.stop_timeout,
        max_consecutive_failures=args.max_consecutive_failures,
        min_free_reserve_bytes=args.min_free_reserve_bytes,
        use_scheduler=not args.no_scheduler,
        skip_post_build=args.skip_post_build,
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
            if sup._check_user_stop_intent():
                return 0
            complete, _ = _is_build_complete_on_disk(sup.root, sup._expected_sig)
            if not complete:
                sup._log("error", "Production build is not complete on disk; refusing post-check")
                return 1
            ok = sup.run_post_extraction_pipeline()
            if sup._check_user_stop_intent() or sup._shutdown_requested:
                return 0
            return 0 if ok else 2
        finally:
            _release_lock(lock_handle)
            close_logger(sup.logger)
            sup.logger = None
    return sup.run_forever()


if __name__ == "__main__":
    sys.exit(main())
