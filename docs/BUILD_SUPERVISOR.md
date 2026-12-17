# Persistent ImageNet-1K v1.3 Build Supervisor

## Overview

`scripts/build_supervisor.py` and `scripts/install_build_supervisor.ps1` implement a standalone, persistent, self-recovering supervisor for constructing the production v1.3 datasets (`ImageNet-BBox` and `ImageNet-Instance-Foreground` under schema `1.3.0`, `storage_layout = "native_tight_rect_v1"`, `C2 + D_adapt`) via `src/build.py --config D:/osr_v13.yaml`.

The supervisor runs independently of any AI agent session or interactive terminal through Windows Task Scheduler (`OSR-ImageNet-Build-v13-Supervisor`), targeting:
- **Config**: `D:/osr_v13.yaml`
- **Dataset Root**: `D:/OSR-Datasets-v1.3`
- **Analysis Output**: `D:/OSR-Datasets-v1.3-analysis`

---

## Architecture & Design Guarantees

- **Windows `c10.dll` & Lightweight Daemon Safety**:
  - `build_supervisor.py` keeps top-level imports strictly lightweight (Python stdlib + `PyYAML`), avoiding `torch`, `pyarrow`, and `cv2` imports in the long-lived daemon process.
  - Child processes (`src/build.py`, `scripts/verify_constructed_datasets.py`, `scripts/analyze_geometry.py`) execute under the pinned virtual environment `..\test research\.venv\Scripts\python.exe` (with Task Scheduler running the daemon under sibling `pythonw.exe`, `WorkingDirectory = C:\Users\Aashutosh Raj\Desktop\osr-research`) and `PYTHONPATH` prepended with `src` so `vision`/`torch` always import before `pyarrow` on Windows.
- **Single-Supervisor & Single-Writer Locking**:
  - `D:/OSR-Datasets-v1.3/supervisor.lock`: non-blocking OS exclusive lock guaranteeing at most one supervisor daemon (`exits 0` idempotently if already held).
  - `D:/OSR-Datasets-v1.3/writer.lock`: **never auto-cleared or overridden**. Before launching `src/build.py`, the supervisor checks both `writer.lock` and `Win32_Process` (`cmd_matches_script_and_config` with 8.3 short-path-safe resolution and `GetProcessTimes` creation timestamps), adopting and monitoring any active writer instead of spawning a duplicate.
- **Read-Only Bounded SQLite Polling**:
  - Polls `D:/OSR-Datasets-v1.3/state.sqlite` strictly via `?mode=ro` (`timeout=1.0`, catching transient `sqlite3.OperationalError`) using O(1)/bounded queries (`COUNT(*)`, `MAX(rowid)`, `ORDER BY rowid DESC LIMIT 10`, indexed `COUNT(DISTINCT sid)` cached across unchanged instance counts) — never performing full-table JSON parsing across 594k/672k rows on poll cycles.
- **Exact Count Distinction (`594,546` vs `573,036` vs `672,578`)**:
  - `total_inventoried_sources` (`594,546` from `verified.json` XML counts — matching `state.sqlite` `sources` rows including ~21.5k excluded sources).
  - `expected_eligible_sources` (`573,036` from `D:/OSR-Datasets/inventory/dataset-audit/summary.json`).
  - `expected_eligible_instances` (`672,578` from `D:/OSR-Datasets/inventory/dataset-audit/summary.json`).
  - `run_id` (`run_prod_<12-char-hex>`) is populated from startup by reading `state.sqlite` (`signature` table) or computing the matching provenance signature from `smoke-v1.3/passed.json`, and reconciled with `REPRODUCIBILITY_MANIFEST.json`.

---

## Supervisor State Machine & 4 Phases

### States

| State | Meaning |
| --- | --- |
| `READINESS` | Validating `D:/osr_v13.yaml`, `smoke-v1.3/passed.json`, `smoke-v1.3/regression.json`, `readiness.preflight`, and disk reserve before launching `src/build.py`. |
| `INGESTING` | `src/build.py` is alive and holding `writer.lock` during `original_image_ingestion` (`sources` ingestion and `duplicate_index`). |
| `EXTRACTING` | `src/build.py` is alive and holding `writer.lock` during `foreground_extraction` (HQ-SAM 2 + DINOv2 `C2 + D_adapt`, `ExtractVerify`, `review()`, `audit()`, or SQLite compaction). |
| `VERIFYING` | Extraction is complete on disk (`REPRODUCIBILITY_MANIFEST.json` with `smoke: false` and `counts.failed == 0`, `DATASET_INTEGRITY_REPORT.md` `# Production — checks passed`); running post-extraction verification and geometry analysis. |
| `RETRYING` | Recoverable failure or stall restart waiting for jittered exponential backoff (`15s` → `30s` → `60s` → `120s` → `300s`). |
| `USER_PAUSED` | Persistent user stop marker (`SUPERVISOR_STOP`) is active; supervisor and scheduled task remain disabled until explicit `resume`. |
| `BLOCKED` | Permanent blocker (`blocker_recoverable: false`, disables task, exits `2`) OR temporary storage blocker (`drive_inaccessible` / `insufficient_disk_space`, rechecks every `60s` without unsafe writes). |
| `FAILED` | Consecutive failures exceeded `--max-consecutive-failures` (`5` by default); `blocker_kind = "retries_exhausted"`, scheduled task disabled, exits `2` until explicit `resume`. |
| `COMPLETE` | Post-extraction `verify_constructed_datasets.py --full-pixel-check` and `analyze_geometry.py --reuse-cached-parquet` both passed. |

### Distinguished Phases (`phase` field)

1. `readiness_verification`
2. `original_image_ingestion`
3. `foreground_extraction`
4. `final_dataset_verification`

---

## Retry, Stall Detection, Cooperative Stop, and Signal Cleanup

### Bounded Retry & Backoff Policy

- **Backoff schedule**: `15s` → `30s` → `60s` → `120s` → `300s` with `±15%` jitter (`255–300s` at cap).
- **Progress reset**: Resets `consecutive_failures = 0` whenever `ingested_sources_total` or `extracted_instances_total` advances.
- **Cooperative exit (`STOP_EXIT_CODE = 75`)**: Recognized as a clean checkpointed pause/shutdown, **not** a failure (does not increment `consecutive_failures`).
- **Permanent blockers (halt immediately to `BLOCKED`, disable task, exit `2`)**:
  - `Unsupported storage configuration`, `Invalid schema path`, `Master seed`, `HQ source mismatch`, `Smoke verification required before production`, `Repeat smoke with current configuration`, `Smoke regression required`, `Input mismatch`, `Devkit mismatch`, `Run signature changed`, `Unmanaged dataset at destination`, `Unsafe destination`, `Noncanonical validation archive`, `Unexpected XML inventory`, `Checkpoint SHA-256 mismatch` / weight mismatch.
- **Temporary storage blockers**: `drive_inaccessible` and `insufficient_disk_space` enter `BLOCKED` (`blocker_recoverable: true`) and recheck every `60s`.
- **Bounded retries**: Unexpected failures increment `consecutive_failures`. Once `consecutive_failures > 5` (`--max-consecutive-failures`), the supervisor halts in `FAILED` (`blocker_kind = "retries_exhausted"`), disables `OSR-ImageNet-Build-v13-Supervisor`, updates all progress files, and exits `2` (refusing auto-relaunch until explicit `resume`).

### Stall Detection & Exemptions

- Polls every `30s` (`--poll-seconds`), triggering stall recovery after `1800s` (`--stall-seconds`, 30 minutes) without source/instance progress.
- **Explicitly exempt from stall restarts**: `readiness_verification`, `final_dataset_verification`, `USER_PAUSED`, `BLOCKED`, `FAILED`, `COMPLETE`, and non-extract `src/build.py` phases (`IngestVerify`, `ExtractVerify`, `duplicate_index`, `review`, and `audit`/Parquet/SQLite-compaction detected via stdout markers `IngestVerify`, `ExtractVerify`, `Inferred`, `pairs`/`bands` state, or active `.part` files).
- On confirmed stall, sends cooperative `STOP` first (`--stop-timeout 60s`), terminates only the verified `(pid, create_time)` process if unresponsive, removes the internal `STOP` marker, and retries under bounded backoff.

### Cooperative Stop & OS Shutdown Signal Safety

- **User stop (`stop`)**: Atomically writes `SUPERVISOR_STOP`, touches `STOP`, disables `OSR-ImageNet-Build-v13-Supervisor`, waits up to `stop_timeout` (+ `12s` grace) for `src/build.py` to exit `75` and release `writer.lock`, and records `USER_PAUSED`. Any external `STOP` without `stall_stop_active` is promoted to `SUPERVISOR_STOP` + `USER_PAUSED`.
- **OS shutdown / logoff (`SIGINT` / `SIGTERM` / `SIGBREAK`)**: Touches `STOP` only transiently so `src/build.py` commits its SQLite checkpoint and exits `75`, waits for `writer.lock` release, and **deletes the internal `STOP` sentinel** (provided `SUPERVISOR_STOP` does not exist) before exiting `0`. Task Scheduler (`AtLogOn` + 5-minute trigger) then resumes automatically on next logon/reboot without falsely locking out as `USER_PAUSED`.

---

## Post-Extraction Automation

Once `REPRODUCIBILITY_MANIFEST.json` (`smoke: false`, `counts.failed == 0`) and `DATASET_INTEGRITY_REPORT.md` (`# Production — checks passed`) exist and `writer.lock` is free, `build_supervisor.py` executes sequentially (interruptible on `SUPERVISOR_STOP` / `STOP`):

1. `scripts/verify_constructed_datasets.py --config D:/osr_v13.yaml --full-pixel-check --analysis-dir D:/OSR-Datasets-v1.2-analysis --output-json D:/OSR-Datasets-v1.3-analysis/post_build_verification.json`
   - Verifies `returncode == 0` and `"passed": true`.
2. `scripts/analyze_geometry.py --reuse-cached-parquet --foreground-parquet D:/OSR-Datasets-v1.3/ImageNet-Instance-Foreground/annotations/metadata.parquet --smoke-parquet D:/OSR-Datasets-v1.3/smoke-v1.3/ImageNet-Instance-Foreground/annotations/metadata.parquet --output-dir D:/OSR-Datasets-v1.3-analysis`
   - Verifies `returncode == 0` and `geometry_analysis_summary.json` has `final_buckets_fitted: false` and `class_noise_atlases_published: false`.

---

## Windows Task Scheduler Settings

- **Task Name**: `OSR-ImageNet-Build-v13-Supervisor`
- **Executable**: `C:\Users\Aashutosh Raj\Desktop\test research\.venv\Scripts\pythonw.exe`
- **Working Directory**: `C:\Users\Aashutosh Raj\Desktop\osr-research`
- **Principal**: Current user (`Interactive`, `Limited` / least privilege)
- **Triggers**: `AtLogOn` (`PT0S`) + Periodic 5-minute trigger (`PT0S`, `StopAtDurationEnd = false`)
- **Settings**: `MultipleInstances = IgnoreNew`, `ExecutionTimeLimit = PT0S`, `RestartOnFailure = PT1M` (`RestartCount = 999`), `AllowStartIfOnBatteries`, `DontStopIfGoingOnBatteries`, `DontStopOnIdleEnd`, `StartWhenAvailable`.

---

## Operator Commands (Windows PowerShell)

Run all commands from `C:\Users\Aashutosh Raj\Desktop\osr-research`:

### Pre-Flight Verification
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action verify
```

### Install & Start Scheduled Task
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action install -StartNow
```

### Lock-Free Status
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action status
# Machine-readable JSON:
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action status -Json
```

### Cooperative Stop (Persistent User Pause)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action stop
```

### Resume (Clears Stop Markers & Failure Counters)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action resume
```

### Start (Only When Not Paused/Blocked/Failed)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action start
```

### Inspect Logs
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action logs -Tail 80
```

### Uninstall
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -Action uninstall
```

---

## Output & Progress File Locations

- **Supervisor state**: `D:/OSR-Datasets-v1.3/supervisor_state.json`
- **Machine-readable build progress**: `D:/OSR-Datasets-v1.3/build_progress.json`
- **Human-readable progress report**: `D:/OSR-Datasets-v1.3/PROGRESS_REPORT.md`
- **Supervisor rotating logs**: `D:/OSR-Datasets-v1.3/logs/supervisor.log` (`.1`–`.5` rotations, 5 MiB each)
- **Managed `src/build.py` logs**: `D:/OSR-Datasets-v1.3/logs/build_supervisor_<timestamp>.{out,err}.log`
- **Post-extraction outputs**:
  - `D:/OSR-Datasets-v1.3-analysis/post_build_verification.json`
  - `D:/OSR-Datasets-v1.3-analysis/geometry_analysis_summary.json`
