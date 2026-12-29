# Persistent ImageNet-1K v1.3 (`C0 + D_adapt`) Build Supervisor

## Overview

`scripts/build_supervisor.py` and `scripts/install_build_supervisor.ps1` implement a standalone, persistent, self-recovering supervisor for constructing the production v1.3 datasets (`ImageNet-BBox` and `ImageNet-Instance-Foreground` under schema `1.3.0`, `preprocessing_version = "1.3"`, `storage_layout = "native_tight_rect_v1"`, **`C0 + D_adapt`**, zero DINOv2 during extraction) via `src/build.py --config $buildConfig`.

The supervisor runs independently of any AI agent session or interactive terminal through Windows Task Scheduler (`OSR-ImageNet-Build-v13-C0-Supervisor`), targeting:
- **Config**: `$buildConfig`
- **Dataset Root**: `$buildRoot`
- **Analysis Output**: `$analysisRoot`

---

## Architecture & Design Guarantees

- **Windows `c10.dll` & Lightweight Daemon Safety**:
  - `build_supervisor.py` keeps top-level imports strictly lightweight (Python stdlib + `PyYAML`), avoiding `torch`, `pyarrow`, and `cv2` imports in the long-lived daemon process.
  - Child processes (`src/build.py`, `scripts/verify_constructed_datasets.py`, `scripts/analyze_geometry.py`) execute under the pinned virtual environment `.\.venv\Scripts\python.exe` (with Task Scheduler running the daemon under adjacent `pythonw.exe`, `WorkingDirectory = C:\Users\Aashutosh Raj\Desktop\osr-research`) and `PYTHONPATH` prepended with `src` so `vision`/`torch` always import before `pyarrow` on Windows.
- **Single-Supervisor & Single-Writer Locking**:
  - `$buildRoot/supervisor.lock`: non-blocking OS exclusive lock guaranteeing at most one supervisor daemon (`exits 0` idempotently if already held).
  - `$buildRoot/writer.lock`: **never auto-cleared or overridden**. Before launching `src/build.py`, the supervisor checks both `writer.lock` and `Win32_Process` (`cmd_matches_script_and_config` with 8.3 short-path-safe resolution and `GetProcessTimes` creation timestamps), adopting and monitoring any active writer instead of spawning a duplicate.
- **Strict C0 Provenance, SAM-Only Weights & C2 Proof Rejection**:
  - Validates **only** `EXPECTED_SAM_HASHES` (`sam2.1_hq_hiera_large.pt` at `03b8be4b...`) under C0 — zero DINOv2 weight hashing or model loading occurs.
  - Both `_run_readiness_preflight()` and `verify` enforce `("1.3.0", "1.3", "zstd", "smoke-v1.3-c0", "copy", "C0", "D_adapt")`, `master_seed == 42`, matching `methodology_sha256`, and matching `smoke-v1.3-c0/passed.json` + `smoke-v1.3-c0/regression.json` (`matched == 7`, `zero_dinov2: true`).
  - Explicitly rejects any historical C2 config or smoke proof (`preprocessing_version == "1.2"`, `component_filtering_strategy == "C2"`, DINOv2 hash in `weights`, or `smoke-v1.3` path) as a permanent blocker (`PERMANENT_BLOCKER_MARKERS`).
- **Read-Only Bounded SQLite Polling**:
  - Polls `$buildRoot/state.sqlite` strictly via `?mode=ro` (`timeout=1.0`, catching transient `sqlite3.OperationalError`) using O(1)/bounded queries (`COUNT(*)`, `MAX(rowid)`, `ORDER BY rowid DESC LIMIT 10`, indexed `COUNT(DISTINCT sid)` cached across unchanged instance counts) — never performing full-table JSON parsing across 594k/672k rows on poll cycles.
- **Exact Count Distinction (`594,546` vs `573,036` vs `672,578`)**:
  - `total_inventoried_sources` (`594,546` from `verified.json` XML counts — matching `state.sqlite` `sources` rows including ~21.5k excluded sources).
  - `expected_eligible_sources` (`573,036` from `C:/OSR-Training/acquisition/inventory/dataset-audit/summary.json`).
  - `expected_eligible_instances` (`672,578` from `C:/OSR-Training/acquisition/inventory/dataset-audit/summary.json`).
  - `run_id` (`run_prod_<12-char-hex>`, e.g., `run_prod_717ff824eb8d`) is populated from startup by reading `state.sqlite` (`signature` table) or computing the matching provenance signature (including `component_filtering_strategy`, `boundary_expansion_strategy`, and `methodology_sha256`) from `smoke-v1.3-c0/passed.json`, and reconciled with `REPRODUCIBILITY_MANIFEST.json`.

---

## Supervisor State Machine & 4 Phases

### States

| State | Meaning |
| --- | --- |
| `READINESS` | Validating `$buildConfig`, `smoke-v1.3-c0/passed.json`, `smoke-v1.3-c0/regression.json` (strict C0 provenance; rejecting C2 proofs), `readiness.preflight`, and disk reserve before launching `src/build.py`. |
| `INGESTING` | `src/build.py` is alive and holding `writer.lock` during `original_image_ingestion` (`sources` ingestion and `duplicate_index`). |
| `EXTRACTING` | `src/build.py` is alive and holding `writer.lock` during `foreground_extraction` (HQ-SAM 2 `C0 + D_adapt`, zero DINOv2, `ExtractVerify`, `review()`, `audit()`, or SQLite compaction). |
| `VERIFYING` | Extraction has a valid `construction_complete.json` bound to the expected run signature, compacted checkpoint, exact cohort and hash of the complete artifact snapshot; running independent final verification and geometry analysis. |
| `RETRYING` | Recoverable failure or stall restart waiting for jittered exponential backoff (`15s` → `30s` → `60s` → `120s` → `300s`). |
| `USER_PAUSED` | Persistent user stop marker (`SUPERVISOR_STOP`) is active; supervisor and scheduled task remain disabled until explicit `resume`. |
| `BLOCKED` | Permanent blocker (`blocker_recoverable: false`, disables task, exits `2`) OR temporary storage blocker (`drive_inaccessible` / `insufficient_disk_space`, rechecks every `60s` without unsafe writes). |
| `FAILED` | Consecutive failures exceeded `--max-consecutive-failures` (`5` by default); `blocker_kind = "retries_exhausted"`, scheduled task disabled, exits `2` until explicit `resume`. |
| `COMPLETE` | Full verification and geometry analysis both passed, and their run-bound receipts remain valid. The scheduled task is disabled after successful completion. |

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
  - `Unsupported storage configuration`, `Production runs require C0 + D_adapt`, `Unsupported component_filtering_strategy`, `Unsupported boundary_expansion_strategy`, `C2 smoke proof rejected`, `C0 requires`, `Smoke proof weights mismatch`, `Smoke proof methodology_sha256 mismatch`, `Invalid schema path`, `Master seed`, `HQ source mismatch`, `Smoke verification required before production`, `Repeat smoke with current configuration`, `Smoke regression required`, `Input mismatch`, `Devkit mismatch`, `Run signature changed`, `Unmanaged dataset at destination`, `Unsafe destination`, `Noncanonical validation archive`, `Unexpected XML inventory`, `Final inventory required`, `Checkpoint SHA-256 mismatch`, `Wrong SAM package`.
- **Temporary storage blockers**: `drive_inaccessible` and `insufficient_disk_space` enter `BLOCKED` (`blocker_recoverable: true`) and recheck every `60s`.
- **Bounded retries**: Unexpected failures increment `consecutive_failures`. Once `consecutive_failures > 5` (`--max-consecutive-failures`), the supervisor halts in `FAILED` (`blocker_kind = "retries_exhausted"`), disables `OSR-ImageNet-Build-v13-C0-Supervisor`, updates all progress files, and exits `2` (refusing auto-relaunch until explicit `resume`).

### Stall Detection & Exemptions

- Polls every `30s` (`--poll-seconds`), triggering stall recovery after `1800s` (`--stall-seconds`, 30 minutes) without source/instance progress.
- **Observed production override (2026-12-21)** Pre-inventory annotation staging exceeded the 30-minute limit before the first SQLite source row ([BUG-016](BUG_TRACKER.md)). The registered task used `--stall-seconds 21600` after the false stall. Staging and ingestion completed with this setting. The supervisor disabled the scheduled task after successful verification and geometry analysis on 27 December. See the [production results](PROJECT_STATUS.md#c0--d_adapt-production-complete-and-verified-2026-12-27).
- **Explicitly exempt from stall restarts**: `readiness_verification`, `final_dataset_verification`, `USER_PAUSED`, `BLOCKED`, `FAILED`, `COMPLETE`, and non-extract `src/build.py` phases (`IngestVerify`, `ExtractVerify`, `duplicate_index`, `review`, and `audit`/Parquet/SQLite-compaction detected via stdout markers `IngestVerify`, `ExtractVerify`, `Inferred`, `pairs`/`bands` state, or active `.part` files).
- On confirmed stall, sends cooperative `STOP` first (`--stop-timeout 60s`), terminates only the verified `(pid, create_time)` process if unresponsive, removes the internal `STOP` marker, and retries under bounded backoff.

### Cooperative Stop & OS Shutdown Signal Safety

- **User stop (`stop`)**: Atomically writes `SUPERVISOR_STOP`, touches `STOP`, disables `OSR-ImageNet-Build-v13-C0-Supervisor`, waits up to `stop_timeout` (+ `12s` grace) for `src/build.py` to exit `75` and release `writer.lock`, and records `USER_PAUSED`. Any external `STOP` without `stall_stop_active` is promoted to `SUPERVISOR_STOP` + `USER_PAUSED`.
- **OS shutdown / logoff (`SIGINT` / `SIGTERM` / `SIGBREAK`)**: Touches `STOP` only transiently so `src/build.py` commits its SQLite checkpoint and exits `75`, waits for `writer.lock` release, and **deletes the internal `STOP` sentinel** (provided `SUPERVISOR_STOP` does not exist) before exiting `0`. Task Scheduler (`AtLogOn` + 5-minute trigger) then resumes automatically on next logon/reboot without falsely locking out as `USER_PAUSED`.

---

## Post-Extraction Automation

After the builder verifies publication and compacts SQLite, it atomically publishes `construction_complete.json` while still holding `writer.lock`. The receipt binds the production signature, reproducibility manifest and content hashes of all durable dataset artifacts (including source and PNG payloads). The exact eligible cohort is enforced before publishing. Missing or mismatched evidence returns construction to recovery. After the writer releases its lock, `build_supervisor.py` validates the receipt and executes sequentially (interruptible on `SUPERVISOR_STOP` / `STOP`):

1. `scripts/verify_constructed_datasets.py --config $buildConfig --full-pixel-check --analysis-dir C:/OSR-Training/analysis/v1.2 --output-json $analysisRoot/post_build_verification.json`
   - Verifies every source against the canonical archive and original annotation, the official class mapping, the independent audited IDs, and all packed masks, foreground pixels, annotation/instance identity and C0 metadata. Separates valid empty-mask rejection from missing/failed extraction. Uses an atomic JSON receipt bound to the construction receipt, expected run ID and verifier implementation. The independent I/O-intensive verification has a 24-hour timeout.
2. `scripts/analyze_geometry.py --reuse-cached-parquet --foreground-parquet $buildRoot/ImageNet-Instance-Foreground/annotations/metadata.parquet --smoke-parquet $buildRoot/smoke-v1.3-c0/ImageNet-Instance-Foreground/annotations/metadata.parquet --output-dir $analysisRoot`
   - Verifies `returncode == 0` and `geometry_analysis_summary.json` has `final_buckets_fitted: false` and `class_noise_atlases_published: false`. Atomically emits `post_build_complete.json` binding verification and geometry summary hashes. On restart, persisted status alone cannot skip either stage. Cached evidence must still match the construction and current verifier/geometry implementation.

---

## Windows Task Scheduler Settings

The completed task was unregistered. For an authorized new task, select a fresh destination and generate matching smoke evidence.

- **Task Name**: `OSR-ImageNet-Build-v13-C0-Supervisor`
- **Executable**: `.\.venv\Scripts\pythonw.exe`
- **Working Directory**: `C:\Users\Aashutosh Raj\Desktop\osr-research`
- **Principal**: Current user (`Interactive`, `Limited` / least privilege)
- **Triggers**: `AtLogOn` (`PT0S`) + Periodic 5-minute trigger (`PT0S`, `StopAtDurationEnd = false`)
- **Settings**: `MultipleInstances = IgnoreNew`, `ExecutionTimeLimit = PT0S`, `RestartOnFailure = PT1M` (`RestartCount = 999`), `AllowStartIfOnBatteries`, `DontStopIfGoingOnBatteries`, `DontStopOnIdleEnd`, `StartWhenAvailable`.

---

## Operator Commands (Windows PowerShell)

Run from the osr-research checkout on main. Supply the local YAML copied from configs/production.yaml, the exact fresh destination under C:/OSR-Training/builds/ and a dedicated analysis directory under C:/OSR-Training/analysis/. Set $buildConfig, $buildRoot and $analysisRoot to those paths before invoking the installer.

### Pre-Flight Verification
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -ConfigPath $buildConfig -DatasetRoot $buildRoot -AnalysisOutput $analysisRoot -Action verify
```

### Installation for a separately authorized build
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -ConfigPath $buildConfig -DatasetRoot $buildRoot -AnalysisOutput $analysisRoot -Action install
```

### Lock-Free Status
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -ConfigPath $buildConfig -DatasetRoot $buildRoot -AnalysisOutput $analysisRoot -Action status
# Machine-readable JSON:
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -ConfigPath $buildConfig -DatasetRoot $buildRoot -AnalysisOutput $analysisRoot -Action status -Json
```

### Cooperative Stop (Persistent User Pause)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -ConfigPath $buildConfig -DatasetRoot $buildRoot -AnalysisOutput $analysisRoot -Action stop
```

### Resume (Clears Stop Markers & Failure Counters)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -ConfigPath $buildConfig -DatasetRoot $buildRoot -AnalysisOutput $analysisRoot -Action resume
```

### Start (Only When Not Paused/Blocked/Failed)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -ConfigPath $buildConfig -DatasetRoot $buildRoot -AnalysisOutput $analysisRoot -Action start
```

### Inspect Logs
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -ConfigPath $buildConfig -DatasetRoot $buildRoot -AnalysisOutput $analysisRoot -Action logs -Tail 80
```

### Uninstall
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_build_supervisor.ps1 -ConfigPath $buildConfig -DatasetRoot $buildRoot -AnalysisOutput $analysisRoot -Action uninstall
```

---

## Output & Progress File Locations

- **Supervisor state**: `$buildRoot/supervisor_state.json`
- **Machine-readable build progress**: `$buildRoot/build_progress.json`
- **Human-readable progress report**: `$buildRoot/PROGRESS_REPORT.md`
- **Supervisor rotating logs**: `$buildRoot/logs/supervisor.log` (`.1`–`.5` rotations, 5 MiB each)
- **Managed `src/build.py` logs**: `$buildRoot/logs/build_supervisor_<timestamp>.{out,err}.log`
- **Post-extraction outputs**:
  - `$buildRoot/construction_complete.json`
  - `$analysisRoot/post_build_verification.json`
  - `$analysisRoot/geometry_analysis_summary.json`
  - `$analysisRoot/post_build_complete.json`
