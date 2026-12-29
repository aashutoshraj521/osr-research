# Persistent ImageNet-1K Download Supervisor

## Overview

`scripts/download_supervisor.py` and `scripts/install_download_supervisor.ps1` implement a standalone, persistent, self-recovering supervisor for acquiring `ILSVRC2012_img_train.tar` (`147,897,477,120` bytes, `70,524` pieces @ `2,097,152` bytes, info hash `a306397ccf9c2ead27155983c254227c0fd938e2`).

The supervisor wraps the existing `scripts/download_torrent.py` workflow (`configs/images.plan.json`, strict-TLS `archive.org` BEP-19 HTTPS web-seed, `allow_peer_wire: false`) and runs independently of any AI agent session or terminal via Windows Task Scheduler (`OSR-ImageNet-Download-Supervisor`).

### Design Guarantees

- **Zero modification of valid checkpoints**: Never truncates verified pieces, never discards valid partials, and never edits `download_manifest.json` directly (only `download_torrent.py` owns `download_manifest.json` and `*.torrent_state.json`).
- **Single-writer & single-supervisor idempotency**:
  - `C:/OSR-Training/acquisition/downloads/supervisor.lock` ensures at most one active supervisor loop.
  - `C:/OSR-Training/acquisition/downloads/writer.lock` (checked before launching) prevents starting a duplicate writer if another `download_torrent.py` process is already active.
- **Separate supervisor state**: Persists live status, speed/ETA, error classification, scheduled task metadata, and post-download verification/audit/inventory status atomically in `C:/OSR-Training/acquisition/downloads/supervisor_state.json`.
- **Resilient `recheck` policy**: Validates partial/state consistency before resume without redundantly rehashing 101+ GB on every transient timeout; invokes `download_torrent.py recheck` automatically only when partial/state mismatch, oversized partial, or piece SHA-1 mismatch requires it, and stops `recheck` immediately on `SUPERVISOR_STOP` / `STOP` (without re-enabling the scheduled task if interrupted during `resume --recheck`).
- **Active-transfer `verify` & shutdown-signal safety**: While `writer.lock` is actively held, `verify` recognizes bounded uncheckpointed buffer growth ahead of `highest_end` (`<= CHECKPOINT_BYTES + piece_length`, `part_size <= expected_bytes`) as `in_flight_uncheckpointed_bytes` (`checkpoint_consistent: true`, exit `0`) and re-reads once on concurrent checkpoint/promotion transitions, while still flagging `partial_needs_recheck` whenever `writer.lock` is free or bounds are violated; scheduled task queries use 64-bit `[int64]$i.LastTaskResult` so `UInt32` HRESULT codes (such as `2147946720` / `0x800710E0` when `IgnoreNew` skips an overlapping trigger) serialize cleanly as integers. Internal shutdown signals (`SIGINT`/`SIGTERM`/`SIGBREAK`) clean up internal `STOP` sentinels after child exit so Task Scheduler / post-reboot recovery resumes automatically unless a genuine user stop (`SUPERVISOR_STOP` or pre-existing `STOP`) was requested.

---

## Previous Interruption Root Cause (`2026-12-13`)

- **Confirmed interruption cause**: Windows Update (`MoUsoCoreWorker.exe`, Windows System Event `User32` ID `1074` at `2026-12-13 01:12:11 IST`) initiated a planned OS restart (`Winlogon` ID `7002` user logoff at `2026-12-13 01:12:14 IST`), 23 seconds after the last 16 MiB checkpoint at `2026-12-13 01:11:48.636 IST` (`2026-12-12T19:41:48.636151+00:00`). Because OS shutdown killed the interactive process externally, Python `KeyboardInterrupt` / `Exception` handlers did not run; OS handle cleanup released `writer.lock`, leaving `download_manifest.json` stale at `"status": "downloading"` with `"last_error": null`.
- **Unconfirmed earlier retries (`retry_count: 28`)**: The manifest accumulated 28 internal retries prior to `2026-12-13 01:11:48 IST`. Because no stdout/stderr logs were captured after `2026-12-09` (`train_20261209-165500.err` ended with `ConnectionError`), the exact cause of each earlier retry is unconfirmed (suspected transient HTTP/socket timeouts or resets).
- **Status reporting fix**: `download_torrent.py status` now reports `writer_lock_held` and `effective_statuses` (`"interrupted"` when manifest claims active transfer while `writer.lock` is free), and `download_supervisor.py status` never reports `DOWNLOADING` unless a live downloader process holds `writer.lock`.

---

## Supervisor State Machine

| State | Meaning |
| --- | --- |
| `DOWNLOADING` | Downloader subprocess is verified alive and holding `writer.lock` with active piece transfer. |
| `WAITING_FOR_NETWORK` | DNS resolution or network reachability probe failed; periodically rechecking without resetting verified progress. |
| `RETRYING` | Recoverable failure (HTTP `408`/`429`/`5xx`, timeout, connection reset, unexpected EOF, crash, or stall restart) waiting for capped exponential backoff. |
| `RECHECKING` | Running `download_torrent.py recheck` to reconcile piece hashes against `.torrent`. |
| `VERIFYING` | Computing whole-archive MD5/SHA-256 + tar validation or running post-download `verify` / `audit_imagenet.py` / `inventory_inputs.py --finalize`. |
| `USER_PAUSED` | Persistent user stop-intent marker (`SUPERVISOR_STOP`) is active; supervisor and scheduled task remain paused until explicit `resume`. |
| `BLOCKED` | Permanent/unsafe blocker (`401`/`403`/`404`/`416`, changed remote length, info-hash mismatch, persistent checksum mismatch, TLS cert failure, invalid config) OR temporary storage blocker (`insufficient_disk_space`, `drive_inaccessible` — rechecked every 60s without unsafe writes). |
| `COMPLETE` | Training archive verified (`147,897,477,120` B, `70,524/70,524` pieces, MD5 `1d675b47d978889d74fa0da5fadfb00e`), promoted to `completed/ILSVRC2012_img_train.tar`, full dataset audit passed, `osr.yaml` written, and `inventory_inputs.py --finalize` completed. |

---

## Retry, Failure Classification, and Stall Policies

### Automatic Retry Policy

- **Transient backoff schedule**: `15s` → `30s` → `60s` → `120s` → `300s` cap, with random jitter (`±15%` below cap, `255–300s` at cap).
- **`Retry-After` compliance**: Respects server `Retry-After` headers (integer seconds or HTTP-date, capped at `3600s`).
- **Progress reset**: Resets consecutive failure backoff to `0` whenever `verified_pieces` advances by at least 1 verified piece.
- **No total retry limit**: Transient network/server/process failures retry indefinitely until completion or explicit `stop`.
- **Permanent vs. recoverable separation**:
  - *Permanent (`BLOCKED`, stops retrying)*: HTTP `401`/`403`/`404`/`410`/`416` or other non-408/429 `4xx`, TLS certificate verification failure, changed remote size/Content-Range, unsafe redirect, info-hash mismatch, persistent piece/archive checksum mismatch, or invalid plan (e.g., enabling peer wire on `ILSVRC2012_img_train.tar`).
  - *Temporary storage (`BLOCKED`, rechecks every 60s without writing)*: Drive inaccessible or insufficient free space (`remaining_growth + 256 MiB` safety margin).

### Stall Detection & Recovery

- Polls every `30s` (`--poll-seconds`).
- Triggers stall recovery after `600s` (`--stall-seconds`) without verified piece progress **only** while actively downloading (`DOWNLOADING` / `RETRYING` / checking), explicitly exempting `VERIFYING`, `RECHECKING`, `WAITING_FOR_NETWORK`, `USER_PAUSED`, `BLOCKED`, and `COMPLETE`.
- Attempts cooperative `STOP` sentinel shutdown first (`--stop-timeout 60s`). Terminates **only** the verified owned downloader process (`pid` + Windows `GetProcessTimes` creation timestamp + resolved `--root` + command-line script match) if cooperative shutdown times out. Never kills unrelated Python processes and never deletes an actively held `writer.lock`.
- **Automatic permanent-block safety**: Permanent blockers (`BLOCKED` with `blocker_recoverable: false`, including `401`/`403`/`416`, changed remote identity, info-hash/persistent checksum mismatch, invalid config, or post-download audit/inventory gate failures) disable `OSR-ImageNet-Download-Supervisor` and block relaunches (`start` exits `2`) until resolved and explicitly cleared with `resume`.
- **Post-promotion crash & stop-preemption safety**: If `download_torrent.py` crashed after promoting `completed/ILSVRC2012_img_train.tar` before flushing `download_manifest.json`, `start`/`recheck` validate the completed archive and finish promotion without redownloading; active `SUPERVISOR_STOP` / `STOP` preempts post-download `verify` / `audit_imagenet.py` / `inventory_inputs.py --finalize` cleanly into `USER_PAUSED` without writing `COMPLETE`.

---

## Windows Task Scheduler & Reboot Recovery

The completed supervisor was unregistered. The settings below apply only to a newly authorized task using a fresh acquisition directory. Keep the verified acquisition manifest read-only.

- **Task Name**: `OSR-ImageNet-Download-Supervisor`
- **Executable**: `.\.venv\Scripts\pythonw.exe` (absolute path, windowless)
- **Working Directory**: `osr-research checkout root`
- **Principal**: Current user (`InteractiveToken`, `Limited` / least privilege, zero stored credentials)
- **Triggers**:
  1. `AtLogOn` for current user (`ExecutionTimeLimit = PT0S`)
  2. Periodic 5-minute recovery trigger (`ExecutionTimeLimit = PT0S`, `StopAtDurationEnd = false`)
- **Settings**: `MultipleInstances = IgnoreNew`, `ExecutionTimeLimit = PT0S` (no 72h cap), `RestartOnFailure = PT1M` (`RestartCount = 999`), `AllowStartIfOnBatteries = true`, `DontStopIfGoingOnBatteries = true`, `DontStopOnIdleEnd = true`, `StartWhenAvailable = true`, `RunOnlyIfNetworkAvailable = false`.
- **Reboot behavior**: Because Windows ARSO (`Automatic Restart Sign-On`) / `AutoAdminLogon` are disabled and no passwords are stored in scripts, after a Windows reboot the task resumes automatically as soon as the user logs back into Windows (`AtLogOn` trigger + 5-minute periodic recovery trigger).

---

## Operator Commands (Windows PowerShell)

Set $downloadRoot, $auditRoot and $acquisitionConfig to separate writable paths in a newly designated C:/OSR-Training/ acquisition workspace. Run from the checkout root.

### Install & Start Scheduled Task
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -DownloadRoot $downloadRoot -AuditOutput $auditRoot -ExternalConfig $acquisitionConfig -Action install -StartNow
```

### Status (Lock-Free Read-Only)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -DownloadRoot $downloadRoot -AuditOutput $auditRoot -ExternalConfig $acquisitionConfig -Action status
# Machine-readable JSON:
& '.\.venv\Scripts\python.exe' -B scripts/download_supervisor.py status --json
```

### Start (Only When Not Explicitly User-Paused)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -DownloadRoot $downloadRoot -AuditOutput $auditRoot -ExternalConfig $acquisitionConfig -Action start
```

### Stop (Persistent User Pause)
Writes `C:/OSR-Training/acquisition/downloads/SUPERVISOR_STOP` and `STOP`, disables the scheduled task, waits for safe process exit and lock release, and preserves all verified checkpoints:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -DownloadRoot $downloadRoot -AuditOutput $auditRoot -ExternalConfig $acquisitionConfig -Action stop
```
*(Note: If the researcher runs `scripts/download_torrent.py stop` directly to touch `STOP`, the supervisor also recognizes that sentinel as an explicit user stop and promotes it to `USER_PAUSED`.)*

### Resume (Clears Persistent User Stop & Resumes Verified Partial)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -DownloadRoot $downloadRoot -AuditOutput $auditRoot -ExternalConfig $acquisitionConfig -Action resume
```

### Verify Configuration, Partial Consistency, and Scheduler
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -DownloadRoot $downloadRoot -AuditOutput $auditRoot -ExternalConfig $acquisitionConfig -Action verify
```

### Inspect Logs
```powershell
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -DownloadRoot $downloadRoot -AuditOutput $auditRoot -ExternalConfig $acquisitionConfig -Action logs -Tail 80
```

### Uninstall or Disable Scheduled Task After Completion
Note that `-Action uninstall` executes `stop` first (which writes `SUPERVISOR_STOP`, transitioning `status` display to `USER_PAUSED`). Once acquisition reaches `COMPLETE`, you can disable or unregister the periodic scheduled task directly without touching `SUPERVISOR_STOP` so `status` continues reporting `COMPLETE`:
```powershell
Disable-ScheduledTask -TaskName 'OSR-ImageNet-Download-Supervisor'
# Or to remove the task entry while preserving COMPLETE status:
Unregister-ScheduledTask -TaskName 'OSR-ImageNet-Download-Supervisor' -Confirm:$false
# Full stop + unregister (sets SUPERVISOR_STOP):
powershell -ExecutionPolicy Bypass -File scripts/install_download_supervisor.ps1 -DownloadRoot $downloadRoot -AuditOutput $auditRoot -ExternalConfig $acquisitionConfig -Action uninstall
```

---

## Log, Checkpoint, and Post-Download Locations

- **Supervisor state**: `C:/OSR-Training/acquisition/downloads/supervisor_state.json`
- **Supervisor rotating logs**: `C:/OSR-Training/acquisition/downloads/logs/supervisor.log` (`.1`–`.5` rotations, 5 MiB each)
- **Managed downloader logs**: `C:/OSR-Training/acquisition/downloads/logs/train_supervisor_<timestamp>.{out,err}.log`
- **Persistent stop marker**: `C:/OSR-Training/acquisition/downloads/SUPERVISOR_STOP`
- **Downloader manifest & partial**:
  - `C:/OSR-Training/acquisition/downloads/download_manifest.json`
  - `C:/OSR-Training/acquisition/downloads/partial/ILSVRC2012_img_train.tar.torrent_state.json`
  - `C:/OSR-Training/acquisition/downloads/partial/ILSVRC2012_img_train.tar.torrent.part`
- **Post-download automation targets** (tracked separately under `post_download` in `supervisor_state.json`):
  1. Promoted archive: `C:/OSR-Training/acquisition/downloads/completed/ILSVRC2012_img_train.tar` (`download_torrent.py verify`)
  2. Full dataset audit (without `--audit-partial`): `C:/OSR-Training/acquisition/inventory/dataset-audit/summary.json` (validates 1,000 train classes, 1,281,167 decoded train images, 50,000 decoded val images, all XML joins, devkit/MD5s)
  3. Current external config: `.cache/acquisition.yaml` (`osr_phase1.yaml` and `acquisition/smoke*` preserved untouched)
  4. Finalized inventory: `C:/OSR-Training/acquisition/inventory/verified.json` (`scripts/inventory_inputs.py --config .cache/acquisition.yaml --finalize`) and durable summary `C:/OSR-Training/acquisition/inventory/post_download_completion.json` (no production approval receipt is auto-generated).
