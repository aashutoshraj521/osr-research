# OSR Research — Session Recovery & Phase 2 Audit

## 2026-12-28 · Windows runtime recovery

The clean baseline `5d50b02` matched `origin/main`. Four modified files and four new files covered queue preflight, pilot tools, approval drafts, geometry and noise defaults. The recovered pilot entry point lacked an explicit execution check. The focused suite also exposed stale SigLIP 2 source references and duplicate temporary directory creation in the supervisor fixture. See [BUG-027–030](BUG_TRACKER.md) for the repairs and [project status](PROJECT_STATUS.md) for the 112-test verification. The existing NVMe receipt matched the live study.

## 2026-12-17 · v1.3 Readiness, Build Supervisor & Feature-Contract Recovery Audit

- **Audit Date (UTC)**: `2026-12-17`
- **Audited Baseline**: `HEAD == origin/main == 76dff1bc733c09f77fe26af124ea98e2930a8109`
- **Recovered Uncommitted / Untracked Tree**: `33` modified tracked files and `9` untracked files (`scripts/build_supervisor.py`, `scripts/install_build_supervisor.ps1`, `docs/BUILD_SUPERVISOR.md`, `tests/test_build_supervisor.py`, `scripts/qc_sample_v13.py`, `scripts/benchmark_v13.py`, `scripts/verify_resnet50_smoke_v13.py`, `docs/storage/regression_v13.json`, `tests/test_v13_recovery.py`, plus M1 `semantic_analysis.py` feature-contract fixes and v1.3 schema `1.3.0` / `native_tight_rect_v1` pipeline updates).
- **Policy**: Follows `docs/AGENT_WORKFLOW.md` §4 (defect-preservation rule). Zero fallback, synthetic, or partial metrics were introduced; frozen `src/*.py` preprocessing logic (`C2 + D_adapt`, `master_seed: 42`, `smoke-v1.3/passed.json` source hashes) and historical baselines (`D:/osr_phase1.yaml`, `D:/osr.yaml`, `D:/osr_v12.yaml`, `D:/OSR-Datasets/smoke*`, `D:/OSR-Datasets-v1.2/smoke-v1.2`, `D:/OSR-Datasets/downloads/completed/`) were preserved untouched.

### Factual Defects Discovered and Resolved / Enforced

1. **`scripts/verify_resnet50_smoke_v13.py` historical square-artifact parity gap (Resolved)**:
   - *Observed defect*: `scripts/verify_resnet50_smoke_v13.py` initially checked only internal `smoke-v1.3` parity without comparing against historical square `D:/OSR-Datasets-v1.2/smoke-v1.2` (`schema_version = "1.2.0"`).
   - *Resolution*: Added a read-only parity check against `D:/OSR-Datasets-v1.2/smoke-v1.2` verifying exact unpadded foreground RGB/mask equality (`im[pad_top:pad_top+crop_h, pad_left:pad_left+crop_w]`) and `DynamicDataset` `"E4"` / `"foreground"` tensor parity across schema `1.3.0` and `1.2.0` (failing closed if missing or mismatched). Re-verified on `smoke-v1.3` (`run_smoke_0e741ed4226c`): `legacy_square_parity_passed: true`, `all_e3_e4_e5_parity_passed: true`, `56` matched cases across 8 epochs, `exit 0`.
2. **`tests/test_build_supervisor.py` and `tests/test_download_supervisor.py` `sys.path` package shadowing (Resolved)**:
   - *Observed defect*: Both test modules inserted `scripts/` at `sys.path[0]`, causing `scripts/convnextv2.py` and `scripts/dinov3.py` to shadow `src/convnextv2/` and `src/dinov3/` during canonical `unittest discover -s tests -v`, producing `7` import/package-shadowing errors out of `172` discovered tests prior to repair.
   - *Resolution*: Reordered `sys.path` in those two test files so `src/` precedes `scripts/` (leaving `src/` and `scripts/` untouched). Re-running canonical `unittest discover -s tests -v` (`PYTHONPATH='src;tests'`) passed **`202/202`** tests across all `21` test modules in `321.271s` (`wall 331.891s`, `0` failures, `0` errors, `0` skips).
3. **`scripts/benchmark_v13.py` GPU-hour budget gate failure (Enforced Hard Halt at R3.8)**:
   - *Observed measurement*: Across `128` real sources (`116` train + `12` val) and `147` nonempty boxes on `NVIDIA RTX 4000 Ada Generation` (zero fallback/synthetic/partial metrics), `scripts/benchmark_v13.py` measured `dinov2_features_s = 171.5978s` (`filter_mask_total_s = 176.1387s`, `extract_total_s = 195.2096s`), projecting `1,023,233.2s` = **`284.23` GPU hours** for full production (`573,036` sources / `672,578` boxes) — exceeding the `125.0` GPU-hour launch gate (`gpu_hours_within_budget: false`, `gate_passed: false`, `exit 1`). Disk reserve passed (`159.91 GB` steady / `199.69 GB` peak, leaving `631,929,726,807` B [`~631.93 GB`] free reserve >= `100 GiB` [`107,374,182,400` B], `free_reserve_ok: true`).
   - *Enforcement*: Production launch (`OSR-ImageNet-Build-v13-Supervisor`) was **HALTED** at the R3.8 gate (not registered or started; `0` active Python processes; `D:/OSR-Datasets/downloads/writer.lock` and `D:/OSR-Datasets-v1.3/smoke-v1.3/writer.lock` free).

### Non-Blocking Operational Observation

- In `scripts/build_supervisor.py`, a transient SQLite `> 1.0s` read lock on `state.sqlite` (`?mode=ro`, `timeout=1.0`, catching `sqlite3.OperationalError`) returns `0` progress counts for that single poll cycle (`30s` cadence); stall detection (`1800s` threshold) is unaffected.

---

- **Audit Date (UTC)**: `2026-12-09`
- **Audited HEAD**: `c48bb8879f674ad4d568a5bb6d6ebe93d28fc064` (`c48bb88`, matching `origin/main` at audit start)
- **Scope**: Read-only verification and recovery audit of Phase 2 / Phase 2C work (`1e7ca10`, `e28567b`, `c48bb88`), acquisition manifests, archive integrity, software tests, active processes, disk capacity, and baseline preservation.
- **Policy**: Zero recovered code, configs, or tests were modified during this audit; all observed limitations and incomplete items are recorded factually below.

---

## 1. Status Taxonomy

Every significant Phase 2 and recent-session task below is assigned strictly one of the six allowed status labels:

- `VERIFIED_COMPLETE`
- `COMPLETE_UNVERIFIED`
- `IN_PROGRESS`
- `PARTIALLY_IMPLEMENTED`
- `NOT_STARTED`
- `BLOCKED`

---

## 2. Phase 2 & Recent-Session Task Audit Matrix

| # | Task / Deliverable | Status Label | Evidence Summary (Observed `2026-12-09`) |
| --- | --- | --- | --- |
| 1 | **Large JPEG archive acquisition preparation** (`configs/images.plan.json`, script hardening, `.torrent` acquisition) | `VERIFIED_COMPLETE` | Added in `1e7ca10`. `configs/images.plan.json` defines exact `expected_bytes == maximum_bytes`, MD5s, info hashes, `require_tls: true`, `require_range_resume: true`, `allow_small_whole: false`, and resource allowlists while preserving `configs/annotations.plan.json`. Both `.torrent` descriptors exist under `D:\OSR-Datasets\downloads\torrents\` (`64,933` B val; `1,410,941` B train). |
| 2 | **Provider availability & compatibility probing** (`image-net.org`, `academictorrents.com`, `tracker.opentrackr.org`, `archive.org`, `s3.amazonaws.com`) | `VERIFIED_COMPLETE` | Recorded in `1e7ca10` / `docs/DOWNLOADS.md`: `image-net.org` DNS resolved (`171.64.68.16:443`, `64:ff9b::ab40:4410:443`) with `HEAD` timeout (`24.031s`); val `.torrent` had 0 approved HTTPS web-seeds (2 plaintext `http://www.image-net.org/...`, 1 `s3.amazonaws.com` rejected/403); train `.torrent` had 1 approved `archive.org` HTTPS web-seed returning HTTP `206` (`dn720002.ca.archive.org`, `bytes 0-0/147897477120`); trackers `academictorrents.com` (HTTPS) and `tracker.opentrackr.org` (UDP) reachable. |
| 3 | **Download recovery verification** (live `start` → `stop` → `status` → `recheck`, `writer.lock` concurrency guard) | `VERIFIED_COMPLETE` | Verified in `1e7ca10` (loopback tests in `tests/test_download.py` + live bounded BEP-3 recovery preserving `1/3217` pieces / `2,097,152` B on `ILSVRC2012_img_val.tar` and live `writer.lock` rejection `"Another writer holds this directory"`). Confirmed `50/50` unit/integration tests pass in read-only audit (`105.353s`). |
| 4 | **Validation JPEG archive acquisition & verification** (`ILSVRC2012_img_val.tar`) | `VERIFIED_COMPLETE` | Completed in `e28567b` (`3,217/3,217` pieces via `torrent_peer_wire`, `retry_count: 1`). Re-verified read-only on `2026-12-09`: `6,744,924,160` B, MD5 `29b22e2961454d5413ddabcf34fc5622`, SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`, `50,000` tar file members, `50,000` unique IDs (`ILSVRC2012_val_00000001..00050000.JPEG`), `50,000/50,000` Pillow `Image.verify()` + RGB decode pass, `0` warnings, `0` failures; `download_torrent.py verify` exited `0`. |
| 5 | **Training JPEG archive acquisition** (`ILSVRC2012_img_train.tar`, `147,897,477,120` B) | `IN_PROGRESS` | Handed off in `c48bb88` and registered in `download_manifest.json` (`status: "initialized"`, `acquisition_method: "torrent_webseed"`, `verified_pieces: 0/70524`, `current_bytes: 0`, `expected_bytes: 147,897,477,120`, `webseed_hosts: ["archive.org"]`, `tracker_probe` populated from PID 8580 attempt). Partial file `ILSVRC2012_img_train.tar.torrent.part` is `0` B actual / `0` B NTFS allocation; `0` bytes downloaded so far; awaiting researcher standalone PowerShell execution. |
| 6 | **Persistent acquisition state** (`download_manifest.json`, `*.torrent_state.json`, `writer.lock`, `logs/`) | `VERIFIED_COMPLETE` | `download_manifest.json` (`4,198` B, updated `2026-12-09T07:59:35Z`) and all 3 `*.torrent_state.json` bitmask files (`637/637` bbox, `3217/3217` val, `0/70524` train) are mutually consistent; `writer.lock` is `0` B and unlocked; 6 log files under `D:\OSR-Datasets\downloads\logs\` accounted for (`val_20261209-101427.out` verified; `train_20261209-132859.{out,err}` `0` B). |
| 7 | **Archive integrity & Phase 1 offline inventory checks** (`devkit`, `bbox_train_v2`, `img_val`, offline `inventory/*.json`) | `VERIFIED_COMPLETE` | Read-only checks exited `0` on all 3 completed archives (`ILSVRC2012_devkit_t12.tar.gz`: `2,568,145` B, MD5 `fa75699e90414af021442c21a62c3abf`, SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953`, `18` members/`15` files/`0` unsafe; `ILSVRC2012_bbox_train_v2.tar.gz`: `20,861,852` B, MD5 `9271167e2176350e65cfe4e546f14b17`, SHA-256 `395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7`, `637/637` torrent pieces; `ILSVRC2012_img_val.tar`: 50,000/50,000 JPEGs + `3,217/3,217` pieces). Offline `D:\OSR-Datasets\inventory\` (`train.json`, `validation.json`, `candidates.json`, `class_distribution.csv`, `STORAGE_ESTIMATE.json`) intact; `verified.json` absent pending `--finalize`. |
| 8 | **Standalone download process handling & clean idle state** | `VERIFIED_COMPLETE` | `c48bb88` documented runner job-object termination of detached `Start-Process` (`PID 8580`) and exact standalone PowerShell commands (`docs/DOWNLOADS.md`, `docs/PROJECT_STATUS.md`). Idle audit confirmed **0** active Python processes (`Get-CimInstance Win32_Process`), `writer.lock` free (`0` B), and `D:` free capacity `979,774,304,256` B (`979.77 GB` / `912.49 GiB`). |
| 9 | **Newly implemented software & tests** (`1e7ca10`: `src/storage.py`, `scripts/download_*.py`, `scripts/inventory_inputs.py`, `tests/test_*.py`) | `VERIFIED_COMPLETE` | Full repository suite `python -m unittest discover -s tests -v` passed **50/50** tests in `105.353s` (`OK`, exit `0`), covering 64-bit offsets > 4 GiB, BEP-19/BEP-3 recovery, `writer.lock`, `images.plan.json` contract, `verify_validation_archive`, and Phase 1/pipeline checks. |
| 10 | **Methodology v1.2 & historical output preservation** | `VERIFIED_COMPLETE` | `docs/IMPLEMENTATION_RECORD.md` unmodified since `4068fab` (`2026-12-08`); `docs/smoke/*` unmodified since `6fa8be1` (`2026-12-07`); `docs/storage/*` unmodified since `4c94b56`/`fe0d36e` (`2026-12-08`); `D:\OSR-Datasets\{smoke,smoke-v1.1,smoke-v1.2,capacity-v1.2,devkit,inventory}` preserved; the historical validation tar (`6,744,924,160` B, mtime `2026-12-04T04:45:07Z`) and `ILSVRC2012_bbox_val_v3.tgz` (`2,221,290` B) untouched. |
| 11a | **Inventory finalization & config pointer update** (`D:\osr_phase1.yaml` `validation_archive` update + `inventory_inputs.py --finalize`) | `BLOCKED` | Blocked on completion and verification of `ILSVRC2012_img_train.tar` (`147,897,477,120` B). Both `D:\osr_phase1.yaml` and `configs/production.yaml` still point `validation_archive` to the historical validation tar and `verified_inventory: null`. |
| 11b | **Phase 3 dataset construction** (smoke/regression with finalized config, production `ImageNet-BBox` & `ImageNet-Instance-Foreground` build, final audit) | `BLOCKED` | Blocked by Task 5 (`ILSVRC2012_img_train.tar` download) and Task 11a (`--finalize` / `verified.json`). |
| 11c | **Downstream `E1`–`E5` training & ablation experiments** (`docs/EXPERIMENT_PLAN.md`) | `NOT_STARTED` | Not started and explicitly out of scope; awaits Task 11b permanent datasets and final methodological review of synthetic noise distribution, sampling policy, evaluation transforms, and sample-matching strategy. |

---

## 3. Four-Way Resource, Allocation, Downloaded-Byte, and Verification Breakdown

| Resource & Location | (1) Incomplete Downloads | (2) Allocated File Sizes (Actual / NTFS Alloc) | (3) Verified Downloaded Bytes (`current_bytes` / Piece Checks) | (4) Fully Verified Resources |
| --- | --- | --- | --- | --- |
| **`ILSVRC2012_devkit_t12.tar.gz`** (`D:\OSR-Datasets\downloads\completed\ILSVRC2012_devkit_t12.tar.gz`) | None (`status: "complete"`, `acquisition_method: "local_register"`) | `2,568,145` B on disk (completed file; no `.part` file) | `2,568,145` / `2,568,145` B (100.00%, whole-file registered) | **YES** — Exact `2,568,145` B; MD5 `fa75699e90414af021442c21a62c3abf`; SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953`; `18` tar members (`15` files, `3` dirs, `0` unsafe); `meta.mat` + ground truth extracted & verified under `D:\OSR-Datasets\devkit\data\`. |
| **`ILSVRC2012_bbox_train_v2.tar.gz`** (`D:\OSR-Datasets\downloads\completed\ILSVRC2012_bbox_train_v2.tar.gz`) | None (`status: "complete"`, `acquisition_method: "torrent_webseed"`) | `20,861,852` B on disk (completed file; `.torrent_state.json` `1,508` B) | `20,861,852` / `20,861,852` B (`637/637` pieces @ `32,768` B SHA-1 verified) | **YES** — Exact `20,861,852` B; MD5 `9271167e2176350e65cfe4e546f14b17`; SHA-256 `395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7`; `download_torrent.py verify` passed (`0`); `544,546` XMLs inventoried. |
| **`ILSVRC2012_img_val.tar`** (`D:\OSR-Datasets\downloads\completed\ILSVRC2012_img_val.tar`) | None (`status: "complete"`, `acquisition_method: "torrent_peer_wire"`, `.torrent.part` promoted/removed) | `6,744,924,160` B on disk (completed file; `.torrent_state.json` `4,111` B) | `6,744,924,160` / `6,744,924,160` B (`3,217/3,217` pieces @ `2,097,152` B SHA-1 verified) | **YES** — Exact `6,744,924,160` B; MD5 `29b22e2961454d5413ddabcf34fc5622`; SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`; `50,000` tar members, `50,000` unique IDs, `50,000/50,000` Pillow RGB JPEGs decoded (`0` warnings, `0` failures); `inventory_inputs.py --verify-validation-archive` & `download_torrent.py verify` passed. |
| **`ILSVRC2012_img_train.tar`** (`D:\OSR-Datasets\downloads\partial\ILSVRC2012_img_train.tar.torrent.part`) | **Incomplete** (`status: "initialized"`, `0/70,524` pieces verified; `70,524` pieces / `147,897,477,120` B remaining) | `0` B actual size / `0` B NTFS allocation (`GetCompressedFileSizeW` = `0`); `.torrent_state.json` `71,344` B (`70,524` `'0'` bits) | `0` / `147,897,477,120` B (`0` pieces verified; `verified_sha256: null`) | **NO** — Not yet downloaded or verified; `completed\ILSVRC2012_img_train.tar` does not exist. |
| **Historical validation tar** (read-only baseline; untouched) | Not an active download; historical damaged archive (`8` unreadable JPEG members, checksum mismatch) | `6,744,924,160` B actual size / `6,744,924,160` B NTFS allocation (mtime `2026-12-04T04:45:07.943534Z`) | N/A (external historical artifact outside `D:\OSR-Datasets\downloads\`) | **NO (Damaged Baseline)** — Failed JPEG & reference MD5 checks in Phase 0/1; preserved untouched for provenance only; superseded by `D:\OSR-Datasets\downloads\completed\ILSVRC2012_img_val.tar`. |

*(Note: Historical `C:/OSR-Training/acquisition/external/ILSVRC2012_bbox_val_v3.tgz` also remains untouched at `2,221,290` B actual / `2,221,290` B NTFS allocation, MD5 `f4cd18b5ea29fe6bbea62ec9c20d80f0`, mtime `2026-12-03T14:33:59+05:30`.)*

---

## 4. Measured Software, Archive, Disk, and Process Verification Results

### 4.1 Software Test Suite (`1e7ca10`–`c48bb88`)
- **Command**: `& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v`
- **Result**: `Ran 50 tests in 116.616s` — **`OK`** (exit code `0`, independently re-verified post-sync on `98a2660`; baseline pre-edit run on `c48bb88` passed 50/50 in `105.353s`).
  - `tests/test_archives.py`: 2 passed
  - `tests/test_download.py`: 22 passed
  - `tests/test_phase1_acceptance.py`: 3 passed
  - `tests/test_phase2c_images.py`: 5 passed
  - `tests/test_pipeline.py`: 18 passed

### 4.2 Lock-Free Status & Individual Archive Checks
- `scripts/download_torrent.py status` → exited `0` (3 `"complete"`, 1 `"initialized"`).
- `scripts/download_imagenet.py status` → exited `0`.
- `scripts/inventory_inputs.py --verify-validation-archive D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar` → exited `0` (`50,000` tar member files, `50,000` unique IDs, `50,000` verified JPEGs, `0` decoder warnings, `decode_failures: []`).
- `scripts/download_torrent.py verify --plan configs/images.plan.json --torrent D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_val.tar-5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5.torrent --expected-info-hash 5d6d0df7ed81efd49ca99ea4737e0ae5e3a5f2e5` → exited `0` (`3,217/3,217` pieces verified).
- `scripts/download_torrent.py verify --plan configs/annotations.plan.json --torrent D:/OSR-Datasets/downloads/torrents/ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent --expected-info-hash 28202f4f8dde5c9b26d406f5522f8763713e605b` → exited `0` (`637/637` pieces verified).
- Read-only devkit verification (`tarfile` + MD5/SHA-256) → exited `0` (`2,568,145` B, `18` members = `15` files + `3` dirs, `0` unsafe members).

### 4.3 Disk Capacity, Active Processes, and Git Hygiene
- **Drive `D:`**: Free `979,774,304,256` B (`979.77 GB` / `912.49 GiB`), Used `20,412,006,400` B. Fits the reconciled `325.46 GB` streaming peak (`STORAGE_ESTIMATE.json`) with `>654 GB` margin even before considering already-completed `ILSVRC2012_img_val.tar` (`6.74 GB`).
- **Active Python / downloader processes**: **0** running (`Get-CimInstance Win32_Process -Filter "name like '%python%'"` returned empty).
- **Writer lock**: `D:\OSR-Datasets\downloads\writer.lock` = `0` B, unlocked (mtime `2026-12-08T10:53:40+05:30`).
- **Git pre-edit baseline**: `main` at `c48bb8879f674ad4d568a5bb6d6ebe93d28fc064` == `origin/main`, clean working tree, `git diff --check` exit `0`.

---

## 5. Summary of Recovered Implementation (`fe0d36e..c48bb88`)

1. **`1e7ca10` (Phase 2C Checkpoint 1)**:
   - Added `configs/images.plan.json` (preserving `configs/annotations.plan.json`).
   - Hardened `scripts/download_imagenet.py` (single-pass `digests()`, `CHECKPOINT_BYTES = 16 MiB`, resource-specific host/redirect allowlists with `urljoin`, Windows `PermissionError` retry on `save()`/`_read_json_retry()`, incomplete torrent guard in `run`, pre-promotion `verify_jpegs` hook).
   - Hardened `scripts/download_torrent.py` (O(1) `verified_bytes_from_bitmask()`, 16 MiB batch/error/stop checkpointing, live `download_manifest.json` sync, `init` subcommand, `recheck` manifest sync, compact `status`, wildcard webseed allowlists, pre-promotion `verify_jpegs` hook, download-only stdlib BEP-3 peer-wire fallback via `allow_peer_wire`).
   - Added `verify_validation_archive()` in `src/storage.py` and `--verify-validation-archive` in `scripts/inventory_inputs.py`.
   - Expanded `tests/test_download.py` (22 tests) and added `tests/test_phase2c_images.py` (5 tests).
2. **`e28567b` (Phase 2C Checkpoint 2)**:
   - Completed and verified `ILSVRC2012_img_val.tar` (`3,217/3,217` pieces, `50,000/50,000` JPEGs) and updated `docs/{DOWNLOADS,PROJECT_STATUS,CHANGELOG}.md`.
3. **`c48bb88` (Phase 2C Checkpoint 3)**:
   - Documented `Start-Process` PID 8580 job-object exit, registered `ILSVRC2012_img_train.tar` via `download_torrent.py init` (`status: "initialized"`), documented standalone PowerShell commands, and cleanly stopped Phase 2C.

---

## 6. Observed Defects, Limitations, and Incomplete Items (Preserved Without Code Edits)

1. **Global `verify` subcommands reject while `ILSVRC2012_img_train.tar` is `"initialized"`**:
   - In `scripts/download_imagenet.py` (lines 299–304) and `scripts/download_torrent.py` without `--torrent` (lines 1229–1232), `verify` iterates over **every** entry in `download_manifest.json` and enforces `require(s["status"] == "complete", "Incomplete resource")`. Because `ILSVRC2012_img_train.tar` is registered as `"status": "initialized"`, global `verify` fails with `Unsafe("Incomplete resource")`. Completed resources must be verified individually via `download_torrent.py verify --plan ... --torrent ... --expected-info-hash ...` or `inventory_inputs.py --verify-validation-archive ...` until `ILSVRC2012_img_train.tar` completes.
2. **Configuration pointers still reference the historical damaged validation archive**:
   - Both `D:\osr_phase1.yaml` (lines 26 and 31) and `configs/production.yaml` (lines 21 and 26) then pointed to the historical validation tar and `verified_inventory: null`. Updating `D:\osr_phase1.yaml` to `D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar` (and verifying `train_archive` once complete) is deferred to Phase 2D `--finalize`.
3. **Runner job-object containment terminates detached transfers**:
   - `Start-Process` child `PID 8580` created `0`-byte `ILSVRC2012_img_train.tar.torrent.part` and populated `tracker_probe` in `ILSVRC2012_img_train.tar.torrent_state.json`, then exited upon runner shell exit before writing any log bytes (`train_20261209-132859.{out,err}` = `0` B). Independent standalone PowerShell execution by the researcher is required.
4. **Top-level `README.md` status line lags behind Phase 2C completion**:
   - `README.md` line 4 still states *"Full dataset construction is blocked by missing training inputs, missing official labels and eight unreadable validation archive members."* (Out of M2 file ownership; preserved untouched and noted here so downstream docs reflect the verified replacement validation archive and extracted devkit.)
5. **Pre-execution boundary for `docs/EXPERIMENT_PLAN.md`**:
   - Four experimental design items (`synthetic noise distribution`, `sampling policy`, `evaluation transformations`, and `sample-matching strategy`) remain pending final methodological review and are not implemented.
6. **`scripts/download_torrent.py` `recheck` lacks a completed-archive guard**:
   - Unlike `init` (line 1363) and `start` (line 1412), `recheck` (lines 1320–1354) does not check `final.exists() and states[name].get("status") == "complete"` before resetting manifest fields from the partial path; running `recheck` on an already-promoted archive whose `.torrent.part` was moved to `completed/` would reset its manifest status to `"rechecked"` and `current_bytes` to `0`. (Preserved untouched per recovery audit policy; verify via `verify` rather than `recheck` on completed archives.)
7. **`configs/images.plan.json` `archive_layout: "nested_tar_1000_wnids"` is checked only as a plan contract, not enforced in `validate()`**:
   - For `ILSVRC2012_img_train.tar`, `tests/test_phase2c_images.py` validates the JSON contract field `"archive_layout": "nested_tar_1000_wnids"`, whereas `download_torrent.py` / `download_imagenet.py` `validate()` checks TAR `r:` member safety and non-empty archive rather than verifying 1,000 nested WNID sub-tars (unlike `ILSVRC2012_img_val.tar`, which enforces `verify_jpegs: true` and 50,000 flat JPEGs). Downstream Phase 2D `inventory_inputs.py --finalize` handles full training archive/XML reconciliation.

---

## 7. Remaining Work

1. **Researcher standalone execution**: Run `scripts/download_torrent.py start` in an independent PowerShell terminal to acquire `ILSVRC2012_img_train.tar` (`147,897,477,120` B, `70,524` pieces via `archive.org` BEP-19 HTTPS web-seed), then verify with `download_torrent.py verify` and `download_imagenet.py verify`.
2. **Phase 2D finalization**: Update `D:\osr_phase1.yaml` (`validation_archive`, `train_archive`, `train_expected_xml: 544546`, `validation_expected_xml: 50000`) and run `scripts/inventory_inputs.py --config D:\osr_phase1.yaml --finalize` to produce `D:\OSR-Datasets\inventory\verified.json`.
3. **Phase 3 construction & audit**: Configure `verified_inventory`, run `src/build.py --config D:\osr_phase1.yaml --smoke`, `scripts/regression.py`, full production construction of `ImageNet-BBox` and `ImageNet-Instance-Foreground`, duplicate review, and final dataset audit.
4. **Methodological review before Phase 4 training**: Finalize the four pending items in `docs/EXPERIMENT_PLAN.md` prior to implementing any `E1`–`E5` training or diagnostic pipelines.

## Phase A recovery, 9 December 2026
Fetched main matched clean 793902a, no pending work. No Python writer at startup, empty lock file and training logs, initialized manifest and zero-length training partial. No stop marker. Inventory candidates match both splits. The production template still points to the damaged validation tar and lacks final counts. Correct the template and bind production to canonical inputs before use.

### Phase A regression follow-up
The initial production template change exposed two failures in 52 tests. A premature verified inventory path broke pre-inventory use and fixed XML counts can conflict with small fixture configs. Leave the path null and supply counts only in the external final config. Enforce them in production preflight. A 52-test rerun passed, followed by 54/54 in 105.703 s with gate tests. The first real smoke read exposed split versus source_split in the new helper. Corrected the helper and its fixture, then verified both focused tests and seven instances across five sources. No recovered artifacts changed. FileStandardInfo allocation figures in PRE_DATASET_READINESS.md supersede earlier logical-length estimates.

## 10 December 2026 · Standard ViT worktree recovery

The canonical feature worktree started at `25e66d3`, even with the fetched remote branch. It held eight modified and six untracked files. The draft already exposed a CLI, synthetic paired training, evaluation, basic CLS analysis, mask diagnostics and trial summaries. Rerunning its focused suite passed 13 tests in 2.887 s. Main was at `c6541b7` with a separate Hiera commit and overlapping status and changelog files.

Recovered gaps included a forgeable dataset receipt and weak resource shape check, no approval binding or standalone readiness command, target-condition recalibration by default, validation-fitted proximity, no paired stability or resource timing command, and incomplete lifecycle reporting. These are gaps in the recovered draft. They do not invalidate the prior full-size smoke or epoch recovery measurements.

The active train JPEG transfer had 5,226 of 70,524 verified pieces and 10,959,716,352 recorded bytes of 147,897,477,120. The partial length was 10,959,716,352 bytes and the writer lock was unavailable for exclusive read. D: reported 968,833,433,600 free bytes. Acquisition and preprocessing controls were left untouched.

## 11 December 2026 · Five-architecture integration audit

Fetched main and the original ViT worktree were clean and synchronized. Six merge conflicts were resolved by keeping the newer shared cohort and scoring callers and reconciling the documentation. Hiera lacked a supervised runner. DINOv3 lacked a checkpoint-backed feature export and strict restart provenance. The integrated code adds these capabilities and records the remaining real-data and methodological gates in the [architecture audit](ARCHITECTURE_INTEGRATION_AUDIT.md). The active writer and its lock were observed read-only before and after integrating the recognition code.

## 11 December 2026 · Six-architecture follow-up

Startup recovered a clean, fetched main at 8c739e4ced4de14cbca3b58cf0fedf8e96ba2402 with every historical implementation branch included. Four training CLIs lacked canonical archive and researcher receipt gates. The frozen DINOv3 probe discarded input gradients. These defects were corrected and tested. The initial dependency probe lacked the existing optional Transformers import path, producing two baseline skips. Reusing the ignored local dependency paths restored a zero-skip final run. See the [current audit](ARCHITECTURE_INTEGRATION_AUDIT.md) for separate code revisions and results.
