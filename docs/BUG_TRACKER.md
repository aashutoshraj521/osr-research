# OSR Research — Centralized Bug & Defect Tracker

This document is the single authoritative register for all known bugs, defects, regressions, and documented architectural/operational constraints across the `osr-research` project — covering dataset extraction, image preprocessing, data loading, dimension bucketing, noise composition, all six recognition architectures (`ResNet-50`, `Standard ViT-B/16`, `Hiera-Base`, `DINOv3`, `ConvNeXt V2`, `SigLIP 2`), OSR detector implementations, and training/evaluation/reproducibility.

## Governance & Allowed Values

- **Mandatory workflow**: Read this register before starting any implementation, audit, or verification task (see [`AGENTS.md`](../AGENTS.md) and [`AGENT_WORKFLOW.md`](AGENT_WORKFLOW.md)). Log newly discovered defects immediately as `Suspected` or `Confirmed` with factual evidence. Transition issues to `Verified resolved` **only** after recorded verification commands pass.
- **Allowed `Severity` values**: `Critical` | `High` | `Medium` | `Low`
- **Allowed `Status` values**: `Suspected` | `Confirmed` | `Deferred` | `In progress` | `Fixed — awaiting verification` | `Verified resolved` | `Closed — not a defect`

## Subsystem Coverage Matrix

| OSR Project Subsystem | Tracked Entries / Verified Operational Status |
| --- | --- |
| Dataset extraction (`HQ-SAM 2`, `C0 + D_adapt`, `D:/OSR-Datasets-v1.3-c0`) | `BUG-001`, `BUG-004`, `BUG-008`, `BUG-010`, `BUG-011`, `BUG-012`, `BUG-014`, `BUG-015`, `BUG-016`, `BUG-017` |
| Image preprocessing & acquisition (`decode`, `EXIF`, `D_adapt`, archives) | `BUG-006`, `BUG-008`, `BUG-013`, `BUG-015` |
| Data loading & schema/manifest compatibility (`storage.py`, `METADATA_SCHEMA.json`) | `BUG-003`, `BUG-007`, `BUG-010`, `BUG-011`, `BUG-012`, `BUG-015` |
| Dimension bucketing & `E1`–`E5` noise composition (`src/experiments/`) | `BUG-009` |
| `ResNet-50`, `Standard ViT-B/16`, `Hiera-Base`, `DINOv3`, `ConvNeXt V2`, `SigLIP 2` | `BUG-002`, `BUG-003`, `BUG-009` |
| OSR detector implementations (`src/osr/`) & evaluation/reproducibility | `BUG-004`, `BUG-005`, `BUG-009` |

---

## Summary Index

| Bug ID | Date discovered | Module or architecture | Description | Severity | Status | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `BUG-001` | 2026-12-20 | Dataset extraction (`C2 + D_adapt`, `src/vision.py`, `src/instance.py`, `src/build.py`, scripts) | `C2 + D_adapt` DINOv2 ViT-g/14 inference projects `316.78h` GPU time (`199.20h` DINOv2 CUDA floor), exceeding the `125.0h` budget gate | Critical | Verified resolved | [`docs/FOREGROUND_FILTERING_REVIEW.md`](FOREGROUND_FILTERING_REVIEW.md), `D:/OSR-Datasets-v1.3-c0-analysis/resource_recalc_v13_c0.json` |
| `BUG-002` | 2026-12-21 | Verification (`scripts/regression.py`, `scripts/verify_resnet50_smoke_v13.py`) | Hardcoded C2 pixel/embedding equivalence against `smoke-v1.1`/`smoke-v1.2` fails on C0 multi-component instances (`val_00000293__box_00`, `val_00008496__box_00`) | High | Verified resolved | [`docs/storage/regression_v13_c0.json`](storage/regression_v13_c0.json), `D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0/passed.json` |
| `BUG-003` | 2026-12-21 | Storage & Cohort Loader (`src/storage.py`, `src/standard_vit/study.py`) | Hardcoded `preprocessing_version == "1.2"` and single `1.3.0` schema SHA-256 block coexistence of C0 (`"1.3"`) and historical C2 (`"1.2"`) artifacts | High | Verified resolved | `src/storage.py`, `src/standard_vit/study.py`, [`configs/METADATA_SCHEMA.json`](../configs/METADATA_SCHEMA.json) |
| `BUG-004` | 2026-12-21 | Builder & Supervisor (`src/build.py`, `scripts/build_supervisor.py`) | Provenance signature & smoke proof gate did not explicitly bind `component_filtering_strategy`/`boundary_expansion_strategy` or fail closed on C2 proofs under C0 | Medium | Verified resolved | `src/build.py`, `scripts/build_supervisor.py`, `D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0/passed.json` |
| `BUG-005` | 2026-12-17 | Build Supervisor Observability (`scripts/build_supervisor.py`) | Transient SQLite read-lock timeout (`> 1.0s` under `?mode=ro`, `timeout=1.0`) returns `0` progress counts for a single `30s` polling cycle during heavy writes | Medium | Confirmed | [`docs/RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md), [`docs/PROJECT_STATUS.md`](PROJECT_STATUS.md) (`2026-12-17`) |
| `BUG-006` | 2026-12-08 | Download Verification (`scripts/download_imagenet.py`, `scripts/download_torrent.py`) | Global `verify` (without `--torrent`) fails with `Unsafe("Incomplete resource")` and acquires `writer.lock` if any manifest entry has `status != "complete"`; `recheck` lacks completed-archive guard | Medium | Confirmed | [`docs/RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md) (§6 #1, #6), [`docs/AGENT_WORKFLOW.md`](AGENT_WORKFLOW.md) (§13) |
| `BUG-007` | 2026-12-09 | Configuration & Documentation (`configs/production.yaml`, `README.md`) | Checked-in `configs/production.yaml` and `README.md` lagged active production schema/methodology conventions (`v1.3`, `C0 + D_adapt`, `smoke-v1.3-c0`); template retains `verified_inventory: null` | Medium | Verified resolved | [`docs/RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md) (§6 #2, #4), [`configs/production.yaml`](../configs/production.yaml) |
| `BUG-008` | 2026-12-20 | Segmentation Quality & Visual QC (`C0 + D_adapt`) | `C0` retains raw-mask background/disconnected fragments (`~3.85%` failure rate, `+685` ref-bg px vs P5 on P1 Tier-1 cohort) and `D_adapt` trades minor expansion for recall; manual C0 visual QC review pending (`manual_review_performed: false`) | Medium | Confirmed | [`docs/FOREGROUND_FILTERING_REVIEW.md`](FOREGROUND_FILTERING_REVIEW.md), `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/qc_quantitative_summary.json` |
| `BUG-009` | 2026-12-11 | Recognition Architectures, Bucketing, Noise & OSR Scoring (`src/{dinov3,resnet50,convnextv2,standard_vit,models,osr,experiments}`) | Documented architecture/batching constraints (`DINOv3` `koleo_loss B >= 2`, `ResNet-50` `BatchNorm2d` `B == 1` / `side >= 33`, `ConvNeXt V2` `epoch_groups` tails & sparse FCMAE parity, `ViT`/`Hiera`/`SigLIP 2` fixed `224x224`) and deferred real-data OSR/bucket/atlas fitting | Medium | Confirmed | [`docs/ARCHITECTURE_INTEGRATION_AUDIT.md`](ARCHITECTURE_INTEGRATION_AUDIT.md), [`docs/OSR_IMPLEMENTATION_AUDIT.md`](OSR_IMPLEMENTATION_AUDIT.md), [`docs/RESNET50_DYNAMIC_PREPROCESSING.md`](RESNET50_DYNAMIC_PREPROCESSING.md) |
| `BUG-010` | 2026-12-21 | Production dataset verification | An approved empty-mask rejection is counted twice and treated as a fatal extraction failure | High | Verified resolved | Production-branch one-box fixture, `scripts/verify_constructed_datasets.py:349,392,497-502` |
| `BUG-011` | 2026-12-21 | Final source-instance and class provenance verification | Corrupted class ID, box index, XML ordinal and prompt coordinates pass the full-pixel verifier | Critical | Verified resolved | Tampered copy of seven-instance C0 smoke, `scripts/verify_constructed_datasets.py:218-245,285-310` |
| `BUG-012` | 2026-12-21 | Final verification configuration | A v1.3.0 historical C2 dataset can pass verification under a C0 config | High | Verified resolved | Isolated C2 fixture with C0 config, `scripts/verify_constructed_datasets.py:132-147,311-341,415-419` |
| `BUG-013` | 2026-12-21 | XML projection and eligibility | A zero-width raw XML box at the upper image edge can become a positive-width target after clamping | Medium | Verified resolved | `storage.parse` synthetic XML probe, `src/source_geometry.py:35-43` |
| `BUG-014` | 2026-12-21 | Interrupted build completion and supervisor receipts | Completion detection accepts two report files without validating artifacts or run identity, and cached post-build statuses can bypass re-verification | High | Verified resolved | Isolated two-report fixture, `scripts/build_supervisor.py:1143-1168,2216-2359` |
| `BUG-015` | 2026-12-21 | Final verification of C0 and dilation metadata | Impossible expanded area, radius, added pixel count and component retention metadata pass full-pixel verification | High | Verified resolved | Tampered C0 smoke copy, `scripts/verify_constructed_datasets.py:319-386,664-671` |
| `BUG-016` | 2026-12-21 | Production supervisor / inventory staging | Healthy XML staging before the first source SQLite row can hit the 30-minute stall threshold and trigger an unnecessary restart | High | Confirmed | Live `supervisor.log` at 15:09:34 and 15:10:34 IST, staged XML progress, `scripts/build_supervisor.py::_infer_phase_and_exemption` |
| `BUG-017` | 2026-12-21 | Production supervisor ingestion telemetry | Display denominator and counter cap use annotation XML count rather than actual enumerated source images, overstating ingestion progress and understating remaining time | Medium | Confirmed | `Inventory 1331167` in production stdout, live status `total_inventoried_sources=594546`, `scripts/build_supervisor.py::_load_expected_totals`, `min()` in progress/status |

### Pre-extraction review disposition (2026-12-21)

**Resolution checkpoint (2026-12-21)**: BUG-010–015 are verified resolved. The repaired-code smoke `run_smoke_e66c6d7cd486`, all seven C0 regression cases, strengthened full-pixel smoke verification and prospective production supervisor readiness `run_prod_c992530a1e9c` passed. Researcher-approved QC and current budget/reserve checks also passed. Full production verification remains a separate measured milestone.

The review at `243acfa66b85df75d72759a37b08fe0300a11a9c` retains all prior verified resolutions. `BUG-010`, `BUG-011`, `BUG-012`, `BUG-014` and `BUG-015` should be resolved and verified before production launch because the final integrity/recovery gate must reliably accept valid data and reject inconsistent artifacts. `BUG-013` is a confirmed input-validation edge case requiring targeted assessment against the audited input cohort and a reviewed repair. At the review the production destination contained only the existing smoke directory. There was no observed production corruption. On 2026-12-21 the researcher authorized BUG-010–015 repairs and explicitly approved visual QC and conditional production launch (BUG-008). The repair gate remains active until targeted verification and refreshed readiness proof succeed.

---

## Detailed Issue Records

### `BUG-001` — `C2 + D_adapt` DINOv2 ViT-g/14 extraction exceeds `125.0h` GPU budget gate

- **Date discovered**: `2026-12-20` (initial `284.23h` R3.8 halt on `2026-12-17`; DINOv2 CUDA floor profiling on `2026-12-18`; P1–P5 comparison completed `2026-12-20` / published `2026-12-21`)
- **Module or architecture**: Dataset extraction (`C2 + D_adapt`, `src/vision.py`, `src/instance.py`, `src/build.py`, `src/capacity.py`, `scripts/benchmark_v13.py`, `scripts/qc_sample_v13.py`, `scripts/build_supervisor.py`)
- **Severity**: `Critical`
- **Status**: `Verified resolved`
- **Affected files / modules**: `src/vision.py`, `src/instance.py`, `src/build.py`, `src/readiness.py`, `src/reports.py`, `src/capacity.py`, `scripts/benchmark_v13.py`, `scripts/qc_sample_v13.py`, `scripts/measure_storage.py`, `scripts/build_supervisor.py`
- **Symptom / trigger**: Running `scripts/benchmark_v13.py --config D:/osr_v13.yaml` on `128` real sources / `147` nonempty boxes projected `284.23` GPU hours (`2026-12-17`) and `316.78` GPU hours (`2026-12-18`, `exit 1`, `gate_passed: false`), blocking production construction at the `<= 125.0` GPU-hour R3.8 gate.
- **Root cause**: Per-component DINOv2 `vit_giant_patch14_dinov2.lvd142m` (`4.55 GB` checkpoint) `forward_features(x)` CUDA execution across multi-component masks accounted for `179.8528s` (`228.58` projected GPU hours; `199.20h` floor even with fast slicing), making `<= 125.0h` mathematically unreachable under `C2 + D_adapt` on RTX 4000 Ada. Active extraction scripts and `Models.__init__` unconditionally verified and loaded DINOv2 weights.
- **Workaround (if any)**: Researcher approved migration to **`C0 + D_adapt`** (`preprocessing_version = "1.3"`, all-component pass-through + `D_adapt`, zero DINOv2 during extraction), preserving historical C2 code/weights on disk for auditability and DINOv3 downstream recognition unaffected.
- **Verification / resolution proof**:
  - `src/build.py --config D:/osr_c0_v13.yaml --smoke`: `exit 0` (`16.17s`), `run_smoke_140bdb312243`, zero DINOv2.
  - `scripts/benchmark_v13.py --config D:/osr_c0_v13.yaml --output D:/OSR-Datasets-v1.3-c0-analysis/resource_recalc_v13_c0.json`: `exit 0`, **`gate_passed: true`**, `zero_dinov2: true`, `dinov2_features_s: 0.0`, **`projected_construction_gpu_hours: 64.28`** (`<= 125.0`), `peak_allocated_mb: 1615.12`, `remaining_free_after_peak_bytes: 632,135,255,510` (`~588.72 GiB` >= `100 GiB`).
  - **Gate 1 & Gate 2 final tree verification (`2026-12-21`)**: Gate 1 full unit/integration suite **`212/212` PASS** (`458.872s`, `0` failures, `0` errors, `0` skips) + all read-only smoke/ResNet-50/supervisor-verify/PS1 checks PASS; Gate 2 Reviewer Shard A PASS, Reviewer Shard B PASS, and Empirical Challenger `7/7` probes PASS.
- **Evidence**: [`docs/FOREGROUND_FILTERING_REVIEW.md`](FOREGROUND_FILTERING_REVIEW.md), `D:/OSR-Datasets-v1.3-analysis/resource_recalc_v13.json`, `D:/OSR-Datasets-v1.3-c0-analysis/resource_recalc_v13_c0.json`, `D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0/passed.json`.

---

### `BUG-002` — Hardcoded C2 pixel/embedding equivalence breaks C0 regression & ResNet-50 smoke parity

- **Date discovered**: `2026-12-21`
- **Module or architecture**: Verification (`scripts/regression.py`, `scripts/verify_resnet50_smoke_v13.py`)
- **Severity**: `High`
- **Status**: `Verified resolved`
- **Affected files / modules**: `scripts/regression.py`, `scripts/verify_resnet50_smoke_v13.py`
- **Symptom / trigger**: Comparing C0 `smoke-v1.3-c0` against historical C2 baselines (`smoke-v1.1` / `smoke-v1.2`) fails when expecting identical `component_filtered` pixels, identical expanded foreground masks, and `embeddings.npz` outputs.
- **Root cause**: Two of the seven smoke instances contain secondary components rejected by DINOv2 C2 (`ILSVRC2012_val_00000293__box_00` `comp_002`: `6` px, raw `17723` vs C2 filtered `17717`, expanded `18531` vs `18515`; `ILSVRC2012_val_00008496__box_00` `comp_003`: `1` px, raw `177564` vs C2 filtered `177563`, expanded `179322` vs `179309`), and C0 emits zero `embeddings.npz` files.
- **Workaround (if any)**: Implemented method-aware C0 mode in `scripts/regression.py` (verifying SAM determinism vs `smoke-v1.3`, `raw_mask == filtered_mask`, `D_adapt` expansion, `packbits_v1`, zero DINOv2, and P1 provenance) and method-aware comparison in `scripts/verify_resnet50_smoke_v13.py` (`exact` parity where `rejected_component_ids` match and `c0_fg >= c2_fg` where C2 rejected components).
- **Verification / resolution proof**:
  - `scripts/regression.py --config D:/osr_c0_v13.yaml`: `exit 0`, `7/7` matched, `zero_dinov2: true`, `sam_determinism_matched_instances: 7`.
  - `scripts/verify_resnet50_smoke_v13.py --config D:/osr_c0_v13.yaml --smoke-dir D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0 --legacy-smoke-dir D:/OSR-Datasets-v1.2/smoke-v1.2`: `exit 0`, `legacy_square_parity_passed: true`, `all_e3_e4_e5_parity_passed: true`, `56` matched cases.
  - **Gate 1 & Gate 2 final tree verification (`2026-12-21`)**: Gate 1 **`212/212` PASS** (`458.872s`, `0` skips) + read-only smoke/ResNet-50 checks PASS; Gate 2 Shard A, Shard B, and Challenger `7/7` probes PASS.
- **Evidence**: [`docs/storage/regression_v13_c0.json`](storage/regression_v13_c0.json), `D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0/regression.json`.

---

### `BUG-003` — Hardcoded `preprocessing_version == "1.2"` & single `1.3.0` schema SHA-256 block C0/C2 coexistence

- **Date discovered**: `2026-12-21`
- **Module or architecture**: Storage & Cohort Loader (`src/storage.py`, `src/standard_vit/study.py`, `configs/METADATA_SCHEMA.json`)
- **Severity**: `High`
- **Status**: `Verified resolved`
- **Affected files / modules**: `src/storage.py`, `src/standard_vit/study.py`, `configs/METADATA_SCHEMA.json`, `scripts/verify_constructed_datasets.py`, `tests/test_standard_vit.py`, `tests/test_verify_constructed_datasets.py`
- **Symptom / trigger**: Bumping `configs/METADATA_SCHEMA.json` `preprocessing_version` to `"1.3"` caused `src/storage.py:load_schema()` (`!= "1.2"` check) and `src/standard_vit/study.py:load_cohort()` (single `1.3.0` schema SHA-256 pin) to reject either `"1.3"` C0 builds or historical `"1.2"` C2 manifests.
- **Root cause**: Schema version `1.3.0` retained the 85-field Arrow layout while `preprocessing_version` incremented from `"1.2"` (`C2`) to `"1.3"` (`C0`), and `configs/METADATA_SCHEMA.json` edits change the file's SHA-256 digest relative to historical C2 manifests.
- **Workaround (if any)**: Updated `load_schema()` to accept `preprocessing_version in ("1.2", "1.3")` and `load_cohort()` to pin `SCHEMA_1_3_C2_SHA256` for historical `("1.3.0", "1.2")` cohorts alongside `digest(DEFAULT_SCHEMA_PATH)` for `("1.3.0", "1.3")` while keeping fail-closed tamper checks intact.
- **Verification / resolution proof**:
  - `scripts/verify_constructed_datasets.py --config D:/osr_c0_v13.yaml --smoke --full-pixel-check`: `exit 0`, `SMOKE_VERIFIED`, `passed: true`.
  - `scripts/check_ablation.py D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0`: `exit 0` (`Verified 7 instances from 5 sources (schema 1.3.0)`).
  - **Gate 1 & Gate 2 final tree verification (`2026-12-21`)**: Gate 1 full `unittest` suite **`212/212` PASS** (`458.872s`, `0` skips, including `test_standard_vit` and `test_verify_constructed_datasets`); Gate 2 Shard A, Shard B, and Challenger `7/7` probes PASS.
- **Evidence**: `src/storage.py`, `src/standard_vit/study.py`, [`configs/METADATA_SCHEMA.json`](../configs/METADATA_SCHEMA.json).

---

### `BUG-004` — Provenance signature & smoke proof gate did not bind strategy or reject C2 proofs under C0

- **Date discovered**: `2026-12-21`
- **Module or architecture**: Builder & Supervisor (`src/build.py`, `src/readiness.py`, `src/reports.py`, `scripts/build_supervisor.py`)
- **Severity**: `Medium`
- **Status**: `Verified resolved`
- **Affected files / modules**: `src/build.py`, `src/readiness.py`, `src/reports.py`, `scripts/build_supervisor.py`, `tests/test_build_supervisor.py`
- **Symptom / trigger**: A historical C2 smoke proof (`smoke-v1.3/passed.json`) or mismatched `(component_filtering_strategy, preprocessing_version)` configuration could fail to trigger an explicit methodology-mismatch rejection during readiness or supervisor verification.
- **Root cause**: `PROVENANCE_SIGNATURE_KEYS` and production preflight checks did not explicitly include `component_filtering_strategy`, `boundary_expansion_strategy`, and `methodology_sha256`, nor did `build_supervisor.py` reject C2 smoke proofs (`"1.2"`, `"C2"`, DINOv2 hash) when configured for C0 production.
- **Workaround (if any)**: Added `methodology` / `methodology_sha256` binding to `src/build.py` and `src/reports.py` (with `.setdefault(...)` compatibility for minimal unit-test provenance dicts) and updated `scripts/build_supervisor.py` (`PROVENANCE_SIGNATURE_KEYS`, `_run_readiness_preflight()`, `_cmd_verify()`, `PERMANENT_BLOCKER_MARKERS`).
- **Verification / resolution proof**:
  - `scripts/build_supervisor.py verify --config D:/osr_c0_v13.yaml --no-scheduler --json`: `exit 0` (`passed: true`, `expected_run_id: "run_prod_717ff824eb8d"`, `issues: []`).
  - `scripts/build_supervisor.py verify --config D:/osr_v13.yaml --no-scheduler --json`: `exit 1` (`config_valid: false`, `smoke_valid: false`, `preflight_ok: false`).
  - **Gate 1 & Gate 2 final tree verification (`2026-12-21`)**: Gate 1 **`212/212` PASS** (`458.872s`, `0` skips) + supervisor-verify & PS1 checks PASS; Gate 2 Shard A, Shard B, and Challenger `7/7` probes PASS.
- **Evidence**: `src/build.py`, `scripts/build_supervisor.py`, `D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0/passed.json`.

---

### `BUG-005` — Build supervisor transient SQLite read-lock timeout returns `0` progress counts for one poll cycle

- **Date discovered**: `2026-12-17`
- **Module or architecture**: Build Supervisor Observability (`scripts/build_supervisor.py`)
- **Severity**: `Medium`
- **Status**: `Confirmed`
- **Affected files / modules**: `scripts/build_supervisor.py` (`_poll_sqlite_readonly`)
- **Symptom / trigger**: During heavy `src/build.py` writes to `state.sqlite`, a `?mode=ro` read poll with `timeout=1.0` that hits `sqlite3.OperationalError` returns `0` for `ingested_sources_total` / `extracted_instances_total` for that single `30s` polling cycle.
- **Root cause**: `_poll_sqlite_readonly()` catches `sqlite3.OperationalError` after `timeout=1.0` and returns the default zero-initialized metrics dict instead of reusing the prior cycle's monotonic counters for display.
- **Workaround (if any)**: Non-blocking: stall detection (`1800s` threshold) tracks the last observed monotonic progress timestamp and is unaffected by a single missed poll; the next `30s` poll recovers live counts.
- **Verification / resolution proof**: Observed and documented during `2026-12-17` supervisor audit; open for optional future hardening.
- **Evidence**: [`docs/RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md), [`docs/PROJECT_STATUS.md`](PROJECT_STATUS.md) (`2026-12-17`), `scripts/build_supervisor.py` (`_poll_sqlite_readonly`).
- **Pre-extraction review (2026-12-21)**: Confirmed operational defect, unchanged at the baseline. A single missed display poll does not alter dataset records. Recommend retaining the last successful counts with an explicit stale/read-error indicator. Non-blocking, with no new contention test performed.

---

### `BUG-006` — Global download `verify` rejects incomplete manifests and `recheck` lacks completed-archive guard

- **Date discovered**: `2026-12-08` (`scripts/download_imagenet.py` / `scripts/download_torrent.py`), documented `2026-12-09`
- **Module or architecture**: Download Verification & Recovery (`scripts/download_imagenet.py`, `scripts/download_torrent.py`)
- **Severity**: `Medium`
- **Status**: `Confirmed`
- **Affected files / modules**: `scripts/download_imagenet.py`, `scripts/download_torrent.py`
- **Symptom / trigger**: (1) Running global `download_imagenet.py verify` or `download_torrent.py verify` (without `--torrent`) acquires `writer.lock` and raises `Unsafe("Incomplete resource")` whenever any resource in `download_manifest.json` has `status != "complete"`. (2) Running `download_torrent.py recheck` on an already-completed archive whose `.torrent.part` file was promoted/moved to `completed/` would reset its manifest status to `"rechecked"` and `current_bytes` to `0`.
- **Root cause**: Global `verify` iterates over every manifest entry unconditionally instead of scoping or supporting read-only single-resource checks, and `recheck` omits the `final.exists() and states[name].get("status") == "complete"` guard used by `init` and `start`.
- **Workaround (if any)**: All 4 canonical CLS-LOC archives (`devkit`, `bbox_train_v2`, `img_val`, `img_train`) are now `status: "complete"`. Do not run `recheck` on completed archives; use `download_torrent.py verify --plan ... --torrent ... --expected-info-hash ...` or `inventory_inputs.py --verify-validation-archive ...` for verification, and lock-free `status` during active transfers.
- **Verification / resolution proof**: Preserved untouched per `docs/RECOVERY_AUDIT.md` defect-preservation policy and documented operationally in `docs/AGENT_WORKFLOW.md` §13 and `docs/DOWNLOADS.md`.
- **Evidence**: [`docs/RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md) (§6 #1, #6), [`docs/AGENT_WORKFLOW.md`](AGENT_WORKFLOW.md) (§13), `scripts/download_torrent.py`, `scripts/download_imagenet.py`.
- **Pre-extraction review (2026-12-21)**: All four managed entries still report `complete`, completed file lengths agree with the manifest, no `.part` payload remains, and `download_torrent.py status` reports `writer_lock_held: false`. The `recheck` defect could invalidate acquisition provenance despite intact archive bytes. Recommend separating individual verification from global incomplete-resource handling and guarding completed state in `recheck`. Existing operational workaround is sufficient for this launch. No destructive recheck was attempted.

---

### `BUG-007` — Checked-in `configs/production.yaml` and `README.md` lagged active v1.3 C0 conventions

- **Date discovered**: `2026-12-09` (updated for `v1.3` / `C0 + D_adapt` on `2026-12-21`)
- **Module or architecture**: Configuration & Repository Docs (`configs/production.yaml`, `README.md`)
- **Severity**: `Medium`
- **Status**: `Verified resolved`
- **Affected files / modules**: `configs/production.yaml`, `README.md`
- **Symptom / trigger**: `configs/production.yaml` retained `v1.2` / `C2` / `smoke-v1.2` settings (`destination: D:/OSR-Datasets-v1.2` / stale validation path in earlier revisions), and `README.md` described `v1.2` / `C2` / square RGB serialization and `D:/osr.yaml` commands rather than `v1.3` (`C0 + D_adapt`, `D:/osr_c0_v13.yaml`, `D:/OSR-Datasets-v1.3-c0/smoke-v1.3-c0`).
- **Root cause**: Active production parameters evolved to `D:/osr_c0_v13.yaml` (`C0 + D_adapt`, schema `1.3.0`, `preprocessing_version = "1.3"`, `smoke-v1.3-c0`), while checked-in template/README lagged. Note: `configs/production.yaml` intentionally keeps `verified_inventory: null` by design (so machine-independent unit tests such as `tests/test_readiness.py` do not depend on local `D:/OSR-Datasets/inventory/verified.json`), while `D:/osr_c0_v13.yaml` supplies the finalized machine-local `D:/OSR-Datasets/inventory/verified.json` and XML counts.
- **Workaround (if any)**: Production runs use external `D:/osr_c0_v13.yaml` with `verified_inventory: D:/OSR-Datasets/inventory/verified.json`, `train_expected_xml: 544546`, and `validation_expected_xml: 50000`.
- **Verification / resolution proof**: `configs/production.yaml` updated in M1 (`schema_version: "1.3.0"`, `preprocessing_version: "1.3"`, `component_filtering_strategy: "C0"`, `boundary_expansion_strategy: "D_adapt"`, `smoke_dir: "smoke-v1.3-c0"`) and `README.md` updated in M4. Verified under Gate 1 (`212/212` unit/integration tests PASS in `458.872s`, `0` skips; read-only smoke/ResNet-50/supervisor-verify/PS1 checks PASS) and Gate 2 (Shard A, Shard B, and Challenger `7/7` probes PASS).
- **Evidence**: [`docs/RECOVERY_AUDIT.md`](RECOVERY_AUDIT.md) (§6 #2, #4), [`configs/production.yaml`](../configs/production.yaml), [`README.md`](../README.md).

---

### `BUG-008` — `C0 + D_adapt` raw-mask unwanted-fragment retention, boundary expansion trade-off, and pending manual QC review

- **Date discovered**: `2026-12-20` (measured in P1–P5 comparison; C0 QC sheets generated `2026-12-21`)
- **Module or architecture**: Segmentation Quality & Preprocessing (`C0 + D_adapt`, `scripts/qc_sample_v13.py`)
- **Severity**: `Medium`
- **Status**: `Confirmed`
- **Affected files / modules**: `src/vision.py` (`filter_mask`, `expand`), `scripts/qc_sample_v13.py`
- **Symptom / trigger**: (1) Because `C0` retains all 8-connected HQ-SAM 2 raw foreground components without semantic or geometric rejection, unwanted disconnected specks or adjacent-object fragments present in the raw mask remain in the extracted foreground (`38/88` held-out unwanted secondary components retained; `3.85%` failure rate / IoU `< 0.50` on Tier-1 evaluation; `+685` reference-background pixels vs P5 on the 130-instance cohort). (2) `D_adapt` (`radius = 0/1/2`) trades minor background-border expansion for higher recall (`0.937303` vs `0.919527` D0) and boundary F1 (`0.892546` vs `0.885588` D0) and can bridge narrow gaps or close small holes. (3) The `84`-instance C0 QC sample (`9` 4-panel contact sheets) currently records `manual_review_performed: false`, gating full production launch.
- **Root cause**: Inherent trade-off of researcher-approved `C0 + D_adapt` (prioritizing zero genuine foreground loss — `0` genuine raw FG pixels removed vs `192` under C2/P5 — and `4.92x` compute savings within the `125.0h` budget). Component count alone does not prove physical object identity or occlusion, and downstream OSR impact of retained fragments remains unmeasured until post-build training.
- **Workaround (if any)**: Geometric QC flags (`SMALL_COMPONENT`, `NEAR_TIE_COMPONENT`, `PEER_INTRUSION`, `TRUNCATED`, `POSSIBLE_OCCLUSION`, `LOW_PRED_IOU`, etc.) remain populated in `metadata.parquet` for downstream stratification and sensitivity checks; production launch remains gated on manual visual review of `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/visuals/`.
- **Verification / resolution proof**: Quantitative trade-off measured on `130` primary Tier-1 instances (`0.867695` mIoU, `0.892546` Boundary F1, `0.937303` FG recall, `0.924336` FG precision) and C0 QC sample generated (`84` instances, `0` auto-exclusions, `mean_pred_iou: 0.907373` pool / `0.915923` selected). Accepted methodological trade-off; manual QC sign-off pending.
- **Evidence**: [`docs/FOREGROUND_FILTERING_REVIEW.md`](FOREGROUND_FILTERING_REVIEW.md), `c:\Users\Aashutosh Raj\Desktop\test research\docs\FOREGROUND_FILTERING_REPORT.md`, `D:/OSR-Datasets-v1.3-c0-analysis/qc_sample/qc_quantitative_summary.json`.
- **Pre-extraction review (2026-12-21)**: Classification is an accepted scientific limitation and a separate pending validation requirement. C0 retains the 38 unwanted labels among 88 held-out secondary labels (50 genuine, 38 unwanted). Retaining such pixels follows the approved method. At that review the QC summary recorded `manual_review_performed: false`; subsequent researcher sign-off is recorded below. The builder and supervisor check configuration, smoke/regression proofs, inventory and storage, while the visual and GPU-budget launch decisions are enforced operationally by the researcher. Preserve the hold. Downstream impact is an open research question in [`RESEARCH_DECISIONS.md`](RESEARCH_DECISIONS.md).

- **Researcher visual approval (2026-12-21 07:40 UTC)**: The researcher reviewed the nine existing sheets (84 selected instances) and explicitly answered “Approve visual QC and conditionally authorize production launch.” Recorded `manual_review_performed: true` in the existing QC summary and `manual_qc_approval.json` next to it, bound to the summary and the nine sheet hashes. Launch remains conditional on BUG-010–015 resolution and readiness. The accepted segmentation trade-off remains tracked; no new sample was generated.

---

### `BUG-009` — Recognition architecture batching/resolution constraints & deferred real-data OSR/bucket/atlas verification

- **Date discovered**: `2026-12-11`..`2026-12-17`
- **Module or architecture**: Recognition Architectures, Dimension Bucketing, Noise Composition, & OSR Scoring (`src/dinov3/`, `src/resnet50/`, `src/convnextv2/`, `src/standard_vit/`, `src/siglip2/`, `src/models/hiera.py`, `src/experiments/`, `src/osr/`)
- **Severity**: `Medium`
- **Status**: `Confirmed`
- **Affected files / modules**: `src/dinov3/{config,ssl}.py`, `src/resnet50/{config,trainer,data}.py`, `src/convnextv2/{data,fcmae}.py`, `src/standard_vit/model.py`, `src/models/hiera.py`, `src/siglip2/`, `src/experiments/{bucketing,atlas}.py`, `src/osr/`
- **Symptom / trigger**: Several model-specific constraints and deferred post-dataset verifications govern downstream training and OSR scoring:
  1. **DINOv3**: `koleo_loss` raises `ValueError` when physical `micro_batch_size < 2` (`src/dinov3/config.py:77-78`, `src/dinov3/ssl.py:66-69`).
  2. **ResNet-50**: Dynamic rectangular buckets require both sides `>= 33` (`src/resnet50/config.py:41-42`), and singleton `B == 1` physical tail batches switch `BatchNorm2d` to frozen running statistics (`src/resnet50/trainer.py:44-47`).
  3. **ConvNeXt V2**: `epoch_groups()` drops/manages incomplete trailing batches (`src/convnextv2/data.py:288`), and dense PyTorch `FCMAE` parity against the official MinkowskiEngine sparse implementation was not installed or measured (`docs/ARCHITECTURE_INTEGRATION_AUDIT.md`).
  4. **Standard ViT-B/16, Hiera-Base, SigLIP 2 Base/16**: Fixed to `224x224` square inputs (`Hiera` rejects rectangular tensors; `SigLIP 2` external image-text pretraining precludes strict unknown-class isolation).
  5. **Dimension bucketing, E5 noise atlases, & OSR detectors**: Final bucket bank fitting (`final_buckets_fitted: false`), class-noise atlas PNG publication (`class_noise_atlases_published: false`), and real-feature OSR calibration/COSTARR logit parity (`src/osr/`) cannot be executed or numerically verified until full C0 production dataset construction and known/unknown cohort approval complete.
- **Root cause**: Architectural design properties of the six model families and intentional Phase 3/4 gating (no production dataset constructed or recognition training authorized yet).
- **Workaround (if any)**: Config validators fail closed on invalid micro-batch sizes or bucket shapes (`< 33`); `build_supervisor.py` enforces `final_buckets_fitted == false` and `class_noise_atlases_published == false` during post-build `analyze_geometry.py`; `configs/osr.json` keeps production OSR execution disabled until real features are exported.
- **Verification / resolution proof**: Static and synthetic verification recorded across `docs/ARCHITECTURE_INTEGRATION_AUDIT.md`, `docs/OSR_IMPLEMENTATION_AUDIT.md`, `docs/RESNET50_DYNAMIC_PREPROCESSING.md`, and `docs/STANDARD_VIT_VERIFICATION_REPORT.md`; real-data checks deferred until after full C0 dataset build.
- **Evidence**: [`docs/ARCHITECTURE_INTEGRATION_AUDIT.md`](ARCHITECTURE_INTEGRATION_AUDIT.md), [`docs/OSR_IMPLEMENTATION_AUDIT.md`](OSR_IMPLEMENTATION_AUDIT.md), [`docs/RESNET50_DYNAMIC_PREPROCESSING.md`](RESNET50_DYNAMIC_PREPROCESSING.md), [`docs/STANDARD_VIT_VERIFICATION_REPORT.md`](STANDARD_VIT_VERIFICATION_REPORT.md).
- **Pre-extraction review (2026-12-21)**: Classification is a mixture of accepted architectural constraints and deferred validation requirements. Historical evidence and status are retained. Recognition architecture implementations were outside this milestone and were not re-audited. Final bucket fitting, atlas generation and real-feature calibration await the verified foreground dataset and approved cohort.

---

### `BUG-010` — Empty-mask rejection causes false production verification failure

- **Date / severity / status**: 2026-12-21 / `High` / `Verified resolved`.
- **Affected paths and root cause**: `src/instance.py::extract` records `REJECTED`, `EMPTY_MASK` and a null mask/PNG as specified. `src/reports.py::audit` includes the row in metadata and writes `EMPTY_MASK` to `FAILED_INSTANCES.csv`, counting it in `empty` separately from missing results. `scripts/verify_constructed_datasets.py` increments `failed_count` for every non-null `extraction_failure_reason` (line 350), also increments `empty_or_rejected` (line 392), and at lines 497–502 double-counts these rows and requires the entire failed CSV to be empty.
- **Reproduction**: With pinned Python and `PYTHONPATH=src;tests;scripts`, use `tests/test_verify_constructed_datasets.py::_build_synthetic_v13_dataset(all_empty=True)` in `TemporaryDirectory`; append the fixture instance with reason `EMPTY_MASK` to the failed CSV to match the writer. Call `verify_constructed_datasets(smoke=False, full_pixel_check=True)` with `EXPECTED_*` cardinalities patched in memory to one validation source/box and zero train, and corresponding one-row audited ID fixtures. Returned `passed=False` with `Box accounting mismatch: valid_boxes=1 != extracted(0) + empty(1) + failed(1)` and `Non-zero failed instances: metadata=1, FAILED_INSTANCES.csv=1`. Existing all-empty test uses `smoke=True`, bypassing this accounting branch. The existing real C0 smoke and 200-instance QC pool contain no empty masks.
- **Research impact**: A legitimate empty prediction anywhere in the full build would block final verification despite preservation of its original eligible photograph and rejection metadata. This can strand expensive construction and bias the dataset if a user tries to remove the rejection to obtain a passing report.
- **Recommended solution**: Apply mutually exclusive accounting for successful nonempty results, valid empty-mask rejection records and actual missing/failed extractions; reconcile each failed/rejected CSV identity and reason to its metadata and BBox source. Test a mixed nonempty/empty production-shaped fixture and actual failure cases, including interruption and resume. Preserve the approved eligibility and empty-mask rule.
- **Verification / resolution proof (2026-12-21)**: Implemented mutually exclusive nonempty, valid EMPTY_MASK and missing-result accounting; all CSV IDs/reasons reconcile, and duplicate/quarantine dispositions are independently checked. The all-empty and mixed success/empty production-shaped regression cases passed; missing CSV row and legacy-method cases fail closed. Actual missing extraction results still prevent completion. Consolidated affected suite (59/59, 123.429s, exit 0) and final receipt/supervisor checks (3/3, 5.600s, exit 0). Full production verification is still future work.

### `BUG-011` — Final verifier accepts incorrect source-instance annotation and class metadata

- **Date / severity / status**: 2026-12-21 / `Critical` / `Verified resolved`.
- **Affected paths and root cause**: `scripts/verify_constructed_datasets.py` reads only ID, source, split and WNID from the box manifest (lines 218–245). Foreground validation checks the source FK and source hashes but never joins the full per-box annotation and class mapping by instance ID (lines 285–310). The pixel check verifies the stored crop against the source RGB, independent of which XML target the prompt claims to represent. The builder has stronger checks in `src/reports.py::audit` for corrected box and XML ordinal, but the independent final gate cannot detect corruption of these fields after publication and also omits `class_id`/`class_name`/`box_idx` comparisons.
- **Reproduction**: Copy the existing `smoke-v1.3-c0` tree to `TemporaryDirectory`. Edit only the first foreground Parquet row using PyArrow, keeping its schema and all PNG and mask bytes intact: `class_id=999999`, `box_idx=99`, `xml_ordinal=99`, `corrected_bbox_xyxy=[0,0,1,1]`, `original_bbox_xyxy=[0,0,1,1]` (originally IDs/ordinals `0`, both boxes `[175,184,499,341]`). Invoke `verify_constructed_datasets(config_path=D:/osr_c0_v13.yaml, dataset_root=<copy>, smoke=True, full_pixel_check=True)`; returned `passed=True`, `errors=[]`, `checked_instances=7`. The same FK and pixel checks run in production. Its additional cardinality and set-level ID checks would be unchanged by these alterations.
- **Research impact**: A valid-looking pixel crop paired to a wrong target box or numeric class can survive the independent final integrity receipt, compromise paired comparisons and invalidate class-level and instance-level analysis. This is a verification vulnerability. No mislabel or mapping corruption was observed in the original verified C0 smoke or an actual production dataset.
- **Recommended solution**: During final verification join full box provenance and class mapping, check source ID, WNID, class ID/name, box index, original XML ordinal, raw and projected boxes, and canonical instance identifier against independently derived source/XML records and audited per-split identities. Validate required schema and manifest consistency. Include tamper probes for swapped instances, ordinal and class metadata and coordinate mismatch. Keep the writer's native mask checks and source-byte verification.
- **Verification / resolution proof (2026-12-21)**: Final verification independently parses the original XML in its decoded source frame, compares full box identity and canonical WNID/class mapping, and checks original bytes against canonical members and audited per-split IDs in production. Targeted tampered class ID/name, box index, XML ordinal, raw/corrected-box cases all failed closed; real historical and C0 smoke passed. Consolidated affected suite (59/59, 123.429s, exit 0) and final receipt/supervisor checks (3/3, 5.600s, exit 0). Full production verification is still future work.

### `BUG-012` — Final verification is not bound to requested preprocessing configuration

- **Date / severity / status**: 2026-12-21 / `High` / `Verified resolved`.
- **Affected paths and root cause**: `scripts/verify_constructed_datasets.py::verify_constructed_datasets` resolves destination from YAML, derives method from each metadata row, and reports sets of versions and strategies without comparing them to the requested production tuple or pinned repro/config/methodology digest. `scripts/build_supervisor.py::run_post_extraction_pipeline` accepts the verifier's `passed` boolean. `BUG-004` verified launch/proof binding remains resolved; this defect is in final verification.
- **Reproduction**: Create a historical schema `1.3.0` C2 fixture via `_build_synthetic_v13_dataset(filtering_strategy="C2")`; use a separate YAML changing `preprocessing_version` from `'1.2'` to `'1.3'` and strategy from `C2` to `C0`. Both `smoke=True` and the production branch with one-box expected counts/audited IDs (as in BUG-010) returned success. The latter returned `PRODUCTION_COMPLETE_AND_VERIFIED`, `passed=True`, `errors=[]`, even though actual rows were C2 / `1.2`.
- **Research impact**: Wrong-method publication or replacement could be certified as the active extraction, leading to incomparable foreground samples or false evidence of zero DINOv2 use. Historical C2 read compatibility is intentional and should remain available when explicitly requested.
- **Recommended solution**: Bind production verification to requested schema, preprocessing and method, complete canonical schema, run ID, checkpoint and config/implementation/inventory hashes. Check consistency of all rows and report provenance with the expected run, and require the supervisor to validate the receipt against the same expected run and artifacts. Keep explicit historical verification support. Test cross-method rejections in production mode.
- **Verification / resolution proof (2026-12-21)**: Final verification compares requested schema/method to metadata and binds configuration, source fingerprints, schema, inventory, checkpoint, HQ revision and expected run signature with current smoke/regression proof and construction receipt. The C2-under-C0 production-shaped fault injection failed closed; supervisor signature-parity/readiness and historical explicit C2 smoke passed. Consolidated affected suite (59/59, 123.429s, exit 0) and final receipt/supervisor checks (3/3, 5.600s, exit 0). Full production verification is still future work.

### `BUG-013` — Raw nonpositive box can become eligible after endpoint clamping

- **Date / severity / status**: 2026-12-21 / `Medium` / `Verified resolved`.
- **Affected paths and root cause**: `src/source_geometry.py::project` clamps the lower endpoint to `dimension-1` and the upper endpoint to `dimension`, then checks extent only after clamping. `src/storage.py::parse` passes raw coordinates directly to projection. `scripts/audit_imagenet.py::audit_annotations` first rejects nonpositive raw extents.
- **Reproduction**: XML for source `id`, WNID `n01440764`, image/XML dimensions `(10,10)`, EXIF 1 and raw `[10,2,10,4]`. `storage.parse` returned one eligible box with corrected `[9,2,10,4]`, `instance_id=id__box_00`, no issues. The audit would reject the zero-width raw box as `NONPOSITIVE_BOX`.
- **Research impact**: A fabricated one-pixel-wide prompt could change eligibility, shift subsequent stable valid-box indices, and produce foreground from a malformed annotation. The finalized archive audit recorded no such candidate geometry discrepancy, so prevalence and impact on this exact canonical cohort remain unverified; the probe is synthetic. Full archive re-scan was unnecessary for confirmation of the edge case.
- **Recommended solution**: Align the writer's pre-projection eligibility predicate with the audited one, reject nonpositive raw boxes before clamping, preserve independent valid boxes and XML ordinals, and test edge and interior degeneracies. Reconcile affected IDs against the existing audited cohort before approval.
- **Verification / resolution proof (2026-12-21)**: Raw nonpositive geometry now fails before clamping in source_geometry.project. test_pipeline.Tests.test_xml rejected upper-edge width-zero, height-zero and reversed boxes. Both canonical XML archive SHA-256 digests matched the finalized inventory, which already recorded zero invalid raw candidate boxes in each split. Audited Parquet counts 523,115/592,214 train and 49,921/80,364 validation reconcile unchanged to 573,036 originals and 672,578 boxes. Consolidated affected suite (59/59, 123.429s, exit 0) and final receipt/supervisor checks (3/3, 5.600s, exit 0). Full production verification is still future work.

### `BUG-014` — Completion detection and post-build receipt reuse lack run/artifact binding

- **Date / severity / status**: 2026-12-21 / `High` / `Verified resolved`.
- **Affected paths and root cause**: `scripts/build_supervisor.py::_is_build_complete_on_disk` (lines 1143–1168) checks only two production reports, zero reported failed count and released writer lock. It does not require the expected run ID, exact counts, artifact existence or a committed completion receipt. `run_post_extraction_pipeline` (lines 2216–2359) skips verification/geometry when persisted statuses equal `complete`, without revalidating the receipt or binding those statuses to current artifact digests. `src/reports.py::audit` publishes reports before SQLite compaction, so an interruption can leave a completion marker before that final step.
- **Reproduction**: In a temporary directory create only `ImageNet-Instance-Foreground/reports/REPRODUCIBILITY_MANIFEST.json` containing `{"smoke":false,"counts":{"failed":0}}` and `DATASET_INTEGRITY_REPORT.md` beginning `# Production — checks passed`. Call `_is_build_complete_on_disk(root)`; returned `True` with no SQLite, Parquet, PNG, BBox or split manifest. The status-reuse branch is a static finding. The normal first post-build verifier should reject such an incomplete tree, but stale completed statuses could skip that check. No existing live production receipt was present.
- **Research impact**: An interrupted or partially replaced dataset can be misclassified as having completed extraction and bypass normal recovery. A stale status may also suppress final verification after an artifact change. Existing atomically written individual files and SQLite mask recovery protect the normal write path, while this orchestration gap weakens the final state boundary.
- **Recommended solution**: Publish a durable, run-bound completion receipt only after required dataset and checkpoint integrity checks, including compaction status. Validate artifact identities and counts and ensure cached verifier/analysis results refer to that receipt; invalidate stale statuses and resume incomplete work. Include abrupt-stop cases between report publication, compaction and post-verification, and tampered/deleted artifact probes.
- **Verification / resolution proof (2026-12-21)**: Added atomic construction receipt after successful publication and SQLite compaction, binding exact counts, run signature and content hashes of all outputs; stale temporary replacements of already audited artifacts are cleaned under writer lock. Full atomic verification and geometry receipts bind the current artifacts and implementation. The completion fault tests rejected incomplete/uncompacted, wrong signature, missing/tampered content (including unchanged timestamps), stale verification receipts and fake report-only trees. Recovery suite and supervisor post-extraction automation tests passed; cached COMPLETE statuses cannot skip invalidated receipts. Consolidated affected suite (59/59, 123.429s, exit 0) and final receipt/supervisor checks (3/3, 5.600s, exit 0). Full production verification is still future work.

### `BUG-015` — Final verifier accepts impossible expansion and component metadata

- **Date / severity / status**: 2026-12-21 / `High` / `Verified resolved`.
- **Affected paths and root cause**: `scripts/verify_constructed_datasets.py` checks C0 raw and filtered area equality, lack of rejection and feature metadata, and decoded packed-mask count against `foreground_pixel_count`. It does not require the expanded area to equal that count and be at least the raw area, derive and verify the adaptive radius and added count, or reconcile accepted component IDs with the component diagnostics. `src/instance.py::extract` and `verify` enforce more of these invariants during writing, including retention of all raw pixels and expanded-area equality. Final independent verification needs to protect the published metadata as well as the PNG and mask.
- **Reproduction**: Copy the verified C0 smoke directory into a disposable temporary directory. The first Parquet row has raw/filtered 17,723 px, expanded/foreground 18,531 px, radius 1, 808 additional pixels and two accepted component IDs. Change only `expanded_mask_area_px=1`, `boundary_expansion_radius_px=99`, `additional_retained_px=-1`, `accepted_component_ids=[]`; retain schema, all original PNG/mask bytes and their digests. Run `verify_constructed_datasets(..., smoke=True, full_pixel_check=True)` with C0 config. Returned `passed=True`, `errors=[]`, seven checked instances. The same metadata checks run in production.
- **Research impact**: Incorrect topology/retention/expansion metadata could survive a passing pixel check and lead to invalid conclusions about native foreground loss and boundary contamination, or incorrect downstream QC stratification. This probe demonstrates acceptance of inconsistent metadata, while the original smoke was kept intact and no production corruption has been observed.
- **Recommended solution**: Independently verify expanded/stored foreground equality, raw/filtered/expanded monotonicity, exact added area, radius derived from the approved policy, component count/ID/area consistency against diagnostics, and nonempty/empty invariants. Keep existing stored-mask digest, tight geometry and source RGB checks. Spot replay of predicted raw masks is a separate validation requirement because the frozen design stores only the final mask permanently.
- **Verification / resolution proof (2026-12-21)**: Shared C0 metadata validation checks retained component rank, IDs, area, reference fraction, no rejection, raw/filtered/expanded monotonicity, adaptive radius, added count and decoded mask membership. Final verifier reconciles component diagnostics and bbox-external pixels. Fault injections for impossible expansion, radius, additions and missing accepted IDs failed closed, as did packed-mask corruption; C0 smoke and synthetic tests passed. Consolidated affected suite (59/59, 123.429s, exit 0) and final receipt/supervisor checks (3/3, 5.600s, exit 0). Full production verification is still future work.

### `BUG-016` — Healthy inventory staging misclassified as a writer stall

- **Date / severity / status**: 2026-12-21 / `High` / `Confirmed` (operational workaround active).
- **Affected paths and root cause**: `scripts/build_supervisor.py::_infer_phase_and_exemption` and the process progress watchdog classify an existing SQLite checkpoint with zero rows as ingestion, even while `src/storage.py::inventory` stages complete XML archives before emitting the Inventory marker. The watchdog tracks DB progress and verification markers, with no corresponding staging-progress counter. At the default 1,800-second stall threshold a healthy staging operation can therefore appear stalled.
- **Observed production evidence**: `run_prod_c992530a1e9c`, first build PID 7588: the 2026-12-21 supervisor log records a stall at 15:09:34 IST (1,800.1s, sources=0, instances=0, phase=original_image_ingestion), owned-process termination after the 60-second cooperative stop window, then a retry at 15:11:02 IST. A second termination after a cooperative stop is logged at 15:24:41 IST (the initiating reason for that stop is not established by the log). A new supervisor started at 15:25:51 IST and a builder launched at 15:26:03 IST. Read-only inspection at 09:58–10:01 UTC found 124,559 committed training XMLs (62,621,555 B) in staging, the expected unchanged SQLite signature, and no source or foreground rows yet. Both the live supervisor PID 60712 and its registered scheduler action carried `--stall-seconds 21600` (6 hours). Current builder archive-read counters increased, the writer lock remained held, and no persistent STOP or consecutive failures were observed.
- **Operational mitigation**: The already-applied six-hour stall threshold is active for this run and future scheduled invocations. Its origin is not inferred. Preserve the active writer and the signature-bound staging artifacts. No source, supervisor code, scheduler settings, or dataset payloads were modified by this check.
- **Research impact**: Repeated false stall recovery wastes input hashing/staging time and delays construction. No actual data-integrity failure was observed.
- **Recommended solution**: In a separately reviewed operational repair, track durable annotation staging progress or distinguish the pre-Inventory phase from true source-ingestion stalls, with recovery tests and cooperative stop semantics. Do not alter the active production implementation/signature merely to change watchdog behavior.
- **Verification state**: Confirmed log evidence and observed runtime override, not a verified code resolution. Monitor actual staged file growth and subsequently persisted source rows. The six-hour interval mitigates the observed early timeout, with its effectiveness to be confirmed by further progress.
- **Operational follow-up (2026-12-21 13:03 UTC)**: Both staging directories reached the expected counts (544,546 train and 50,000 validation XMLs); stdout emitted `Inventory 1331167` and SQLite advanced to 66,000 source rows, zero instances with the same signature. Same supervisor and writer remained active with exactly one historical stall/retry. This verifies the mitigation through staging and into ingestion. The underlying watchdog design remains a confirmed defect without a code repair.

### `BUG-017` — Ingestion progress uses the annotation count instead of the enumerated inventory

- **Date / severity / status**: 2026-12-21 / `Medium` / `Confirmed` (observability only).
- **Evidence / reproduction**: Active run `run_prod_c992530a1e9c` emitted `Inventory 1331167` in `D:/OSR-Datasets-v1.3-c0/logs/build_supervisor_20261221-152603.out.log`, corresponding to the enumerated full train/validation image inventory. At 13:03:06 UTC the supervisor reported 64,000 processed sources out of 594,546 (10.7645%), with 12,736 s estimated remaining. A later read-only `SELECT COUNT(*) FROM sources` returned 66,000, or approximately 4.96% of the actual enumerated inventory. The source table includes excluded images without an eligible XML. These are processed-source rows, not an eligible cohort count.
- **Affected paths and root cause**: `scripts/build_supervisor.py::_load_expected_totals` derives the denominator from `train_xml_count + validation_xml_count`; progress snapshots and `collect_live_status` cap `ingested_sources_total` with `min(raw_count, tot_inv)` and calculate ingestion percentage and ETA from that value. The builder's `Inventory` marker uses `len(items)`, including unannotated images. `_infer_phase_and_exemption` separately uses the parsed inventory marker; this issue is confirmed in telemetry, not a demonstrated data or completion-gate failure.
- **Impact / workaround**: The progress report may reach an apparent 100% before ingestion truly finishes, and the ingestion ETA may be too short. Use the current run's Inventory marker and read-only raw source-row count for live ingestion progress; retain independently verified expected eligible-source and box counts for extraction planning. No running writer, code, configuration, or payload changes authorized by this check.
- **Recommended solution**: For separately reviewed supervisor-only remediation, keep XML count, enumerated source count, processed rows, eligible source count and eligible instance count distinct. Derive the full-image ingestion denominator from the validated builder Inventory marker and preserve actual processed-row counts; test progress/ETA during normal and resumed ingestion, including unannotated sources.
- **Verification state**: Confirmed against live logs, status, raw SQLite count and code. Production data integrity remains pending normal full post-build verification.
