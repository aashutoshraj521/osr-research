# OSR Research — Centralized Bug & Defect Tracker

This document is the single authoritative register for all known bugs, defects, regressions, and documented architectural/operational constraints across the `osr-research` project — covering dataset extraction, image preprocessing, data loading, dimension bucketing, noise composition, all six recognition architectures (`ResNet-50`, `Standard ViT-B/16`, `Hiera-Base`, `DINOv3`, `ConvNeXt V2`, `SigLIP 2`), OSR detector implementations, and training/evaluation/reproducibility.

## Governance & Allowed Values

- **Mandatory workflow**: Read this register before starting any implementation, audit, or verification task (see [`AGENTS.md`](../AGENTS.md) and [`AGENT_WORKFLOW.md`](AGENT_WORKFLOW.md)). Log newly discovered defects immediately as `Suspected` or `Confirmed` with factual evidence. Transition issues to `Verified resolved` **only** after recorded verification commands pass.
- **Allowed `Severity` values**: `Critical` | `High` | `Medium` | `Low`
- **Allowed `Status` values**: `Suspected` | `Confirmed` | `Deferred` | `In progress` | `Fixed — awaiting verification` | `Verified resolved` | `Closed — not a defect`

## Subsystem Coverage Matrix

| OSR Project Subsystem | Tracked Entries / Verified Operational Status |
| --- | --- |
| Dataset extraction (`HQ-SAM 2`, `C0 + D_adapt`, `D:/OSR-Datasets-v1.3-c0`) | `BUG-001`, `BUG-004`, `BUG-008` |
| Image preprocessing & acquisition (`decode`, `EXIF`, `D_adapt`, archives) | `BUG-006`, `BUG-008` |
| Data loading & schema/manifest compatibility (`storage.py`, `METADATA_SCHEMA.json`) | `BUG-003`, `BUG-007` |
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
