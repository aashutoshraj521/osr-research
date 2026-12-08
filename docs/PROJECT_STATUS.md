# Project status

Updated 2026-12-08 | Phase 1 Checkpoint 2 | Devkit & training XML verified; ready for inventory

## Phase 1 Checkpoint 2 — Bounded connectivity check & `ILSVRC2012_bbox_train_v2.tar.gz` acquisition

- **Last updated date**: 2026-12-08
- **Current research phase**: Phase 1 — ILSVRC2012 CLS-LOC acquisition, annotation inventory, and storage reconciliation (Checkpoint 2 complete; full annotation inventory & storage capacity reconciliation next).
- **Approved tasks**: Bounded HTTPS connectivity check to `image-net.org`; acquisition and live piece-recovery verification of `ILSVRC2012_bbox_train_v2.tar.gz` (`20,861,852` bytes, MD5 `9271167e2176350e65cfe4e546f14b17`); verification of both Phase 1 archives via `download_imagenet.py`; Checkpoint 2 sync ahead of Milestone E inventory.
- **Completed implementation**:
  - Executed bounded HTTPS probe to `https://image-net.org/data/ILSVRC/2012/ILSVRC2012_bbox_train_v2.tar.gz`: DNS resolved (`171.64.68.16`, `64:ff9b::ab40:4410`, 11.11s), `HEAD` timed out (`URLError`, 24.03s).
  - Verified relocated Academic Torrents descriptor (`13,329` bytes, `info_hash` `28202f4f8dde5c9b26d406f5522f8763713e605b`, `637` pieces at `32,768` bytes, `986.55 GB` free on `D:`), read-only tracker availability (`academictorrents.com` HTTPS reachable; `tracker.opentrackr.org` UDP reachable, 2 seeders), and strict-TLS BEP-19 HTTPS `archive.org` Range `206` probe (`bytes 0-0/20861852`, plaintext `http://www.image-net.org/...` web-seed rejected).
  - Exercised live recovery on `ILSVRC2012_bbox_train_v2.tar.gz` via `scripts/download_torrent.py`: `start` -> cooperative `stop` mid-transfer (`5/637` pieces, `163,840` bytes paused cleanly with exit 0) -> `status` -> `recheck` (`5/637` pieces verified) -> `start` resume to completion (`637/637` pieces verified), atomic promotion to `D:/OSR-Datasets/downloads/completed/ILSVRC2012_bbox_train_v2.tar.gz`, and registration in `D:/OSR-Datasets/downloads/download_manifest.json` (`acquisition_method: torrent_webseed`).
  - Confirmed `download_imagenet.py verify`, `download_imagenet.py status`, `download_torrent.py verify`, and `download_imagenet.py run --plan configs/annotations.plan.json --approved` all succeed reusing both verified archives with zero redownloads.
  - Confirmed neither `ILSVRC2012_img_val.tar` nor `ILSVRC2012_img_train.tar` was started, and `../test research/data/ILSVRC2012_img_val.tar` remains untouched.
- **Files created or modified**:
  - `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, `docs/CHANGELOG.md`
  - External outputs (outside Git): `D:/OSR-Datasets/downloads/completed/ILSVRC2012_bbox_train_v2.tar.gz`, `D:/OSR-Datasets/downloads/partial/ILSVRC2012_bbox_train_v2.tar.gz.torrent_state.json`, `D:/OSR-Datasets/downloads/download_manifest.json`
- **Commands executed**:
  - Bounded `image-net.org` DNS + HTTPS `HEAD` probe (12s timeout) and `Get-PSDrive D`
  - `scripts/download_torrent.py start` + `stop` + `status` + `recheck` + `start` (resume) + `verify`
  - `scripts/download_imagenet.py verify`, `status`, and `run --plan configs/annotations.plan.json --approved`
  - `tarfile` member safety check and MD5 / SHA-256 verification on `ILSVRC2012_bbox_train_v2.tar.gz`
  - `& "..\test research\.venv\Scripts\python.exe" -m unittest discover -s tests -v` and `git diff --check`
- **Actual measured results**:
  - `ILSVRC2012_bbox_train_v2.tar.gz`: `20,861,852` bytes, MD5 `9271167e2176350e65cfe4e546f14b17` (matches reference), SHA-256 `395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7`, `637/637` torrent pieces verified, `545,546` tar members (`544,546` regular XML files, `1,000` WNID directories, `0` unsafe members).
  - `ILSVRC2012_devkit_t12.tar.gz`: `2,568,145` bytes, MD5 `fa75699e90414af021442c21a62c3abf`, SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953` (reused without redownload).
  - Full test suite: `Ran 33 tests — OK`.
- **Software verification status**: Passed (`33/33` unit and acceptance tests passing; `git diff --check` clean).
- **Known errors and limitations**: Official `image-net.org` endpoint timed out on HTTPS `HEAD`; training XML acquired via strict-TLS BEP-19 `archive.org` web-seed with Academic Torrents piece verification and trusted reference MD5 validation. Existing `../test research/data/ILSVRC2012_img_val.tar` remains damaged and untouched.
- **Pending implementation tasks**:
  1. Milestone E (Checkpoint 3): Extract devkit safely outside Git, run complete training + validation annotation inventory via `scripts/inventory_inputs.py`, reconcile `STORAGE_ESTIMATE.json` against `D:` free space (`986.55 GB` / `918.80 GiB`), export path-sanitized aggregate inventory/storage docs to `docs/storage/`, and stop cleanly ahead of large JPEG acquisition.
- **Research decisions requiring approval**: None (all required ILSVRC2012 CLS-LOC inputs authorized by researcher on 2026-12-08).
- **Paths to supporting files**: `configs/annotations.plan.json`, `scripts/download_imagenet.py`, `scripts/download_torrent.py`, `docs/DOWNLOADS.md`, `D:/OSR-Datasets/downloads/download_manifest.json`, `D:/OSR-Datasets/downloads/completed/ILSVRC2012_devkit_t12.tar.gz`, `D:/OSR-Datasets/downloads/completed/ILSVRC2012_bbox_train_v2.tar.gz`, `D:/OSR-Datasets/downloads/partial/ILSVRC2012_bbox_train_v2.tar.gz.torrent_state.json`.
- **Relevant Git commit identifiers**: Checkpoint 1 at `3a2897b` (Checkpoint 2 commit created immediately following this status update).

## Phase 1 Checkpoint 1 — Acquisition tooling, torrent relocation, and devkit verification

- **Last updated date**: 2026-12-08
- **Current research phase**: Phase 1 — ILSVRC2012 CLS-LOC acquisition, annotation inventory, and storage reconciliation (Checkpoint 1 complete; `ILSVRC2012_bbox_train_v2.tar.gz` acquisition next).
- **Approved tasks**: Implement Phase 1 acquisition/registration/torrent tooling and inventory/capacity reconciliation code; relocate `.torrent` descriptor outside Git; verify and register locally placed `ILSVRC2012_devkit_t12.tar.gz`; checkpoint progress to GitHub before bounded connectivity check and `ILSVRC2012_bbox_train_v2.tar.gz` acquisition.
- **Completed implementation**:
  - Updated `.gitignore` with `*.tgz` and `*.torrent` defense-in-depth rules.
  - Added `register` action (`--plan`, `--file`, `--move` without requiring `--approved`) and local-complete `HEAD`-skipping reuse to `scripts/download_imagenet.py`.
  - Added stdlib-only `scripts/download_torrent.py` (`start`, `status`, `stop`, `recheck`, `verify`) with strict bencode parsing, raw-slice `info_hash` check, read-only tracker probe (`numwant=0`, zero upload/seeding), strict-TLS BEP-19 HTTPS `url-list` allowlist (`archive.org` / `*.archive.org`, `image-net.org` / `www.image-net.org`), per-32 KiB piece SHA-1 checkpointing, full MD5 + archive validation, and plan-compatible `download_manifest.json` registration.
  - Updated `src/storage.py`, `scripts/inventory_inputs.py`, `src/capacity.py`, `src/build.py`, and `src/reports.py` for safe devkit extraction, 1,000-WNID / 50,000-validation reconciliation, class distribution output, and inventory-backed storage capacity estimation.
  - Relocated `ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent` (`13,329` bytes) from repository root to `D:/OSR-Datasets/downloads/torrents/`.
  - Verified and registered `ILSVRC2012_devkit_t12.tar.gz` into `D:/OSR-Datasets/downloads/completed/ILSVRC2012_devkit_t12.tar.gz` and `D:/OSR-Datasets/downloads/download_manifest.json` (`acquisition_method: local_register`); repo root contains zero archives or `.torrent` files.
- **Files created or modified**:
  - `.gitignore`
  - `scripts/download_imagenet.py`
  - `scripts/download_torrent.py` (new)
  - `scripts/inventory_inputs.py`
  - `src/storage.py`
  - `src/capacity.py`
  - `src/build.py`
  - `src/reports.py`
  - `tests/test_download.py`
  - `tests/test_pipeline.py`
  - `tests/test_phase1_acceptance.py` (new)
  - `docs/PROJECT_STATUS.md`, `docs/DOWNLOADS.md`, `docs/CHANGELOG.md`
- **Commands executed**:
  - `git status -sb` and `git fetch origin`
  - `scripts/download_imagenet.py register --plan configs/annotations.plan.json --file ILSVRC2012_devkit_t12.tar.gz --move`
  - `scripts/download_imagenet.py status` and `scripts/download_imagenet.py verify`
  - Tar safety check (`tarfile.open(..., "r:gz")`) and SHA-256 / MD5 digest check on registered devkit
  - `& "..\test research\.venv\Scripts\python.exe" -m unittest discover -s tests -v`
  - `git diff --check`
- **Actual measured results**:
  - `ILSVRC2012_devkit_t12.tar.gz`: `2,568,145` bytes, MD5 `fa75699e90414af021442c21a62c3abf`, SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953`; tar inspection: `18` members (`15` regular files, `3` directories, `0` unsafe members).
  - Relocated `.torrent` descriptor: `13,329` bytes at `D:/OSR-Datasets/downloads/torrents/ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent`.
  - Existing `../test research/data/ILSVRC2012_bbox_val_v3.tgz` (`2,221,290` bytes) and `../test research/data/ILSVRC2012_img_val.tar` (`6,744,924,160` bytes, damaged) verified untouched.
  - Full test suite: `Ran 33 tests in 79.652s — OK` (`test_archives`: 2, `test_download`: 10, `test_phase1_acceptance`: 3, `test_pipeline`: 18).
- **Software verification status**: Passed (`33/33` unit and acceptance tests passing; `git diff --check` clean).
- **Known errors and limitations**: `ILSVRC2012_bbox_train_v2.tar.gz` has not yet been acquired; live connectivity to `image-net.org` and Academic Torrents web-seed remains to be checked in Milestone D. Existing `../test research/data/ILSVRC2012_img_val.tar` remains damaged and untouched.
- **Pending implementation tasks**:
  1. Milestone D (Checkpoint 2): Bounded connectivity check to `image-net.org`, acquisition of `ILSVRC2012_bbox_train_v2.tar.gz` (`20,861,852` bytes, MD5 `9271167e2176350e65cfe4e546f14b17`) via HTTPS or `scripts/download_torrent.py` (exercising `stop`, `recheck`, `start`, and `verify`), and manifest registration.
  2. Milestone E (Checkpoint 3): Full annotation inventory (`scripts/inventory_inputs.py`), `STORAGE_ESTIMATE.json` reconciliation, and sanitized aggregate export to `docs/storage/`, stopping cleanly ahead of large JPEG transfers.
- **Research decisions requiring approval**: None (all required ILSVRC2012 CLS-LOC inputs authorized by researcher on 2026-12-08).
- **Paths to supporting files**: `configs/annotations.plan.json`, `scripts/download_imagenet.py`, `scripts/download_torrent.py`, `scripts/inventory_inputs.py`, `docs/DOWNLOADS.md`, `D:/OSR-Datasets/downloads/download_manifest.json`, `D:/OSR-Datasets/downloads/completed/ILSVRC2012_devkit_t12.tar.gz`, `D:/OSR-Datasets/downloads/torrents/ILSVRC2012_bbox_train_v2.tar.gz-28202f4f8dde5c9b26d406f5522f8763713e605b.torrent`.
- **Relevant Git commit identifiers**: Prior `origin/main` at `ee3ef89` (Checkpoint 1 commit created immediately following this status update).

## Acquisition blocked before the first byte

At preparation checkpoint 837d62f and on exit, the verified state is zero downloaded bytes. Automatic approval review blocked detached Start-Process. The [PowerShell run block](DOWNLOADS.md) ran in a session with Python launcher 29272 and worker 14764. The manager exhausted its initial training XML HEAD attempt and four default retries, exiting 1 with URLError. Confirmed both processes absent, status {}, no manifest yet and no partial or completed files. See D:/OSR-Datasets/downloads/logs/20261208-105340.err and .out. No writer remains active.

Separate urllib HEAD checks timed out for the release page and devkit on the official host, including a devkit check on www. DNS resolved and the training connection was observed in SYN_SENT. Hugging Face ILSVRC/imagenet-1k metadata listed 339 entries with no matching archives. A Kaggle listing API probe returned 404. No access restrictions changed. Files changed for this handoff are PROJECT_STATUS.md and CHANGELOG.md. Checks included Get-Process, Get-NetTCPConnection, Test-Path, Get-ChildItem, manager status and git diff --check.

Restore HTTPS access to image-net.org or supply authorized copies of both plan files under D:/OSR-Datasets/downloads/completed. For a network retry repeat the logged block. For local copies verify both reference MD5s and archive structure before offline inventory, since an unrecorded file can still trigger manager HEAD. Verify both entries individually before relying on manager verify. Reconcile labels and counts, update capacity and prove live recovery before large transfers. Original damaged JPEG tar untouched. No image acquisition, production smoke, construction or final audit has run.

## Acquisition authorization and checkpoint policy

Fetched origin and checked git status -sb and git log -5. Clean main matched 4c94b56. Updated AGENTS.md, README.md, this status, DOWNLOADS.md, CHANGELOG.md and the acquisition paragraph and history in IMPLEMENTATION_RECORD.md. Reviewed with git diff --check. Scientific v1.2 settings and prior verification stand. Both official hostnames timed out on 18-second curl HEAD probes. Get-PSDrive reported 918.80 GiB free on D. Manager status was empty. Follow [download instructions](DOWNLOADS.md) for independent recovery and controls. Resolve checkpoint IDs with git log --oneline -- docs/PROJECT_STATUS.md.

## Transfer preparation after 4068fab

Verified the policy push with git ls-remote origin refs/heads/main. Reviewed scripts/download_imagenet.py and scripts/inventory_inputs.py. Python 3.12.10 plan assertions passed for two distinct official-host entries, 16-byte MD5 values and a combined 29,000,000-byte cap. Get-FileHash -Algorithm MD5 reconfirmed f4cd18b5ea29fe6bbea62ec9c20d80f0 on the existing validation XML. Reuse prior loopback evidence below. No provider range proof yet. Updated this status and [exact PowerShell commands](DOWNLOADS.md). Run git diff --check before commit.

## Prior implementation and evidence at 4c94b56

Approved scope covers storage optimization, correctness, capacity measurement and acquisition preparation. Inspected main, origin, history and the aa4f207 handover after fetch. Commit afa16b7 updates src, configs/production.yaml, configs/METADATA_SCHEMA.json and pipeline tests. This follow-up adds scripts/{regression,measure_storage,inventory_inputs,download_imagenet}.py, tests/test_download.py, configs/annotations.plan.json, docs/storage, docs/DOWNLOADS.md and updates README, record, dataset card, status and changelog. Resolve its commit with git log -1 --diff-filter=A -- scripts/download_imagenet.py.

Using the existing sibling test research Python environment, pinned upstream and both verified checkpoints, ran these commands from the checkout.

| Command | Observed result |
| --- | --- |
| python -m unittest discover -s tests -v | 22 passed in 34.886 s. Loopback includes a new process resuming at byte 4,194,304, byte equality, completed-file reuse, pause, retries, changed validators, ignored or invalid ranges, denial, 416 and corruption. |
| python -u src/build.py --smoke twice | D:/OSR-Datasets/smoke-v1.2, 5 sources, 7 prompts, 3 passed QC, 4 flagged in 40.34 s. Restart reused 7 with zero new in 7.94 s. |
| python scripts/regression.py | [All seven matched](storage/regression.json), 51 shared fields and one diagnostic replay checked. 49.01% smaller. Historical smoke-v1.1 preserved. |
| python scripts/measure_storage.py | [128 sources and 206 instances](storage/sample.json), 34,693,891 logical bytes, 55,128,246 observed peak. |
| python src/build.py --estimate-storage | [Storage assumptions](storage/README.md). About 161.28 GB steady and 359.61 GB incremental peak with replacement validation archive. |
| python scripts/inventory_inputs.py --help | CLI checked. Real inventory requires official devkit and training XML. |
| Get-FileHash, Python tarfile and Pillow checks, Get-PSDrive, metadata-only HEAD and Kaggle inspection | [Archive audit](storage/archive_check.json) and [acquisition notes](DOWNLOADS.md). |

## Blockers and next authorized work

Local validation XML archive is complete by count and matches its reference digest. The 80,477 provisional boxes require official label reconciliation. Eight validation JPEG members failed identification and RGB decoding. The archive checksum differs from reference. Preserve originals and obtain a verified replacement or verified repair before production. No training archive, training XML or devkit found. Official server timed out and byte recovery on a live provider remains unverified.

Acquire the two [phase one archives](DOWNLOADS.md), inventory candidates, re-estimate storage and proceed directly to verified image acquisition when checks pass. Finalize checksums and counts, run smoke and regression with the production configuration, build both datasets, inspect duplicate conflicts and audit outputs. No method decisions pending. No training, new benchmarks or OSR evaluation.

## Historical v1.1 snapshot, superseded by the checks above

Updated 2026-12-07 · Methodology 1.1 · Production construction blocked

## Approved scope and implementation

Build ImageNet-BBox and ImageNet-Instance-Foreground for official train and validation. Commit 9e7cdbd adds src/{build,storage,vision,instance,reports}.py, tests/test_pipeline.py, configs/production.yaml, requirements.txt, README.md, docs/IMPLEMENTATION_RECORD.md and docs/DATASET_CARD.md. This update adds docs/smoke aggregate reports and updates project status and change log. Base setup was 40e35d3.

## Evidence

PowerShell Get-FileHash verified both checkpoints. The existing test research Python 3.12.10 environment ran the following commands with Git on PATH.

- python -m unittest discover -s tests -v passed 7/7.
- python src/build.py --smoke extracted 7/7 instances on five validation sources in 27.61 seconds. A restart reused all seven in 2.67 seconds. Three passed QC and four were flagged. All 57 PNG hashes including the contact sheet matched the earlier development run.
- python src/build.py stopped on insufficient projected space before production ingestion.

See [smoke results](smoke/DATASET_GENERATION_REPORT.md), [audit](smoke/DATASET_INTEGRITY_REPORT.md) and [environment](smoke/REPRODUCIBILITY_MANIFEST.json). Local outputs are under D:\OSR-Datasets\smoke-v1.1, including ImageNet-Instance-Foreground\reports\contact.png. Earlier development smoke data remains separate under D:\OSR-Datasets\smoke.

## Blockers and remaining work

The sibling research directory contains ILSVRC2012_img_val.tar, 36,149 validation XML files and a partial extracted JPEG cache. Training photos, train XMLs and official devkit were not found. Official host requests timed out. Hugging Face returned 403. Kaggle browsing now works. Competition access remains gated. Supply authorized complete inputs, extract the full validation archive and provision sufficient storage. Estimated output with allowance is 1.68 TB versus 986.56 GB free on D:. Rerun smoke after configuring a fresh destination, then construct both datasets, inspect duplicate candidates, audit full manifests and publish aggregate results.

No new research decision is required for smoke verification. The implementation uses exact matching raw boxes, corrected boxes, WNID and nonempty final masks for automatic duplicate confirmation. Other candidates require review. Full-scale throughput, source integrity and devkit ingestion remain unverified. Python warning capture may miss native decoder stderr. Source index construction requires memory for all paths. No training or OSR evaluation ran.

## Readiness check · 2026-12-07

The former download hold ended on 2026-12-08. At 6fa8be1 the signed-in Kaggle Data page listed 2,025,721 files totaling 167.62 GB. It still required joining and accepting rules. No competition enrollment, terms acceptance, transfer or production run occurred. Kaggle lists mapping and solution files. The current loader requires devkit meta.mat and ILSVRC2012_validation_ground_truth.txt, whose inclusion could not be verified.

Rechecked with git status, git ls-remote, Get-PSDrive, nvidia-smi, python -m unittest discover -s tests -v and read-only Python tarfile, SQLite and Parquet checks. The validation tar contained 50,000 distinct JPEG stems. All 36,149 local XML stems matched, leaving 13,851 without local XML. This was an inventory check, not a full decode. The configured train images, train XMLs, extracted validation directory and devkit are absent. CUDA and both weight hashes passed. All seven tests passed. Smoke code and config hashes matched. All seven saved instances passed artifact and pixel checks. Master and final tables contained seven unique IDs each, with 60 and 22 columns respectively. Only docs/PROJECT_STATUS.md changed. No methodology change.

## Historical setup

Updated 2026-12-07 · Repository setup · Methodology v1.0

## Approved and completed work

Inspected the initial README and Git configuration. Migrated the approved preprocessing specification, established repository rules and initialized project tracking. The active method is C2 with adaptive dilation.

Updated [README](../README.md). Added [AGENTS.md](../AGENTS.md), [.gitignore](../.gitignore), [implementation record](IMPLEMENTATION_RECORD.md), [change log](CHANGELOG.md), this status file and .gitkeep in configs, src, scripts, tests and results.

## Verification

PowerShell Get-ChildItem and Get-Content inspected the checkout. Get-FileHash measured the original Downloads/OSR_Research_Implementation_Record.docx SHA-256 as
`522d85901f7ad2a329c22566643c8f98b84193ea6b4005748ae9710c40e8a64c`.

PowerShell ZipFile.OpenRead and XML traversal extracted word/document.xml. Ordered text matched after removing Markdown formatting and normalizing whitespace. All 8 tables matched row widths across 88 rows and 239 cells, including 60 schema fields. Archive metrics are historical. No executable pipeline, dataset checks, training or benchmarks ran during setup.

## Git provenance

Base commit `ceb7cb50099ec9084353481c48ddf0cd28f510bd`. Git was outside PATH, so use the local Programs/Git/cmd/git.exe. Setup workflow uses git status, git add, git diff --cached --check, git commit and git push origin main. Resolve the setup commit with `git log -1 --diff-filter=A --format=%H -- docs/IMPLEMENTATION_RECORD.md`.
