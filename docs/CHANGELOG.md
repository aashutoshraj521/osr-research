# Change log

## 2026-12-07

Migrated the approved 2026-12-05 record to Markdown without changing methodology v1.0. Retired the DOCX from maintenance. Added repository instructions, status tracking, directory placeholders and ignore rules.

## 2026-12-07 — v1.1

Added the source-copy and centred foreground pipeline, reproducibility policy, 60-field schema validation, tests and local reporting in 9e7cdbd. Recorded verified smoke results separately from blocked production construction.

## 2026-12-08 - v1.2

Completed the aa4f207 handover in afa16b7 with a single Arrow contract, packed final masks, SQLite recovery, selective archive reads and production checks. Verified seven unchanged RGB and mask pairs. Added regression, capacity measurement, annotation inventory and resumable transfer tools with loopback tests. Recorded eight unreadable validation members and kept production blocked. No dataset acquisition or scientific parameter changes.

## 2026-12-08 - Acquisition authorization

Recorded authorization for required CLS-LOC resources and mandatory incremental GitHub checkpoints for Codex and Antigravity. Preserved v1.2 processing and integrity rules.

## 2026-12-08 - Official host connection failure

The annotation manager exhausted metadata retries before receiving data. Recorded the empty transfer state and recovery instructions. Existing validation inputs remain untouched.

## 2026-12-08 - Phase 1 Checkpoint 1 (Acquisition tooling, torrent relocation, & devkit registration)

Added `*.tgz` and `*.torrent` rules to `.gitignore`, implemented local archive `register` and cached-complete reuse in `scripts/download_imagenet.py`, added stdlib-only `scripts/download_torrent.py` (`start`, `status`, `stop`, `recheck`, `verify`) with strict bencode validation and strict-TLS BEP-19 HTTPS transport, and updated inventory/capacity modules (`src/storage.py`, `scripts/inventory_inputs.py`, `src/capacity.py`, `src/build.py`, `src/reports.py`). Relocated the `ILSVRC2012_bbox_train_v2.tar.gz` `.torrent` descriptor to `D:/OSR-Datasets/downloads/torrents/` and registered verified `ILSVRC2012_devkit_t12.tar.gz` (`2,568,145` bytes, MD5 `fa75699e90414af021442c21a62c3abf`, SHA-256 `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953`) in `D:/OSR-Datasets/downloads/download_manifest.json`. All 33 unit and acceptance tests passed.
