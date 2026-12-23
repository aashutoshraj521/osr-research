# Windows storage audit and migration plan

2026-12-22. Initial audit of production C0 + D_adapt run `run_prod_c992530a1e9c`.

## Capacity and placement

Capacity measured during the audit (logical volume bytes, decimal GB in parentheses).

| Volume | Physical device | Total bytes | Used bytes | Free bytes |
| --- | --- | ---: | ---: | ---: |
| C: | FLEIN001TA87MC0, NVMe SSD | 1,022,878,543,872 | 254,465,458,176 | 768,413,085,696 |
| D: | ATA HGST HUS722T1TAL, rotational HDD exposed through RAID | 1,000,186,310,656 | 250,324,008,960 | 749,862,301,696 |

The system has a Xeon w7-2595X (26 cores, 52 logical processors), 137,060,737,024 B installed RAM and RTX 4000 Ada (20,475 MiB VRAM).

- Active construction root: `D:/OSR-Datasets-v1.3-c0`; effective immutable launch config: `D:/osr_c0_v13.yaml`. Original JPEGs and matching XML are in `ImageNet-BBox/{images,annotations}` and native PNGs in `ImageNet-Instance-Foreground/images`. The latter currently contains its class mapping and effective config. Final Parquet, reports, split lists and aligned packed masks are published during the final audit.
- Checkpoint: `state.sqlite` in the active root (2,722,590,720 B at 06:54:54 UTC); supervisor and checkpoint telemetry: `build_progress.json`, `supervisor_state.json`, `PROGRESS_REPORT.md`, `logs/`. Post-build evidence will appear under `D:/OSR-Datasets-v1.3-c0-analysis`. The construction writer lock is held.
- Acquisition root: `D:/OSR-Datasets`. The bounded inventory of `downloads` was 154,668,209,437 B (43 files including logs and state), `inventory` 177,128,013 B, `devkit` 371,275 B, and historical smoke/capacity fixtures approximately 12.64 MB. Active XML staging held 594,546 files, 309,650,845 B. All four download manifest resources report complete; training image archive 147,897,477,120 B, 70,524/70,524 pieces; validation 6,744,924,160 B, 3,217/3,217 pieces. Residual partial directory contains torrent state JSON files. Original validation XML is referenced from the sibling experimental data directory on C:; preserve its verified bytes and reference.
- The production launch reported 831,448,715,264 B free on D:. The observed subsequent volume allocation increase was approximately 81.59 GB. This includes all changes on D: since launch. A recursive census of the live original-image tree was stopped when it visibly competed with extraction. Exact separate file totals and sizes will be obtained once the writer is idle.

The launch capacity model estimated 71.03 GB JPEGs, 0.36 GB XML, 48.87 GB final PNGs, 0.57 GB compressed masks, 7.44 GB other QC metadata, and approximately 136 GB steady-state storage including checkpoint and filesystem allowances. Its streaming peak was 170.82 GB. Using the launch PNG estimate and the observed initial processing fraction of about 17%, current PNG payload is provisionally around 8 GB; class, image size, and mask geometry bias this estimate. The final projection is based on the earlier validation sample and is not a final measured size.

Recommended destination is `C:/OSR-Training/v1.3-c0/{ImageNet-BBox,ImageNet-Instance-Foreground}`, containing both dataset trees, the compacted database and the original construction receipt. Keep study configuration/cohort files in `C:/OSR-Training/study` and future model runs in `C:/OSR-Training/runs`, partitioned by architecture, trial and condition. Preserve the original acquisition archives and copy the runtime-required archives and evidence to C: during separately authorized migration. Both training datasets fit simultaneously: at 136 GB projected final allocation and a 20% C: reserve (204.58 GB), approximately 427.8 GB remain for training artifacts and other system growth. Even budgeting 171 GB for staging leaves approximately 392.8 GB. Recompute the capacity gate using measured final allocation and the approved checkpoint retention budget. Sequential staging is only a contingency if the final workload exceeds that envelope and must give each condition identical NVMe data access.

## Relocation procedure after verified completion

1. Wait for the production supervisor to finish construction, full strengthened verification and geometry analysis. Confirm matching run signatures and receipts, no writer or post-build verification process, released writer lock, compacted database, and no partial artifacts. Capture final counts, file sizes, volume free space and the SHA-256 of the original effective YAML and receipts. Keep extraction, scheduler and archive references at D: until this gate passes.
2. Use a fresh destination with enough space for both dataset trees and their database, plus the 20% Windows reserve. Copy with Robocopy, bounded retry, restartable mode and persistent per-directory logs. A future retry must use the same source and destination. Preserve data, attributes and timestamps. Example commands for the completed dataset only:

   ~~~powershell
   $source = 'D:/OSR-Datasets-v1.3-c0'
   $target = 'C:/OSR-Training/v1.3-c0'
   $log = 'C:/OSR-Training/migration.log'
   foreach ($dataset in @('ImageNet-BBox', 'ImageNet-Instance-Foreground')) {
       robocopy (Join-Path $source $dataset) (Join-Path $target $dataset) /E /Z /COPY:DAT /DCOPY:DAT /R:3 /W:5 /XJ /LOG+:$log
       if ($LASTEXITCODE -ge 8) { throw "Dataset copy failed: $dataset ($LASTEXITCODE)" }
   }
   robocopy $source $target state.sqlite construction_complete.json /Z /COPY:DAT /R:3 /W:5 /LOG+:$log
   if ($LASTEXITCODE -ge 8) { throw "Checkpoint copy failed ($LASTEXITCODE)" }
   ~~~

   These commands are a planned procedure and have not run. Preserve original analysis receipts, configuration and any necessary run logs as provenance; the authoritative archived copies remain on D:. Runtime independence additionally requires the acquisition copies described below.
3. Independently compare the complete source and destination file sets (relative path, size, SHA-256 per file), reject extras, missing paths and links, and preserve timestamps. Reuse `src/completion.py::read_construction(root, signature, deep=True)` on each root and compare its recorded artifact snapshot including both trees and compacted SQLite. Compare the construction receipt bytes directly. Record the matched run ID, signature, dataset counts, snapshot digest, source/destination roots, copy log and verification time in an external migration receipt. Reject any mismatch and resume copying only after diagnosing it.
4. Validate that the original and foreground Parquet references are root-relative, all referenced files exist on the target, sample IDs/class mapping/splits/masks agree, and both image loaders read their matched examples. Do not rewrite existing reproducibility evidence or checkpoint signatures. Run the shared production data gate and architecture-specific read-only data validation commands after any necessary location-support change and once the approved cohort is available.
5. On success, update the centralized external study's configured `bbox_root` and `foreground_root` to the C: paths. Verify the full training evidence contract and retain the original D: build YAML and source tree as archival evidence. Record the actual results in project status and update the implementation record only after the storage configuration and migration procedure have been successfully verified.

### Provenance and architecture consumers

The shared study JSON supplies `bbox_root`, `foreground_root`, `class_split`, `cohort`, `production_config` and optional paired settings. Paths resolve relative to that JSON. ViT and Hiera use `standard_vit.study.load_cohort`; DINOv3 uses the same canonical cohort through its data reader, and ConvNeXt V2, ResNet-50 and SigLIP 2 use the shared production approval gate. OSR authorization also uses the shared cohort. `standard_vit.data.rooted` requires portable root-relative image paths. This is the integration point for the NVMe layout.

The canonical build receipt includes the original root and YAML hash in its signature. The current shared cohort gate specifically requires the two dataset paths to be under the build YAML's original destination and checks the recorded source root and config digest. Simply changing YAML destination or editing the immutable manifest would invalidate provenance. A finalized relocation must introduce explicit verified alternate-location evidence to this shared gate (including the same construction signature and artifact snapshot), preserving original build config/provenance and allowing the two verified target roots together. Verify this with valid and tampered/missing/wrong-root receipt cases and each architecture's normal read-only consumer path before switching the study. The source supervisor and build verifier retain their original path configuration. Do not repoint an unfinished extraction: it would also require an independently tested continuation protocol binding the existing SQLite signature and validated run to the relocated root. That work requires separate earlier-migration approval.

## Timing and performance

Two observations were made using Windows physical-disk performance counters, processor counters, NVIDIA SMI and the supervisor's committed counts. The initial 19-sample observation (06:51:28–06:55:05 UTC) overlapped a directory census. The census temporarily drove D: to 100% active time, so it was stopped. Use the independent 19-sample window 06:54:06–06:57:26 UTC for normal extraction performance. No write benchmark or full data scan was run during that clean window.

| Metric (mean of 19 snapshots) | C: | D: |
| --- | ---: | ---: |
| Read throughput (MB/s, decimal) | 0.037 | 0.506 |
| Write throughput (MB/s, decimal) | 0.433 | 1.226 |
| Active time (% from 100 minus idle) | 1.77 | 22.35 |
| Queue length | 0.025 | 0.052 |
| Average transfer latency (ms) | 2.58 | 0.64 |

D: sample active time ranged 15.81–33.04%, queue 0.018–0.106 and latency 0.209–1.390 ms. C: and D: have different workloads during this observation; the controller/OS caches and request mixes affect the latency counters. The physical NVMe technology favors random access and concurrent training loader reads, but these live counters are not a matched storage benchmark or an estimate of either device's maximum bandwidth. Deliberate disk saturation would compete with the writer.

CPU mean 50.65% (43.96–54.01% across 52 logical CPUs), sampled GPU compute utilization mean 36.68% (0–87%), VRAM mean 4,042 MiB of 20,475 MiB. The earlier observation recorded about 90,000 MiB available RAM, approximately 31% of installed RAM in use. Memory capacity was not pressured. GPU samples are instantaneous, so they cannot establish per-stage time distributions.

Committed snapshots advanced from 113,513 to 114,324 instances and 81,393 to 82,199 distinct sources over 210.508 s of checkpoint time. This gives 3.85 instances/s and 3.83 source images/s. Progress is 17.00% of 672,578 expected instances. The existing `images_per_hour` field reflects prior ingestion (not extraction); the independent distinct-source delta above is used here. Source counts increase when a source has at least one committed instance. No extraction failure rows were observed in the independent read-only SQLite check, and builder stderr was empty.

Code inspection shows sequential source loading/decoding, model encoding, per-box segmentation, CPU component diagnostics/dilation/crop/mask packing and PNG publication followed by a SQLite commit per instance. Current instrumentation reports cumulative object rates and supervisor checkpoint deltas; separate stage timings are unavailable. Sustained CPU activity, intermittent GPU activity, low D: queue and idle headroom favor a mixed CPU-side processing and CPU/GPU synchronization limitation over sustained storage saturation. Per-stage instrumentation, CPU thread profiles and a controlled equivalent storage trial would be necessary to isolate exact contributions. The directory-census slowdown demonstrates that competing random metadata reads can hurt the writer, so avoid parallel large scans or copies during extraction.

At the clean-window rate, 558,254 remaining instances require about 40.25 hours, projecting 2026-12-23 23:12 UTC (2026-12-24 04:42 IST), excluding final audit/verification and geometry. The earlier rolling estimate was about 38 hours; class-dependent rates and recent stalls change the projection. No C: extraction rate was measured. For sensitivity, an otherwise identical C: run 5% faster would need 38.33 hours (1.92 h gross saving), and a 20% faster run would need 33.54 hours (6.71 h gross saving). Neither improvement is established. At equal rate, early migration adds the cutover interval and produces no extraction-speed saving.

Final audit check at approximately 06:58 UTC: the read-only SQLite count was 114,647 processed instances across 82,522 sources, zero error rows, signature `c992530a1e9cc29bb93f2bc8fd8bdaea115dacdfad97a54d7509837250dfad9a`. Builder stderr length was zero. Supervisor PID 60712 and writer PID 48832 remained alive and the writer lock was held. The supervisor's preceding 600-second rate was 3.3383 instances/s (approximately 46.4 hours of remaining extraction, reflecting the earlier census slowdown as well as normal variation). D: free space was 749,704,544,256 B.

Transfer planning assumptions, not measurements: 136 GB at an effective 30–100 MB/s requires 0.38–1.26 h for one pass. An independent content hash read on each volume adds two passes, with per-file creation/open and metadata overhead across roughly 1.8 million files. Allocate approximately 2–6 hours for final copy and verification and update from actual elapsed bytes/files. An approximately 82 GB unfinished tree would need about 0.23–0.76 h per pass under the same assumptions; allow 1–4 h for copying and hashing, plus unmeasured safe stop/restart and relocation-support validation. Immediate migration lacks evidence of a net time benefit and exposes the checkpoint to relocation-signature mismatch and unfinished-publication risks. Finish on D:, complete normal verification, then stage the verified dataset on C:. No interruption is recommended.

## Implemented relocation-evidence software contract (2026-12-23, `BUG-018`)

The software gate is now implemented and CPU-verified (`src/experiments/relocation.py`, `scripts/verify_relocation.py`, `src/standard_vit/study.py::load_cohort()`, `tests/test_pretraining_integration.py`) — **no files have been moved and none of the commands below have been executed**.

After production extraction completes, strengthened verification passes, and the `robocopy` copy above completes cleanly with `writer.lock` released:

~~~powershell
$py = '..\test research\.venv\Scripts\python.exe'
$orig = 'D:/OSR-Datasets-v1.3-c0'
$dest = 'C:/OSR-Training/v1.3-c0'
$prodCfg = 'D:/osr_c0_v13.yaml'
$relocReceipt = 'C:/OSR-Training/v1.3-c0/relocation_receipt.json'
$migLog = 'C:/OSR-Training/migration.log'

# 1. Read-only deep verification of original + destination copies & receipt publication
#    (preserves original REPRODUCIBILITY_MANIFEST.json root=D:/... untouched!)
& $py -B scripts/verify_relocation.py publish `
    --original-root $orig --destination-root $dest `
    --production-config $prodCfg --output $relocReceipt `
    --migration-log $migLog

# 2. Record the trusted SHA-256 and pass both fields together in dataset.json:
$relocSha = (Get-FileHash $relocReceipt -Algorithm SHA256).Hash.ToLower()
Write-Output "relocation_evidence=$relocReceipt"
Write-Output "relocation_evidence_sha256=$relocSha"

# 3. Standalone deep verification against the relocated roots before activating dataset.json
& $py -B scripts/verify_relocation.py verify `
    --relocation $relocReceipt --relocation-sha256 $relocSha `
    --production-config $prodCfg --destination-root $dest --deep
~~~

In `C:/OSR-Training/study/dataset.json`, point `production_config` to the byte-identical NVMe YAML copy described below, point `bbox_root`/`foreground_root` to `C:/OSR-Training/v1.3-c0/{ImageNet-BBox,ImageNet-Instance-Foreground}`, and add the paired fields `"relocation_evidence"` and `"relocation_evidence_sha256"`. Missing, unpaired, mismatched, altered-root, or tampered evidence fails closed.

## Runtime independence inventory and future commands

The production YAML SHA-256 observed on 2026-12-23 is `492db0ec784ed64545eab7742d40204ce74f7e0b7e00ef6b3c4f111f3920e2b7`. The existing relocation receipt still binds this SHA, original construction signature, run ID and original D: root. Publish with the original YAML to retain its historical path. The subsequent verify and training use the byte-identical C: copy.

| Dependency | Future NVMe location / handling |
|---|---|
| Original and foreground dataset trees, compacted database, completion receipt, reports | `C:/OSR-Training/v1.3-c0`, copied and validated as described above |
| Effective YAML | `C:/OSR-Training/study/osr_c0_v13.yaml`, byte-identical |
| Verified inventory, class distribution, devkit | `C:/OSR-Training/acquisition/inventory` and `devkit`, original evidence bytes |
| Training/validation image archives, train XML and devkit archive, download manifest | `C:/OSR-Training/acquisition/downloads` preserving relative paths and manifest bytes |
| Validation XML (already on C: in sibling research directory) | `C:/OSR-Training/acquisition/external/ILSVRC2012_bbox_val_v3.tgz` |
| Class split/cohort, bucket bank, noise atlas, approval and recipe JSON, resource report | `C:/OSR-Training/study`, generated after gates; all runtime references on C: |
| Model cache and trained checkpoints | explicit C: cache and `C:/OSR-Training/runs`; SigLIP 2 pinned weights/text cache must be available locally |
| Python environment, repo, HQ-SAM weights and source repo | Existing sibling environment and repository on C:. Extraction-only weights and references are archival dependencies; no recognition runtime requires them. |
| Historical raw image directory paths and production logs | Historical YAML fields retain original provenance; use completed dataset trees for loaders. Preserve originals. |

The archives add approximately 154.67 GB to the earlier 136 GB projected dataset budget. At the observed 769.39 GB free on C:, combined projected storage is 290.67 GB, leaving 478.72 GB before reserve and training artifacts. Recalculate with actual completed bytes, 20% reserve and approved checkpoint retention before copying.

After the separate migration authorization and final construction verification, publish relocation evidence as above, then execute these commands (future only):

~~~powershell
$study = 'C:/OSR-Training/study'
$acq = 'C:/OSR-Training/acquisition'
New-Item -ItemType Directory -Force $study, "$acq/external" | Out-Null
Copy-Item -LiteralPath $prodCfg -Destination "$study/osr_c0_v13.yaml"
if ((Get-FileHash $prodCfg).Hash -ne (Get-FileHash "$study/osr_c0_v13.yaml").Hash) { throw 'YAML copy mismatch' }
foreach ($subdir in @('downloads/completed', 'inventory', 'devkit')) {
    robocopy "D:/OSR-Datasets/$subdir" "$acq/$subdir" /E /Z /COPY:DAT /DCOPY:DAT /R:3 /W:5 /XJ /LOG+:$migLog
    if ($LASTEXITCODE -ge 8) { throw "Acquisition copy failed: $subdir" }
}
Copy-Item -LiteralPath 'D:/OSR-Datasets/downloads/download_manifest.json' -Destination "$acq/downloads/download_manifest.json"
Copy-Item -LiteralPath '../test research/data/ILSVRC2012_bbox_val_v3.tgz' -Destination "$acq/external/ILSVRC2012_bbox_val_v3.tgz"
& $py -B scripts/verify_relocation.py verify --relocation $relocReceipt --relocation-sha256 $relocSha --production-config "$study/osr_c0_v13.yaml" --destination-root $dest --deep
~~~

Independently compare the inventory and manifest file hashes to their originals and each archive SHA-256 to the finalized inventory before activating the study. Preserve all original manifest `final_path` values. The study JSON must include `acquisition_root: "C:/OSR-Training/acquisition"`, `production_config: "C:/OSR-Training/study/osr_c0_v13.yaml"`, both relocated dataset roots, the relocation receipt path and its trusted SHA, and existing cohort/class split and selection fields. The runtime maps acquisition paths relative to the original acquisition root into the copy and maps separately sourced XML into `external/`. It validates original manifest path records against historical YAML values while checking copied files and archive digests through the existing verification lifecycle. No historical evidence is rewritten. After all copies and gates pass, verify dataset and training preflight with D: unavailable to the training process before declaring complete independence. No production file copy or movement occurred during preparation.
