# Phase A readiness · 9 December 2026

**Phase B is blocked.** No training JPEG bytes are verified. No acquisition, final inventory, production, inference, classifier training or OSR evaluation was started. Historical smoke trees and the damaged validation tar remain intact.

## Recovery and inputs

Clean main matched fetched 793902a. See [audit](RECOVERY_AUDIT.md) for prior evidence. At startup Win32_Process showed no Python writer. Empty writer.lock, no stop indicator, six log files and empty training logs. The manifest and three piece states agree. Both image info hashes match [the plan](../configs/images.plan.json). The training bitmask is empty of verified pieces. No transfer needs interruption.

| Input | Expected bytes | Logical | Allocated | Verified bytes | Recorded pieces | Complete |
|---|---:|---:|---:|---:|---|---|
| Train XML |20861852|20861852|20865024|20861852|637/637|yes|
| Devkit |2568145|2568145|2568192|2568145|local|yes|
| Validation XML |2221290|2221290|2224128|2221290|local|yes|
| Validation JPEG |6744924160|6744924160|6744924160|6744924160|3217/3217|yes|
| Train JPEG partial |147897477120|0|0|0|0/70524|no|

Windows FileStandardInfo supplies allocation. Rehashed all four present inputs with MD5 against [acquisition references](DOWNLOADS.md). Piece counts are persisted evidence. Full validation decoding of 50,000 JPEGs is historical. The damaged copy with eight failures remains excluded. The current template points to the replacement. D:/osr_phase1.yaml still points to the damaged copy and must stay out of production.

Inventory train.json, validation.json, candidates.json, class_distribution.csv and STORAGE_ESTIMATE.json are present. Summing 1,000 class rows gives 523,966/50,000 source and 593,173/80,477 box candidates across 544,546/50,000 XML files. Combined 573,966 sources and 673,650 boxes await image decoding, EXIF, duplicate and QC checks. No segmented geometry is inferred.

D: free 979,774,304,256 bytes. The [streaming estimate](storage/STORAGE_ESTIMATE.json) includes 71.03 GB source JPEG, 0.36 XML, 48.87 PNG, 0.57 packed metadata, 7.44 other records, 2.10 temporary extraction, 20.05 resume/filesystem overhead (including 2.10 SQLite) and 20.40 safety. Permanent estimate 135.97 GB, peak 325.46 GB including both JPEG archives. Only 147.90 GB remains to acquire. Avoid counting the existing validation tar twice. Actual occupancy awaits production.

## Verification scope

Python 3.12.10, NumPy 1.26.4, Pillow 13.0.0, torch 2.10.0+cu128, CUDA available on NVIDIA RTX 4000 Ada Generation. Both weight hashes match src/vision.py and HQ revision e696978d60352dc9a26b12631cd91781502c6546. No packages changed.

The v1.2 record and schema remain unchanged. Review covered source reuse, independent prompts, 8-connectivity, in-box reference ranking, pooled half-precision embeddings with float32 comparison at 0.300, rejected-pixel guard, EDT thresholds 4096/32768, native centring, black RGB and packed masks. The schema separates source split from foreground source_split. Source and box tables supply provenance, coordinates, labels, EXIF and hashes. Instance rows retain decisions, confidence, areas, crop, padding, translation, checksums, QC and duplicates. Run manifests carry environment and configuration. No new schema or persistent variants.

Read-only replay verified all seven v1.2 images from five sources using EXIF-corrected source bytes, PNG and packbits loading, source-coordinate reconstruction and exact native E3/E4 equality. Historical v1.1 comparison, diagnostic replay and storage reduction were not repeated. E1 uses original sources and official mappings. E2 takes explicit resampling. Synthetic E5 replaces only the boolean complement. Nearest-neighbor alignment is a fixture check. No interpolation or noise policy is selected.

Acquisition review covered plan identity, allowed redirects and TLS, If-Range and 206 offsets/totals, refusal of 200 continuation and 416, bounded retries, atomic checkpoints, lock exclusion, completed reuse, corruption and piece recovery. Controlled process restarts model interrupted sessions. No live outage or reboot test. Torrent SHA-1 never replaces final reference MD5.

## Experimental software only

[Prototype](https://github.com/aashutoshraj521/test-research/blob/985613a/scripts/osr_buckets.py) and [results](https://github.com/aashutoshraj521/test-research/blob/985613a/docs/bucket_fixture.json) remain separate. Fixture Git blob 8df7cb6fc7aaf7cd4f41af04ca164ddd613de004. Deterministic quantile starts on distinct log ratios, Lloyd updates up to 100 rounds, ordered ties, empty removal and duplicate collapse. Snap sqrt(area times ratio) and sqrt(area divided by ratio) to aligned bounds, projecting infeasible shapes onto the small admissible grid. Freeze method and shapes as JSON. Assign by log distance to frozen shapes or minimum rounded padding, then width and height. Grid search enumerates subsets under population and area constraints, minimizing mean sample padding then count and lexicographic dimensions. No general optimality claim. Partition tags are caller assertions.

Seven synthetic shapes include an 80 by 1 outlier. Area 16, alignment 2, bounds 2–8, up to three buckets, minimum population one, batch two, patch two. Square/log/grid mean padding 53.57/28.57/7.14 percent at 112 pixels and 28 patch tokens each. Aggregate equals mean here because areas match. Unequal-area test gives 25 percent mean versus 33.33 percent aggregate. Alternating-column foreground counts 20/32/48 illustrate sampling effects. No semantic inference. JSON records scales, occupancy, internal and external waste, percentiles and utilization. Retain partial batches and stable row indices. Python Random MT19937 uses SHA-256 v1 master 42, operation bucket, epoch and empty other fields. Ordered evaluation uses epoch None. Production masks, approved partitions and researcher review are required before real fitting or architecture decisions. See [experiment plan](EXPERIMENT_PLAN.md).

## Reproduce preparation from repository root

~~~powershell
$py = '../test research/.venv/Scripts/python.exe'
$env:PYTHONPATH = 'src'
& $py -m unittest discover -s tests
& $py scripts/check_ablation.py D:/OSR-Datasets/smoke-v1.2
& $py -m unittest discover -s '../test research/scripts' -p test_osr_buckets.py
& $py '../test research/scripts/test_osr_buckets.py'
~~~

## Researcher-controlled continuation only

Use a standalone PowerShell in the production checkout. The [handoff](DOWNLOADS.md) also covers stop and recheck. Leave a healthy writer alone.

~~~powershell
$py = '../test research/.venv/Scripts/python.exe'
$plan = 'configs/images.plan.json'
$trainIh = 'a306397ccf9c2ead27155983c254227c0fd938e2'
$trainTorrent = "D:/OSR-Datasets/downloads/torrents/ILSVRC2012_img_train.tar-$trainIh.torrent"
$logs = 'D:/OSR-Datasets/downloads/logs'
$tag = Get-Date -Format yyyyMMdd-HHmmss
& $py -u scripts/download_torrent.py start --plan $plan --torrent $trainTorrent --expected-info-hash $trainIh 1> "$logs/train_$tag.out" 2> "$logs/train_$tag.err"
~~~

After completion verify both managers and require the canonical training MD5 1d675b47d978889d74fa0da5fadfb00e and exact length.

~~~powershell
& $py scripts/download_torrent.py verify --plan $plan --torrent $trainTorrent --expected-info-hash $trainIh
& $py scripts/download_imagenet.py verify
~~~

Only after Phase B authorization prepare a fresh approved destination and external D:/osr.yaml from configs/production.yaml. Preserve archive paths, set devkit_archive to D:/OSR-Datasets/downloads/completed/ILSVRC2012_devkit_t12.tar.gz, train_expected_xml to 544546, validation_expected_xml to 50000 and verified_inventory to the fresh destination inventory/verified.json. Copy the historical smoke-v1.1 baseline there. Never overwrite historical smoke trees. Stop on any failed gate.

~~~powershell
& $py scripts/inventory_inputs.py --config D:/osr.yaml --finalize
& $py src/build.py --config D:/osr.yaml --smoke
& $py scripts/regression.py --config D:/osr.yaml
& $py src/build.py --config D:/osr.yaml --estimate-storage
~~~

Review counts, verified hashes, smoke proof, seven regression matches and capacity before any separately authorized build. Full eligibility, production metadata and real-scale throughput remain unverified.

## Checkpoint disposition

- VERIFIED_COMPLETE — recovery 6e9317d, template and preflight 83c80b6 / 8e1d853, geometry c40b4f4, views a9bb0f8 with schema correction 8e1d853. Production suite 54/54 in 105.703 seconds, exit 0. Focused geometry and gate tests also passed after the source_split correction. Read-only replay 7/7. Experimental 70cc605 and 985613a passed 2/2 synthetic tests.
- COMPLETE_UNVERIFIED — no completed software milestone is credited with full-scale validation. Actual production execution remains unverified.
- IN_PROGRESS — acquisition initialized and idle, lock confirmed free by exclusive read.
- PARTIALLY_IMPLEMENTED — downstream preparation covers utilities only. Final transforms, exposure and model compatibility await approval.
- BLOCKED — verified inventory and production require the missing training tar and Phase B authorization. Real foreground distributions require production metadata. Known-only fitting requires approved OSR splits.
- NOT_STARTED — final fitting, scientific noise experiments, classifier training, threshold learning and OSR evaluation.
