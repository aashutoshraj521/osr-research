# ImageNet-1K dataset verification and research readiness

**Audit date** 2026-12-17 IST

**Verdict at the time of the input audit** **INPUTS VERIFIED — READY FOR PRE-CONSTRUCTION REVIEW**. All five official ILSVRC2012 CLS-LOC inputs, the full `1,000`-class / `1,281,167`-image training archive audit, the `50,000`-image validation archive audit, XML/image reconciliation, canonical configuration (`D:/osr.yaml`), finalized inventory (`D:/OSR-Datasets/inventory/verified.json`), and `readiness.preflight` **PASS**.

**Production follow-up (27 December 2026)** The approved v1.3 build completed with `C0 + D_adapt` and passed independent full verification. The pre-construction gates and recommendations below describe the December 17 input audit. See the [production results](PROJECT_STATUS.md#c0--d_adapt-production-complete-and-verified-2026-12-27) and [dataset card](DATASET_CARD.md).

**Scope** ILSVRC2012 classification and single-object localization training and validation inputs. The official test split is outside the finalized dataset construction and paired study.

## Download status

Managed image, devkit, and training annotation archives came from `D:/OSR-Datasets/downloads/`. The validation annotation tar (`ILSVRC2012_bbox_val_v3.tgz`) came from the researcher-authorized reference archive directly without re-downloading. Following resumption under the Windows Task Scheduler supervisor (`OSR-ImageNet-Download-Supervisor`), `ILSVRC2012_img_train.tar` completed all `70,524/70,524` BEP-19 HTTPS web-seed pieces on `2026-12-16 18:33:23 UTC` (`2026-12-17 00:03:23 IST`), verified whole-archive MD5, SHA-256, and safe tar structure, promoted to `completed/ILSVRC2012_img_train.tar` (`2026-12-16 18:56:45 UTC` / `2026-12-17 00:26:45 IST`), and passed `download_torrent.py verify`, full `audit_imagenet.py`, and `inventory_inputs.py --config D:/osr.yaml --finalize`. SHA-256 digests in this report are local provenance.

| Artifact | Expected size (B) | Actual size (B) | Completion | Checksum status | Archive status | Final status |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `ILSVRC2012_img_train.tar` | 147,897,477,120 | 147,897,477,120 | 100% | MD5 match. All 70,524 SHA-1 pieces matched | 1,000 readable class tars; 1,281,167/1,281,167 images decoded | **PASS** |
| `ILSVRC2012_img_val.tar` | 6,744,924,160 | 6,744,924,160 | 100% | MD5 match. All 3,217 SHA-1 pieces matched | 50,000/50,000 JPEGs decoded | **PASS** |
| `ILSVRC2012_bbox_train_v2.tar.gz` | 20,861,852 | 20,861,852 | 100% | MD5 match. All 637 SHA-1 pieces matched | 544,546 XML members read | **PASS** |
| `ILSVRC2012_devkit_t12.tar.gz` | 2,568,145 | 2,568,145 | 100% | MD5 match | 18 tar members and both metadata files verified | **PASS** |
| `ILSVRC2012_bbox_val_v3.tgz` | 2,221,290 | 2,221,290 | 100% | MD5 match | 50,000 valid XML structures and complete image join | **PASS** |

The [ImageNet release page](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) publishes the reference MD5 values for the images and localization XML. The [torchvision ImageNet loader](https://github.com/pytorch/vision/blob/main/torchvision/datasets/imagenet.py) independently records the devkit reference and the two image MD5s. Exact image sizes are pinned in the [acquisition plan](../configs/images.plan.json). The ImageNet organizers list 1,281,167 training images in 1,000 synsets and 50 validation images per synset. [Organizers' ILSVRC2012 data summary](https://www.image-net.org/static_files/files/ilsvrc2012.pdf#page=12) · [Challenge paper](https://arxiv.org/abs/1409.0575)

| Artifact | Expected MD5 | Actual MD5 | Locally measured SHA-256 | Acquisition record |
| --- | --- | --- | --- | --- |
| Training images | `1d675b47d978889d74fa0da5fadfb00e` | `1d675b47d978889d74fa0da5fadfb00e` | `b08200a27a8e34218a0e58fde36b0fe8f73bc377f4acea2d91602057c3ca45bb` | Academic Torrents descriptor, Internet Archive HTTPS web-seed (supervised) |
| Validation images | `29b22e2961454d5413ddabcf34fc5622` | `29b22e2961454d5413ddabcf34fc5622` | `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0` | Academic Torrents download-only peer wire |
| Training XML | `9271167e2176350e65cfe4e546f14b17` | `9271167e2176350e65cfe4e546f14b17` | `395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7` | Academic Torrents descriptor, Internet Archive HTTPS web-seed |
| Devkit | `fa75699e90414af021442c21a62c3abf` | `fa75699e90414af021442c21a62c3abf` | `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953` | Local registration |
| Validation XML | `f4cd18b5ea29fe6bbea62ec9c20d80f0` | `f4cd18b5ea29fe6bbea62ec9c20d80f0` | `994500634aefcd26e188b5d0cb10e062e954abef4edaa263dfbdae9c0f785257` | Local archive, original transfer provider unknown |

All four managed artifacts in `D:/OSR-Datasets/downloads/download_manifest.json` report `"status": "complete"` with `writer.lock` free and `D:/OSR-Datasets/downloads/partial/ILSVRC2012_img_train.tar.torrent.part` promoted and removed. For `ILSVRC2012_img_train.tar`, `download_torrent.py` recorded `85` manifest retries and the supervisor recorded `5` recovery retries (`0` stalls) before completing all `70,524/70,524` pieces. Post-download `download_torrent.py verify`, full `audit_imagenet.py` (`3,365.6s` log duration / `3,364.97s` recorded audit runtime), `D:/osr.yaml` generation, and `inventory_inputs.py --config D:/osr.yaml --finalize` all passed and recorded `D:/OSR-Datasets/inventory/post_download_completion.json`.

## Dataset statistics

Training JPEG-extension members were assessed using the same Pillow full RGB decode and EXIF handling as production. The format recorded below describes the actual encoded content. The canonical validation archive also requires JPEG encoding and exact 1-based indexing to the devkit ground truth.

The devkit contained 1,000 unique leaf WNIDs mapped to IDs 1–1,000 and 50,000 ordered validation labels, exactly 50 per WNID. Each index from `ILSVRC2012_val_00000001.JPEG` to `ILSVRC2012_val_00050000.JPEG` was present once, decoded, and mapped to its corresponding devkit line. The XML target labels agreed with the assigned WNIDs. The pre-existing extracted `meta.mat` and ground-truth text were byte-identical to the respective archive members.

| Devkit member | Bytes | Local SHA-256 |
| --- | ---: | --- |
| `meta.mat` | 176,625 | `e159ee2fe4bcc4d03e7429e7ff35e6ec553b2a901018b559f400a2b0ae117a30` |
| `ILSVRC2012_validation_ground_truth.txt` | 194,650 | `88d44095bd81cb785618db8e72eeb025fa1f646adf359d9b0efbf625244e0df3` |

| Metric | Expected | Observed | Status |
| --- | ---: | ---: | --- |
| Training images discovered | 1,281,167 | 1,281,167 | **PASS** |
| Training images decoded | 1,281,167 | 1,281,167/1,281,167 | **PASS** |
| Training class archives and represented WNIDs | 1,000 | 1,000/1,000 readable and represented | **PASS** |
| Training missing images | 0 after full acquisition | 0 | **PASS** |
| Training duplicate filenames, unexpected archive files, failed image decodes | 0 | 0 for each metric | **PASS** |
| Training decoder-warning / non-JPEG files | Record and review | 19 decode warnings and 1 PNG in a `.JPEG` member | **WARNING** |
| Training XML files | 544,546 | 544,546 | **PASS** |
| Training structurally valid / invalid XML files | Measured | 543,922 / 624 | **WARNING** |
| Training source images with at least one eligible box | Measured | 523,115 | **WARNING** |
| Training valid / excluded boxes after geometry checks | Measured | 592,214 / 959 | **WARNING** |
| Training XML files without a verified image join | 0 for valid structurally matched XMLs after acquisition | 0 | **PASS** |
| Training orphaned XML / observed images without XML | Measured | 0 confirmed orphans / 736,621 images without XML | **PASS** |
| Validation images decoded / indexed | 50,000 | 50,000/50,000 | **PASS** |
| Validation classes / ordered labels | 1,000 / 50,000 | 1,000 / 50,000 | **PASS** |
| Validation missing or duplicate indices, unexpected members, bad decodes and decoder warnings | 0 | 0 for each metric | **PASS** |
| Validation XML files | 50,000 | 50,000 | **PASS** |
| Validation sources with at least one eligible box | Measured | 49,921 | **WARNING** |
| Validation valid / excluded boxes after geometry checks | Measured | 80,364 / 113 | **WARNING** |

All 1,000 training class archives (`732–1,300` images each) decoded cleanly within the organizers' reported range. The per-class CSV reconciles completely across all 1,000 rows with zero blank cells.

## Annotation coverage

A candidate is a structurally usable XML with at least one positive, integer, target-WNID box. A policy-eligible box additionally joins to a decoded source and survives the frozen geometry calculation. Missing XML makes an image ineligible for foreground extraction while leaving the original photograph intact. The audit records coordinate and dimension discrepancies and computes the frozen projection on in-memory values. It preserves every original XML and every image byte.

The v1.2 policy rescales from the XML frame to the decoded source frame, clamps to half-open image bounds, preserves the existing no-subtract-one convention and flags an ambiguous EXIF frame. Failed boxes are excluded individually. An exact or overlapping box is retained for subsequent QC under the documented duplicate review. A raw overlap alone does not establish duplication. The policy-eligible box count estimates potential independent foreground samples before segmentation, empty-mask rejection, duplicate disposition and quality review. [Frozen preprocessing specification](IMPLEMENTATION_RECORD.md#02--runtime-and-dataset-ingestion)

Validation yielded 50,000 structurally valid XMLs and 80,477 candidate boxes. Under the frozen geometry policy there are 49,921 eligible sources and 80,364 potentially usable foreground instances, with 38,221 single-box sources and 11,700 multi-box sources. All 1,000 classes retain usable annotations. The policy-eligible source count per class ranges from 43 to 50 and object count from 48 to 264. There were 8,086 images with overlapping usable boxes, zero orphaned XML files, zero images without XML, and zero XML/decoded dimension mismatches.

Training yielded 543,922 structurally valid XMLs (`543,922` image joins, zero orphaned XMLs, zero unverified joins, zero dimension mismatches, zero out-of-XML-bounds boxes) and 593,173 candidate boxes across 523,966 candidate sources. Under the frozen geometry policy there are 523,115 eligible sources and 592,214 potentially usable foreground instances (`474,255` single-box sources and `48,860` multi-box sources, with `28,731` images having overlapping usable boxes).

| Coverage statistic | Training | Validation |
| --- | ---: | ---: |
| All XML records | 544,546 | 50,000 |
| Structurally valid / invalid XMLs | 543,922 / 624 | 50,000 / 0 |
| Structurally valid XMLs without a valid target box | 19,956 | 0 |
| Raw object entries in structurally valid XMLs | 614,612 | 80,477 |
| Candidate sources with exactly one / multiple target boxes | 475,042 / 48,924 | 38,285 / 11,715 |
| Candidate eligible sources / boxes | 523,966 / 593,173 | 50,000 / 80,477 |
| Rejected candidate objects | 21,439 | 0 |
| Decoded image joins | 543,922 | 50,000 |
| Policy-eligible sources with one / multiple boxes | 474,255 / 48,860 | 38,221 / 11,700 |
| Policy-eligible sources / boxes | 523,115 / 592,214 | 49,921 / 80,364 |
| Rejected boxes at joined-image projection | 959 | 113 |
| Images with overlapping in-bounds eligible boxes | 28,731 | 8,086 |
| XML versus decoded dimension mismatches / out-of-XML-bounds candidate boxes | 0 / 0 | 0 / 0 |
| Classes with candidate XML boxes | 1,000 | 1,000 |
| Classes with at least one policy-eligible source | 1,000 of 1,000 | 1,000 of 1,000 |

The [per-WNID CSV](storage/dataset_verification_class_coverage.csv) records full image discovery and decode counts, structurally valid XML counts, target-box candidates, and geometry-eligible counts across all 1,000 classes with zero blank entries. Training policy-eligible counts per class range from `91` to `1,258` eligible sources and `92` to `1,408` eligible objects. Combined across full training and validation, there are **`573,036` policy-eligible sources** and **`672,578` policy-eligible foreground instances** before segmentation, empty-mask rejection, duplicate disposition, and quality review.

## Integrity problems

**Complete training image tar — PASS.** Promoted to `D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_train.tar` at exact size `147,897,477,120` bytes, official MD5 `1d675b47d978889d74fa0da5fadfb00e`, SHA-256 `b08200a27a8e34218a0e58fde36b0fe8f73bc377f4acea2d91602057c3ca45bb`, `70,524/70,524` SHA-1 pieces, `1,000/1,000` readable class archives, and `1,281,167/1,281,167` decoded RGB images (`0` failures).

**Training source diagnostics — WARNING.** All `1,281,167` training images decoded cleanly. Nineteen images produced decoder warnings (`15` corrupt EXIF reads, `2` `Truncated File Read` warnings, and `2` malformed orientation-tag `274` entry counts). One `.JPEG` member (`n02105855_2933.JPEG`) contained a PNG that the production Pillow loader decoded. Preserve these files and their exact diagnostics for the v1.2 quality review.

**Training XML exclusions — WARNING.** There were `624` filename mismatches (`XML_ID_MISMATCH`) between the XML member stem and its embedded `<filename>`. The frozen policy excludes these records and preserves the original XML. The `21,439` rejected object names (`INVALID_OBJECT_WNID`) are `116` dog-breed names in place of WNIDs; a historical diagnostic check confirmed each matched a normalized devkit synonym of its source class, while the strict frozen WNID policy excludes them (leaving `19,956` structurally valid XMLs without an eligible target box). Any label conversion would require a separate researcher decision. Full training projection also rejected `959` boxes across `851` images with EXIF orientation `0`, outside the allowed 1–8 range. Preserve the original metadata and frozen exclusions.

The complete replacement validation tar (`D:/OSR-Datasets/downloads/completed/ILSVRC2012_img_val.tar`) is the canonical validation image input. The older audit recorded a different MD5 (`9eb75d9b484b07f8256dfe6ff9967fa8`) and eight failed identifications and RGB decodes in the historical archive. The historical `D:/osr_phase1.yaml` remains preserved untouched as Phase 1 evidence; the canonical external production config `D:/osr.yaml` now references all five verified inputs and `D:/OSR-Datasets/inventory/verified.json`. [Historical validation audit](storage/README.md#validation-integrity) · [Production template](../configs/production.yaml)

**Validation EXIF exclusions — WARNING.** The frozen projector rejected `113` boxes across `79` images in `59` classes because their decoded EXIF orientation was `0`, outside the allowed 1–8 range. All `79` photographs decoded. Keep the JPEG and XML inputs and preserve the frozen exclusion. The external evidence identifies each affected image, XML object ordinal, and failure.

## Scientific validity

The approved paired protocol uses eligible full original photographs and their matched foreground instances. The canonical manifest and paired loader bind each row to an instance ID, source ID, canonical source split, box ordinal, WNID and image/XML digests. The loader checks shared instance membership, file presence and supported classes. The two views use the same indexed sample rows and recipe. Both training views exclude unknown WNIDs. The loader checks disjoint known, unknown validation and unknown test WNID sets, grouping by source across downstream train, validation and test, and shared source digests across partitions. The production receipt also checks archive identity, active memberships, actual digests and annotated known-only training. Recipe seeds and immutable cohort and split hashes support reproducibility after review. [Paired loader](../src/standard_vit/data.py) · [Production evidence contract](PRODUCTION_APPROVAL.md) · [Approved comparison](EXPERIMENT_PLAN.md)

Using all original images would confound input view with annotation selection, class support and sample exposure. Several foreground items can share one original photograph. Repeating that photograph, sampling by source, and weighting by distinct source yield different exposure distributions. The final class counts and effective independent source counts depend on the approved cohort, exclusions and the repeated-source policy. Full-image versus recentred foreground also changes framing and apparent object scale, and the black background and padding can provide cues of their own. Existing software can enforce the approved controls on built datasets. Actual leakage, near-duplicate dispositions, matched counts, class balance and the final known/unknown split are pending on real data. Cohort, repeated-source and shared budget decisions require researcher review. [Approved controls and review queue](EXPERIMENT_PLAN.md#4-ten-controlled-variables)

The 116 training classes affected by dog-breed name exclusions have a mean of 398.7 XML candidate sources per class, compared with 540.4 for the remaining 884 classes. Across all classes, candidate source counts range from 91 to 1,268. Geometry and final QC can further change this distribution. Review class support and distinct source counts before selecting known classes and semantically adjacent unknowns.

The preprocessing source implements independent HQ-SAM 2 prompts, DINOv2 component filtering, adaptive dilation, black background, native-scale square centring, and compact mask and provenance output with master seed 42. The audit uses the existing geometry and decoder. It did not invoke either model, produce foreground samples or run a research experiment. The configured checkpoint and pinned upstream-source paths are outside this audit's input scope, so their local hashes and import/runtime readiness remain unverified. [Instance builder](../src/instance.py) · [Native geometry and model loading](../src/vision.py) · [Stored dataset layout](DATASET_CARD.md)

## Storage readiness

The [existing storage model](storage/STORAGE_ESTIMATE.json) uses measured rates from 128 validation photographs and 206 prompts. Its estimates are planning figures. A full extraction of ImageNet is unnecessary because the builder can stream class tars and copy only eligible original images.

| Category | Estimated size |
| --- | ---: |
| Train and validation image archives at full length | 154.64 GB |
| Eligible original images and XML copies | 71.03 GB + 0.36 GB |
| Final centred RGB PNGs | 48.87 GB |
| Packed final masks and other metadata/QC | 0.57 GB + 7.44 GB |
| Compacted SQLite and filesystem allowance | 7.69 GB |
| Classwise temporary I/O and transient database work | 2.10 GB + 12.36 GB |
| Final constructed datasets, steady state | 135.97 GB |
| Pinned HQ-SAM 2 and DINOv2 weights | 5.44 GB total |

With both full image archives (`154.64 GB` total), XML/devkit archives, and audit SQLite checkpoints already resident on `D:`, remaining free capacity on `D:` measured `831,706,365,952` bytes (`831.71 GB`), comfortably exceeding the incremental dataset construction requirement (`135.97 GB` steady state / `~170.82 GB` streaming peak beyond already-downloaded archives). The workstation has an Intel Xeon w7-2595X with 26 cores and 52 logical processors, 137.06 GB RAM and an RTX 4000 Ada with 20,475 MiB reported VRAM. The audit ran on CPU, so actual GPU build and training throughput remain unverified.

Preprocessing embeddings, raw masks and RGBA images are transient. Downstream OSR exports are separate. A full reference-sized export of 673,650 rows at 2,048 features plus 1,000 logits in FP32 would use about 8.21 GB of uncompressed numeric data per view, before metadata and any additional classifier-input vector. A ViT-B/16 with roughly 86 million FP32 parameters needs about 0.34 GB for model weights or roughly 1.03 GB for weights and two FP32 AdamW moment buffers per retained checkpoint. As a planning example, 100,000 scored rows at an assumed 256 bytes per row for each of eight detectors would use about 0.20 GB per checkpoint and evaluation view. Logs grow with retained runs, epochs and logged fields. A 100-epoch run at 1 MB of retained logs per epoch is 0.10 GB. Exact export, checkpoint, evaluation and log budgets require the reviewed run count, cohort, scores and retention policy. [OSR feature contract](models/OSR_SCORING.md#artifact-and-split-contract) · [Recognition checkpoint protocol](STANDARD_VIT_TRAINING_PROTOCOL.md)

## Research readiness at the December 17 input audit

Canonical input acquisition, full-archive verification, full dataset audit, and `inventory_inputs.py --config D:/osr.yaml --finalize` are complete and `readiness.preflight` passes. Production dataset construction still requires verifying the pinned HQ-SAM 2 / DINOv2 weights and upstream commit, running smoke/regression against `D:/osr.yaml`, and researcher review and approval before crossing into production construction. The audit outputs and finalized inventory do not confer production approval. [Production preflight](../src/readiness.py) · [Acquisition and inventory gates](DOWNLOADS.md#offline-inventory-and-subsequent-gates)

| Component | Status | Evidence |
| --- | --- | --- |
| Validation archive, ordered ground truth and devkit | **PASS** | Reference MD5s, 50,000 full decodes and 1,000 unique class mappings |
| Validation XML and image/label correspondence | **PASS** | Reference MD5 and complete image joins |
| Validation foreground geometry | **WARNING** | 113 EXIF exclusions under the frozen projection |
| Complete training archive acquisition | **PASS** | `147,897,477,120` B, official MD5 `1d675b47d978889d74fa0da5fadfb00e`, `70,524/70,524` pieces verified |
| Training XML archive | **PASS** | Reference MD5, 637/637 torrent pieces and complete XML census |
| Training annotation policy and archive quality | **WARNING** | `19` decoder warnings, `1` PNG in `.JPEG`, `624` XML filename mismatches, `21,439` dog-breed exclusions, and `959` EXIF-0 exclusions retained |
| Full training image and annotation correspondence | **PASS** | `1,000/1,000` class tars, `1,281,167/1,281,167` decoded, `543,922` image joins (`0` orphans / `0` unverified) |
| Canonical config, finalized inventory & readiness preflight | **PASS** | `D:/osr.yaml`, `D:/OSR-Datasets/inventory/verified.json`, and `readiness.preflight` passed (`production_approval_generated: false`) |
| Disk capacity for streaming preprocessing | **PASS** | `831.71 GB` free after both full image archives |
| Foreground/model runtime and final production data gate | **NOT VERIFIED** | Pinned asset/runtime verification, `D:/osr.yaml` smoke/regression, and researcher approval pending |
| Paired comparison on actual production data | **NOT VERIFIED** | Code supports the controls. Final cohort, exposure policy, balances and leakage counts await review and real manifests |

### Next research task as recorded on December 17

Verify the pinned HQ-SAM 2 (`SysCV/sam-hq` `sam-hq2` at `e696978d60352dc9a26b12631cd91781502c6546`, `sam2.1_hq_hiera_large.pt`) and DINOv2 (`vit_giant_patch14_dinov2.safetensors`) weights/runtime, run `src/build.py --config .cache/acquisition.yaml --smoke` and `scripts/regression.py --config .cache/acquisition.yaml` when ready, review the retained XML exclusions and `class-coverage.csv`, and obtain explicit researcher approval for known/unknown WNID split, matched cohort, repeated-source policy, and production budget before constructing `ImageNet-BBox` and `ImageNet-Instance-Foreground`.

```powershell
$py = '.\.venv/Scripts/python.exe'
& $py -B scripts/inventory_inputs.py --config .cache/acquisition.yaml --finalize
```

### Completed full-audit & finalization evidence

```powershell
$env:PYTHONPATH = 'src'
py -3.12 -B -u scripts/audit_imagenet.py --download-root D:/OSR-Datasets/downloads --output D:/OSR-Datasets/inventory/dataset-audit --workers 10 --validation-xml '<authorized local archive path>'
```

The automated post-download verification pipeline ran `download_torrent.py verify` (`2026-12-17 00:26:45–01:03:59 IST`), full `audit_imagenet.py` without `--audit-partial` (`2026-12-17 01:03:59–02:00:13 IST`, `3,365.6s` log duration / `3,364.97s` recorded audit runtime, reusing the `50/50` verified validation batches and completing all `1,000/1,000` training class archives and `544,546` training XML joins), generated `D:/osr.yaml`, ran `inventory_inputs.py --config D:/osr.yaml --finalize` (`2026-12-17 02:31:40 IST`), and recorded `D:/OSR-Datasets/inventory/post_download_completion.json` (`2026-12-17 02:31:48 IST`). Full SQLite checkpoints and issue details remain externally in `D:/OSR-Datasets/inventory/dataset-audit`, and `download_supervisor.validate_full_audit_summary()` plus `readiness.preflight(D:/osr.yaml)` both pass with zero errors.
