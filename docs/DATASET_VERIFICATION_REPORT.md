# ImageNet-1K dataset verification and research readiness

**Audit date** 2026-12-15 IST

**Verdict** **NOT READY**. The complete training image tar is absent. Validation images, validation annotations and the devkit are available and verified.

**Scope** ILSVRC2012 classification and single-object localization training and validation inputs. The official test split is outside the finalized dataset construction and paired study.

## Download status

Managed image, devkit and training annotation archives came from the download root. The researcher subsequently authorized read-only inspection of the separate project for validation annotations. The audit found the complete validation XML tar there and used the archive directly. Downloaded bytes for training refer to the contiguous torrent checkpoint. Whole-archive validation requires the published MD5 after promotion. SHA-256 digests in the report are local provenance.

| Artifact | Expected size (B) | Actual size (B) | Completion | Checksum status | Archive status | Final status |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `ILSVRC2012_img_train.tar` | 147,897,477,120 | 101,187,584,000 partial | 68.42% | 48,250 SHA-1 pieces matched. Whole MD5 pending | 679 readable class tars in prefix | **FAIL** |
| `ILSVRC2012_img_val.tar` | 6,744,924,160 | 6,744,924,160 | 100% | MD5 match | 50,000/50,000 JPEGs decoded | **PASS** |
| `ILSVRC2012_bbox_train_v2.tar.gz` | 20,861,852 | 20,861,852 | 100% | MD5 match. All 637 SHA-1 pieces matched | 544,546 XML members read | **PASS** for archive |
| `ILSVRC2012_devkit_t12.tar.gz` | 2,568,145 | 2,568,145 | 100% | MD5 match | 18 tar members and both metadata files verified | **PASS** |
| `ILSVRC2012_bbox_val_v3.tgz` | 2,221,290 | 2,221,290 | 100% | MD5 match | 50,000 valid XML structures and complete image join | **PASS** for archive and join |

The [ImageNet release page](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) publishes the reference MD5 values for the images and localization XML. The [torchvision ImageNet loader](https://github.com/pytorch/vision/blob/main/torchvision/datasets/imagenet.py) independently records the devkit reference and the two image MD5s. Exact image sizes are pinned in the [acquisition plan](../configs/images.plan.json). The ImageNet organizers list 1,281,167 training images in 1,000 synsets and 50 validation images per synset. [Organizers' ILSVRC2012 data summary](https://www.image-net.org/static_files/files/ilsvrc2012.pdf#page=12) · [Challenge paper](https://arxiv.org/abs/1409.0575)

| Artifact | Expected MD5 | Actual MD5 | Locally measured SHA-256 | Acquisition record |
| --- | --- | --- | --- | --- |
| Training images | `1d675b47d978889d74fa0da5fadfb00e` | Pending complete tar | Pending complete tar | Academic Torrents descriptor, Internet Archive HTTPS web-seed |
| Validation images | `29b22e2961454d5413ddabcf34fc5622` | `29b22e2961454d5413ddabcf34fc5622` | `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0` | Academic Torrents download-only peer wire |
| Training XML | `9271167e2176350e65cfe4e546f14b17` | `9271167e2176350e65cfe4e546f14b17` | `395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7` | Academic Torrents descriptor, Internet Archive HTTPS web-seed |
| Devkit | `fa75699e90414af021442c21a62c3abf` | `fa75699e90414af021442c21a62c3abf` | `b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953` | Local registration |
| Validation XML | `f4cd18b5ea29fe6bbea62ec9c20d80f0` | `f4cd18b5ea29fe6bbea62ec9c20d80f0` | `994500634aefcd26e188b5d0cb10e062e954abef4edaa263dfbdae9c0f785257` | Local archive, original transfer provider unknown |

The training partial occupies 101,187,584,000 bytes in logical size and NTFS allocation, with 46,709,893,120 bytes remaining. The downloader manifest and torrent state recorded 48,250 of 70,524 pieces, a contiguous prefix, and still said `downloading`. A fresh read with the existing torrent verifier matched all 48,250 saved training pieces and all 637 training XML pieces against their pinned descriptors, with zero differing piece indices. The last training checkpoint was 2026-12-13 at 01:11:48 IST and the manifest recorded 28 retries with `last_error: null`. There was no live downloader. The existing writer lock could be acquired and released nonblocking via a read-only handle. The training transfer is stalled or stopped at this checkpoint. An older captured launch log ends in `ConnectionError`. The recorded state does not establish the cause of the latest interruption. Training was the only archive with a transfer partial. The other torrent state files are retained checkpoints.

## Dataset statistics

Training JPEG-extension members were assessed using the same Pillow full RGB decode and EXIF handling as production. The format recorded below describes the actual encoded content. The canonical validation archive also requires JPEG encoding and exact 1-based indexing to the devkit ground truth. An unobserved training identifier in the unread part of the archive cannot be classified as missing. No authoritative per-filename list was identified for the unannotated training images.

The devkit contained 1,000 unique leaf WNIDs mapped to IDs 1–1,000 and 50,000 ordered validation labels, exactly 50 per WNID. Each index from `ILSVRC2012_val_00000001.JPEG` to `ILSVRC2012_val_00050000.JPEG` was present once, decoded, and mapped to its corresponding devkit line. The XML target labels agreed with the assigned WNIDs. The pre-existing extracted `meta.mat` and ground-truth text were byte-identical to the respective archive members.

| Devkit member | Bytes | Local SHA-256 |
| --- | ---: | --- |
| `meta.mat` | 176,625 | `e159ee2fe4bcc4d03e7429e7ff35e6ec553b2a901018b559f400a2b0ae117a30` |
| `ILSVRC2012_validation_ground_truth.txt` | 194,650 | `88d44095bd81cb785618db8e72eeb025fa1f646adf359d9b0efbf625244e0df3` |

| Metric | Expected | Observed | Status |
| --- | ---: | ---: | --- |
| Training images discovered | 1,281,167 | 870,864 in the verified prefix | **NOT VERIFIED** for full archive |
| Training images decoded | 1,281,167 | 870,864/870,864 in the verified prefix | **PASS** for observed members |
| Training class archives and represented WNIDs | 1,000 | 679/679 observed readable and represented | **NOT VERIFIED** for full archive |
| Training missing images | 0 after full acquisition | 410,303 expected images lie beyond the scanned class set. Individual IDs are unverified | **NOT VERIFIED** |
| Training duplicate filenames, unexpected archive files, failed image decodes | 0 | 0 in the verified prefix for each metric | **PASS** for observed members |
| Training decoder-warning / non-JPEG files | Record and review | 14 decode warnings and 1 PNG in a `.JPEG` member | **WARNING** |
| Training XML files | 544,546 | 544,546 | **PASS** for archive census |
| Training structurally valid / invalid XML files | Measured | 543,922 / 624 | **WARNING** |
| Training source images with at least one eligible box | Measured | 346,625 in the verified prefix | **NOT VERIFIED** for full archive |
| Training valid / excluded boxes after geometry checks | Measured | 385,853 / 539 in joined, decoded sources | **NOT VERIFIED** for full archive |
| Training XML files without a verified image join | 0 for valid structurally matched XMLs after acquisition | 176,845 associated with unobserved classes | **NOT VERIFIED** |
| Training orphaned XML / observed images without XML | Measured | 0 confirmed orphans / 503,163 images without XML in the verified prefix | **PASS** for assessed joins |
| Validation images decoded / indexed | 50,000 | 50,000/50,000 | **PASS** |
| Validation classes / ordered labels | 1,000 / 50,000 | 1,000 / 50,000 | **PASS** |
| Validation missing or duplicate indices, unexpected members, bad decodes and decoder warnings | 0 | 0 for each metric | **PASS** |
| Validation XML files | 50,000 | 50,000 | **PASS** |
| Validation sources with at least one eligible box | Measured | 49,921 | **WARNING** |
| Validation valid / excluded boxes after geometry checks | Measured | 80,364 / 113 | **WARNING** |

The first incomplete class tar is `n03814906.tar` at outer tar byte 101,056,009,728. The remaining 321 class archives are unobserved. The observed classes contain 732–1,300 images each, within the organizers' reported range. The per-class CSV records observed and decoded counts without imputing the unseen classes.

## Annotation coverage

A candidate is a structurally usable XML with at least one positive, integer, target-WNID box. A policy-eligible box additionally joins to a decoded source and survives the frozen geometry calculation. Missing XML can make an image ineligible for foreground extraction while leaving the original photograph intact. The audit records coordinate and dimension discrepancies and computes the frozen projection on in-memory values. It preserves every original XML and every image byte.

The v1.2 policy rescales from the XML frame to the decoded source frame, clamps to half-open image bounds, preserves the existing no-subtract-one convention and flags an ambiguous EXIF frame. Failed boxes are excluded individually. An exact or overlapping box is retained for subsequent QC under the documented duplicate review. A raw overlap alone does not establish duplication. The policy-eligible box count estimates potential independent foreground samples before segmentation, empty-mask rejection, duplicate disposition and quality review. [Frozen preprocessing specification](IMPLEMENTATION_RECORD.md#02--runtime-and-dataset-ingestion)

Validation yielded 50,000 structurally valid XMLs and 80,477 candidate boxes. Under the frozen geometry policy there are 49,921 eligible sources and 80,364 potentially usable foreground instances, with 38,221 single-box sources and 11,700 multi-box sources. All 1,000 classes retain usable annotations. The policy-eligible source count per class ranges from 43 to 50 and object count from 48 to 264. There were 8,086 images with overlapping usable boxes, zero orphaned XML files, zero images without XML, and zero XML/decoded dimension mismatches. EXIF exclusions are listed under integrity problems.

| Coverage statistic | Training | Validation |
| --- | ---: | ---: |
| All XML records | 544,546 | 50,000 |
| Structurally valid / invalid XMLs | 543,922 / 624 | 50,000 / 0 |
| Structurally valid XMLs without a valid target box | 19,956 | 0 |
| Raw object entries in structurally valid XMLs | 614,612 | 80,477 |
| Candidate sources with exactly one / multiple target boxes | 475,042 / 48,924 | 38,285 / 11,715 |
| Candidate eligible sources / boxes | 523,966 / 593,173 | 50,000 / 80,477 |
| Rejected candidate objects | 21,439 | 0 |
| Decoded image joins | 367,077 in the prefix | 50,000 |
| Policy-eligible sources with one / multiple boxes | 317,531 / 29,094 in the prefix | 38,221 / 11,700 |
| Policy-eligible sources / boxes | 346,625 / 385,853 in the prefix | 49,921 / 80,364 |
| Rejected boxes at joined-image projection | 539 in the prefix | 113 |
| Images with overlapping in-bounds eligible boxes | 17,344 in the prefix | 8,086 |
| XML versus decoded dimension mismatches / out-of-XML-bounds candidate boxes | 0 assessed / 0 | 0 / 0 |
| Classes with candidate XML boxes | 1,000 | 1,000 |
| Classes with at least one policy-eligible source | 679 of 679 scanned | 1,000 of 1,000 |

The [per-WNID CSV](storage/dataset_verification_class_coverage.csv) records image discovery and decode counts, structurally valid XML counts, target-box candidates and geometry-eligible counts for each class. Blank fields denote unverified image-dependent counts for 321 training classes. All 679 observed training classes have usable annotations, with 91–1,147 eligible sources and 92–1,278 eligible objects per observed class. The measured potential is 466,217 foreground instances across the audited training prefix and all validation. Combining the full training XML candidate count with validation projection yields a planning count of 673,537 boxes before completing training geometry checks. Final accepted instances depend on the build and QC.

## Integrity problems

**Incomplete training image tar — FAIL.** A complete copy was absent in the designated search locations and current download evidence. Whole-file MD5, the unobserved class archives and full image/annotation reconciliation remain open. Preserve the existing prefix and follow the recovery steps below.

**Training source diagnostics — WARNING.** All 870,864 observed images decoded. Fourteen images produced warnings (10 corrupt EXIF reads, two `Truncated File Read` warnings and two malformed orientation-tag counts). One `.JPEG` member contained a PNG that the production Pillow loader decoded. Preserve these files and their exact diagnostics for the v1.2 quality review. Successful byte matching against the torrent supports the observed bytes and the whole released training MD5 remains pending.

**Training XML exclusions — WARNING.** There were 624 filename mismatches between the XML member stem and its embedded filename. The frozen policy excludes these records and preserves the original XML. The 21,439 rejected object names are 116 dog-breed names in place of WNIDs. Every one matched a normalized devkit synonym of its source class during a diagnostic review. The strict WNID policy excluded these objects, leaving 19,956 structurally valid files without an eligible target box. A label conversion would require a separate researcher decision. The training-prefix projection also rejected 539 boxes in 496 images with EXIF orientation `0`. Preserve the original metadata and the current exclusions.

The complete replacement validation tar under the download root is the canonical image input. The older audit recorded a different MD5, `9eb75d9b484b07f8256dfe6ff9967fa8`, and eight failed identifications and RGB decodes in the historical archive. The replacement passes the official checksum and the full decode scan. The historical archive itself was outside this audit, and the tracked historical evidence provides an aggregate count without the eight filenames. The external `D:/osr_phase1.yaml` still points to the damaged image tar, whereas the repository template already points to the replacement. Use a fresh external production configuration pointing to verified inputs before generating the final inventory. [Historical validation audit](storage/README.md#validation-integrity) · [Production template](../configs/production.yaml)

**Validation EXIF exclusions — WARNING.** The frozen projector rejected 113 boxes across 79 images in 59 classes because their decoded EXIF orientation was `0`, outside the allowed 1–8 range. All 79 photographs decoded. Keep the JPEG and XML inputs and preserve the frozen exclusion. The external evidence identifies each affected image, XML object ordinal and failure.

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

The production capacity model estimates 325.46 GB of simultaneous streaming use including both full image archives. The archive bytes already on `D:` reduce the conservative additional free-space requirement to about 217.53 GB. Its all-images stress scenario would require about 502.97 GB beyond those existing bytes. Both fit the measured 878,505,541,632 bytes free on `D:` (878.51 GB). `C:` had 774,513,754,112 bytes free. The workstation has an Intel Xeon w7-2595X with 26 cores and 52 logical processors, 137.06 GB RAM and an RTX 4000 Ada with 20,475 MiB reported VRAM. The audit ran on CPU, so actual GPU build and training throughput remain unverified.

Preprocessing embeddings, raw masks and RGBA images are transient. Downstream OSR exports are separate. A full reference-sized export of 673,650 rows at 2,048 features plus 1,000 logits in FP32 would use about 8.21 GB of uncompressed numeric data per view, before metadata and any additional classifier-input vector. A ViT-B/16 with roughly 86 million FP32 parameters needs about 0.34 GB for model weights or roughly 1.03 GB for weights and two FP32 AdamW moment buffers per retained checkpoint. As a planning example, 100,000 scored rows at an assumed 256 bytes per row for each of eight detectors would use about 0.20 GB per checkpoint and evaluation view. Logs grow with retained runs, epochs and logged fields. A 100-epoch run at 1 MB of retained logs per epoch is 0.10 GB. Exact export, checkpoint, evaluation and log budgets require the reviewed run count, cohort, scores and retention policy. [OSR feature contract](models/OSR_SCORING.md#artifact-and-split-contract) · [Recognition checkpoint protocol](STANDARD_VIT_TRAINING_PROTOCOL.md)

## Research readiness

The matched original-data preparation and foreground preprocessing both require the finished canonical training archive and the finalized XML/image inventory. Production also requires the actual pinned model assets, effective config, matching smoke/regression proof and approval before crossing into dataset construction. The audit outputs are diagnostic evidence and do not confer production approval. [Production preflight](../src/readiness.py) · [Acquisition and inventory gates](DOWNLOADS.md#offline-inventory-and-subsequent-gates)

| Component | Status | Evidence |
| --- | --- | --- |
| Validation archive, ordered ground truth and devkit | **PASS** | Reference MD5s, 50,000 full decodes and 1,000 unique class mappings |
| Validation XML and image/label correspondence | **PASS** | Reference MD5 and complete image joins |
| Validation foreground geometry | **WARNING** | 113 EXIF exclusions under the frozen projection |
| Complete training archive acquisition | **FAIL** | 46,709,893,120 bytes remain |
| Training XML archive | **PASS** | Reference MD5, 637/637 torrent pieces and complete XML census |
| Training annotation policy and prefix quality | **WARNING** | Filename conflicts, dog-breed name exclusions and EXIF findings retained |
| Full training image and annotation correspondence | **NOT VERIFIED** | Remaining class archives are unavailable |
| Disk capacity for streaming preprocessing | **PASS** | Measured free space exceeds both planning scenarios |
| Foreground/model runtime and final production data gate | **NOT VERIFIED** | Pinned asset/runtime evidence and finalized inventory are pending |
| Paired comparison on actual production data | **NOT VERIFIED** | Code supports the controls. Final cohort, exposure policy, balances and leakage counts await review and real manifests |

### Next research task

Resume the existing training archive from its verified torrent checkpoint in the standalone PowerShell workflow, then audit the completed tar and finalize the input inventory. Retain the verified validation tar and both XML archives. The repository's image plan permits the training archive's Internet Archive HTTPS web-seed. A local resume plan also enables training peer wire, which differs from the tracked approval. Use the tracked plan for the recovery below. [Approved training recovery runbook](DOWNLOADS.md#training-archive-ilsvrc2012_img_traintar-powershell-commands)

```powershell
$root = 'D:/OSR-Datasets/downloads'
$ih = 'a306397ccf9c2ead27155983c254227c0fd938e2'
$torrent = "$root/torrents/ILSVRC2012_img_train.tar-$ih.torrent"
$plan = 'configs/images.plan.json'
py -3.12 -B scripts/download_torrent.py recheck --root $root --plan $plan --torrent $torrent --expected-info-hash $ih
py -3.12 -B -u scripts/download_torrent.py start --root $root --plan $plan --torrent $torrent --expected-info-hash $ih --approved
```

After download promotion, rerun the audit command below without `--audit-partial`. Require the whole MD5, all 1,000 classes and all 1,281,167 image decodes before closing training verification. Review the XML exceptions and set the external configuration's canonical archive and XML paths, expected XML counts and final inventory pointer. Run the existing `scripts/inventory_inputs.py --config <external-config> --finalize` gate before scheduling production preflight.

### Evidence and resumption

```powershell
$env:PYTHONPATH = '.cache/dataset-audit-deps'
py -3.12 -B -u scripts/audit_imagenet.py --output D:/OSR-Datasets/inventory/dataset-audit --audit-partial --workers 10 --validation-xml '<authorized local archive path>'
```

The verifier uses Python 3.12.10 and the repository-pinned Pillow 13.0.0, NumPy 1.26.4 and SciPy 1.13.1. These three CPU dependencies were installed from the existing wheel cache into an ignored local directory. The audit writes external SQLite transactions after each completed class or 1,000-image validation batch. It fingerprints the archive identity and decoder, records failures and persists the split results and per-WNID coverage. Changed inputs require new evidence. A promoted training tar has a new identity and requires a fresh scan of the complete archive. Detailed image and XML findings stay in `D:/OSR-Datasets/inventory/dataset-audit`. The script exit status describes audit execution. Research readiness is given above.

The image and training XML pass took 974.1 s. The separate validation XML pass reused its 50 image batches and took 19.4 s. The consolidated run reused both SQLite image checkpoints and both XML receipts, then republished the evidence in 8.1 s. Use a dedicated evidence directory for a single-split run. Both SQLite integrity checks passed and the 1,000 CSV rows reconcile to the split totals. The read-only torrent piece checks took 446.31 s for the training prefix and 0.14 s for the training XML. The loose validation XML directory contained 36,149 files. The full, reference-matched tar supplied all validation annotation records.

The existing downloader suite, `py -3.12 -B -m unittest discover -s tests -p test_download.py -v`, passed 22/22 tests in 32.592 s, exit 0. A regression comparison against the pre-audit source verified exact RGB parity on 25 real validation images and 200 projection cases across the eight EXIF orientations. The production preflight rejected the current null verified inventory with `Final inventory required`. The archive audit used no GPU inference or model optimization.
