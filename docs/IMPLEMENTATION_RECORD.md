CONTROLLED RESEARCH RECORD

# OSR Research Implementation Record

Version 2.9  \|  30 December 2026  \|  Finalized 6-architecture, 1-pipeline-each, 30-run study (`VIT-E1..E5`, `HIERA-E1..E5`, `DINOV3-E1..E5`, `CONVNEXTV2-E1..E5`, `SIGLIP2-E1..E5`, `RESNET-E1..E5`), master seed `42`, initial repeat `1`, preprocessing specification v1.3 (`C0 + D_adapt`), native schema `1.3.0`, complete 10-step OSR evaluation lifecycle with unconditional common bucketing, verified recipe/approval preflight, verified NVMe relocation contract (`BUG-018` software gate), and main-only development policy

Purpose: authoritative, cumulative implementation instructions for the clean OSR Research repository. Recreate the selected method directly; do not rerun model comparisons, threshold sweeps or ablation studies. This document describes adopted decisions only, not future work.

## 01 / Frozen decisions

| Item | Adopted value |
| --- | --- |
| Dataset | ImageNet-1K / ILSVRC2012 CLS-LOC; official train and validation partitions; eligible source images have at least one valid target-class XML box. |
| Unit and label | One distinct validated target box = one independent object sample; label from XML WNID. |
| Segmentation | HQ-SAM 2 Hiera-Large + HQ adapter; box-guided, modal masks. |
| Component policy (C0) | 1-pixel 8-connectivity diagnostic analysis only; retain all HQ-SAM 2 raw foreground components intact (`filtered_mask == raw_mask`, `rejected_mask == zeros`); zero DINOv2 loading or semantic similarity filtering during active extraction (supersedes historical C2). |
| Boundary policy (D_adapt) | Adaptive 0/1/2 px by retained foreground area `A`; exact Euclidean dilation, zero rejected components under C0 (rejected-component guard retained for historical C2 compatibility). User-selected default; overrides archive D0 default. |
| Geometry and storage | Native tight rectangular RGB PNG and packed final mask (`native_tight_rect_v1`, `packbits_v1`). Preserve source RGB and source-relative geometry. |
| Data quality | Validate annotations; retain 8-connected component diagnostics; flag geometric uncertainty/duplicates; source-level partition integrity; Zstandard Parquet metadata (`schema_version = "1.3.0"`, `preprocessing_version = "1.3"`). |
| Production output | ImageNet-Instance-Foreground master repository; final active foreground layer = **`C0 + D_adapt`**. |

### Document control

This is the canonical versioned decision record. Each adopted change replaces the active rule and is recorded with date, version and source. Keep the latest copy in the clean project alongside the pinned configuration and source-code provenance. Do not interpret exploratory options in the validation archive as active settings.

Sections 01–08 specify native-resolution dataset construction and reproducibility. Subsequent sections record adopted recognition implementation decisions.

## 02 / Runtime and dataset ingestion

### Pinned environment and checkpoints

Validation environment: Windows 11; Python 3.12.10; NVIDIA RTX 4000 Ada (20 GB); CUDA 12.8; torch 2.10.0+cu128; timm 1.0.31; numpy 1.26.4; scipy 1.13.1; opencv-python-headless 4.10.0; scikit-image 0.24.0; pandas 2.2.3; pyarrow 17.0.0; Pillow 13.0.0. Seed 42. Use evaluation mode and no gradients. On Windows, import torch before cv2/numpy/pandas as in the archived implementation.

| Checkpoint / model | SHA-256 (verify before use) | Role |
| --- | --- | --- |
| sam2.1_hq_hiera_large.pt<br>898,844,313 bytes | 03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05 | **Active C0 + D_adapt extraction** (verified on every C0 build). |
| vit_giant_patch14_dinov2.safetensors<br>4,545,971,222 bytes | 949077749c7a414f3443a007cf021d085bc11deb0b08959a6e32e170b1e8e359 | **Historical C2 audit only** (retained on disk for legacy `1.2` / `C2` checks; never verified, instantiated, or loaded during active C0 extraction). |

HQ-SAM 2 source: https://github.com/SysCV/sam-hq (sam-hq2 subdirectory, pinned commit `e696978d60352dc9a26b12631cd91781502c6546`). Under active `C0 + D_adapt`, `Models(filtering_strategy="C0")` loads HQ-SAM 2 only (`self.net = None`), skips `timm` / DINOv2 initialization, and never requires or hashes `vit_giant_patch14_dinov2.safetensors`. Historical DINOv2 `timm` identifier (`vit_giant_patch14_dinov2.lvd142m`) applies strictly to legacy `C2` compatibility; downstream `DINOv3` recognition (`§09`) remains completely separate and unaffected. Keep repository revision IDs, actual package lockfile, hardware and decoding details with the clean implementation; the validation archive does not contain the exact upstream commit IDs or weights.

### Source discovery and eligibility

Use authorized ImageNet-1K CLS-LOC images and matching original localization XMLs. Enumerate train and validation, not only the ImageNet-S benchmark subset. Map image label to WNID using official class metadata; validate n + eight digits AND membership of the 1,000-class mapping. Select XML object entries whose &lt;name> equals the source target WNID. Use the box label for the sample. Log absent XML, missing image, invalid WNID, mismatched targets, and invalid individual boxes; retain other valid boxes from the same image.

Decode RGB uint8; check existence, Image.verify(), full decode, positive image/XML dimensions, EXIF orientation and libjpeg warnings. Use one consistent decoded RGB array for masks and extraction. Flag corrupt JPEG warnings, reject unreadable images. For EXIF transforms, apply the corresponding geometric transform to annotation coordinates in the same coordinate frame; flag unresolved frame ambiguity rather than guessing.

### Bounding boxes and identity

For benchmark-compatible normal orientation, let sx=W/xml_W and sy=H/xml_H. For raw XML [x1,y1,x2,y2], use round(x\*sx), round(y\*sy); clamp lower endpoints to [0,W−1]/[0,H−1], upper endpoints to [0,W]/[0,H]; reject x2≤x1 or y2≤y1. Use half-open xyxy slicing. Record raw and corrected boxes and source XML index. The benchmark did not subtract 1 from XML coordinates; preserve that convention for reproduction. For ordinary target lists, keep stable zero-based target-box order; store the original XML ordinal separately in source provenance if other entries are skipped.

~~~
instance_id = f"{source_image_id}__box_{box_idx:02d}"
label = XML object name (WNID)
~~~

Do not split one box into several training samples. Do not use reference masks or class-name text prompts in extraction.

## 03 / HQ-SAM 2 and connected components

### A. Independent box-guided segmentation

Import build_sam2 and SAM2ImagePredictor from the HQ-SAM 2 repository, not an unrelated SAM2 installation. Build with configs/sam2.1/sam2.1_hq_hiera_l.yaml, checkpoint above, device="cuda", mode="eval", apply_postprocessing=True. Process source RGB once per image; use the same encoded image for each target box, independently.

~~~
model = build_sam2(cfg, ckpt, device="cuda", mode="eval",
                   apply_postprocessing=True)
predictor = SAM2ImagePredictor(model)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    predictor.set_image(rgb)
    for box in valid_boxes:
        masks, scores, low_res = predictor.predict(
            box=np.array(box, dtype=np.float32),
            multimask_output=False, hq_token_only=False)
        raw = np.squeeze(masks) > 0.5
~~~

Threshold the returned API mask exactly as above (not the low-resolution logits). The archived YAML calls this a logit threshold, but the actual inference script thresholds the API mask. Assert shape (H,W); keep the Boolean mask in memory. Store float(scores squeezed) as predicted IoU. Stability = count(low_res > 1) / count(low_res > −1), or 0 if denominator is zero. Reject empty masks, retain audit records and null final image and payload.

### B. Connected component analysis

Use cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8). Exclude label 0 (background). Neighbors are the eight immediately surrounding pixels; no dilation, closing, gap filling or larger connectivity radius beforehand. For each foreground label record total area, in-box area, tight half-open xyxy, centroid and native position.

Select C1 by max(in-box pixel count, total pixel count), lexicographic; if no component intersects the target box, choose largest global area and flag. Global-largest audit uses max(total area, in-box area). Resolve exact ties by original OpenCV label order (first). Preserve the entire selected component even outside the XML box. Rank remaining components by descending total area then descending in-box area; preserve label order on ties. IDs use &lt;instance_id>__comp_&lt;rank:03d>, C1 rank 001.

Keep component count, reference fraction = ref area/raw area, min Euclidean distance from each secondary component to C1 (computed via `distance_transform_edt` on the global foreground tight bounding rectangle when `n > 2`, bit-identical to full-image EDT), bbox overlap and exclusive peer-box intrusion. Distances of 2/3 pixels are proximity information only; no merging, morphological opening, artificial hole filling, or geometry/semantic component rejection is applied under active C0. Component count alone is diagnostic metadata and must not be treated as definitive evidence of physical object identity or occlusion.

### C. Non-destructive rule

One annotated instance can contain several visible disconnected regions. Under `C0 + D_adapt`, the retained mask preserves every raw HQ-SAM 2 foreground component intact in its original relative coordinates (`filtered_mask == raw_mask`); no generated pixels, hole filling, repositioning, semantic/geometric filtering, or largest-component-only deletion policy is applied.

## 04 / Component pass-through (`C0`) and zero-DINOv2 rule

### A. Active `C0` pass-through specification (supersedes `C2`)

On `2026-12-21`, the researcher approved **`C0 + D_adapt`** (`preprocessing_version = "1.3"`) as the active production foreground extraction methodology, superseding `C2 + D_adapt` (`preprocessing_version = "1.2"`).

```python
F = raw.copy()
assert np.array_equal(F, raw)
R = np.zeros_like(raw, dtype=bool)
```

- **Zero DINOv2 dependency**: Active C0 extraction does **not** verify, hash, instantiate, or load DINOv2 (`vit_giant_patch14_dinov2.safetensors` or ViT-Small), does **not** run `prepare(rgb, m)`, compute component embeddings, compute cosine similarity, apply the `0.300` threshold, write `embeddings.npz`, or emit `SIMILARITY_UNCERTAIN`.
- **Truthful C0 component metadata**: Every 8-connected foreground component (`comp_001..comp_N`) is retained (`accepted_component_ids = all_ids`, `rejected_component_ids = []`, `reason = "PASS_C0_RAW_MASK_ALL_COMPONENTS"`, `score = None`), with `raw_mask_area_px == component_filtered_mask_area_px == int(F.sum())`, `component_similarity_scores = {}`, `component_rejection_reasons = {}`, `similarity_threshold = null`, `feature_extractor_architecture = "none"`, and `feature_extractor_checkpoint = "none"`.
- **Historical C2 preservation**: Legacy C2 functions (`prepare(rgb, m)`, cosine `>= 0.300`, `HASH` with DINOv2) and on-disk weights remain untouched in the repository/local cache solely for historical `1.2` / `C2` auditability and regression verification.

### B. Adoption rationale, trade-offs, and limitations

- **Resource & quality rationale**: Across the five-way P1–P5 evaluation ([five-way review](FOREGROUND_FILTERING_REVIEW.md), historical evidence revision `b81bb69d`), P1 (`C0 + D_adapt`) achieved `0.867695` mIoU (`+0.000111` vs P5 `0.867584`, 95% CI `+0.000012` to `+0.000240`), `0.892546` Boundary F1 (`+0.000652` vs P5 `0.891894`), `0.937303` foreground recall (`+0.000223` vs P5 `0.937080`), `0.924336` foreground precision, and `3.85%` failure rate (`IoU < 0.50`, identical to P5) while removing `0` genuine raw foreground pixels (vs `192` removed by P5) and reducing projected construction time from `316.78` hours (DINOv2 Giant checkpoint) to `64.40` hours (`4.92×` speedup, within the `125.0`-hour cap; verified v1.3 C0 production benchmark `64.28` hours in `C:/OSR-Training/analysis/v1.3-c0/resource_recalc_v13_c0.json`, `199.47 GB` peak disk leaving `588.72 GiB` free >= `100 GiB` reserve, vs P1 estimate `199.93 GB` peak / `588.33 GiB` free).
- **Approved `D_adapt` background-pixel trade-off**: Compared with P5 (`C2 + D_adapt`), `C0 + D_adapt` retains `685` additional reference-background pixels across the 130-instance primary Tier-1 cohort in exchange for preserving all `192` genuine raw foreground pixels removed by C2 and gaining `+0.017776` recall (`0.937303` vs `0.919527` `C0 + D0`).
- **Raw-mask unwanted-fragment limitation**: Because `C0` applies no semantic or geometric rejection, unwanted disconnected specks or adjacent-object fragments present in raw HQ-SAM 2 masks remain in the extracted foreground (`38/88` held-out unwanted secondary components retained; `3.85%` Tier-1 failure rate). Downstream OSR recognition effects of retaining these fragments remain unmeasured until post-build training.

## 05 / Adaptive dilation and serialization

### A. Active boundary policy: `C0 + D_adapt`

This researcher-approved active policy supersedes both historical `C2 + D_adapt` and the fixed `D0` default in the validation YAML. Use retained foreground area `A = count_nonzero(F)` (equal to raw HQ-SAM 2 foreground area under `C0`), not box area, image size, or resized component area.

| Retained mask area A (native pixels) | Radius r (pixels) |
| --- | --- |
| A &lt; 4,096 | 0 |
| 4,096 ≤ A &lt; 32,768 | 1 |
| A ≥ 32,768 | 2 |

Compute Euclidean distance to the nearest retained foreground pixel in the native image. Under C0, `R = zeros` (`~R` is all-True); the `~R` guard is retained for legacy C2 compatibility. Native image bounds only; never clip to XML. No inpainting or separate morphological closing. Keep `r=0` exactly unchanged. An empty mask is a rejected/invalid instance, not an invitation to dilate.

~~~
A = int(F.sum())
r = 0 if A < 4096 else (1 if A < 32768 else 2)
E = F.copy() if r == 0 else (distance_transform_edt(~F) <= r)
E &= ~R
ring = E & ~F
assert not (E & R).any()
assert not (F & ~E).any()
~~~

Use scipy.ndimage.distance_transform_edt on Boolean complement. Archive implementation computes EDT within a tight padded crop (pad=max_r+2) with sentinel outside, equivalent within selected radius. Record r, added pixels, outside-XML pixels, change in 8-component count and hole creation/removal. Adaptive dilation may bridge gaps or close small holes; record rather than claiming every original gap is preserved.

### B. In-memory layers

Use the native expanded mask E for the final crop. Preserve all component positions. Raw, filtered and expanded masks, tight RGBA layers and component embeddings are transient. Diagnostic regeneration uses verified originals, the same boxes, checkpoints, runtime and inference sequence. For each diagnostic mask take min and max+1 foreground coordinates, keep original RGB with alpha 255 inside and zero RGBA outside. Keep diagnostics separate from permanent datasets.

## 06 / Quality control and dataset architecture

### Mandatory quality-control flags

Flag rather than discard on low predicted IoU &lt;0.70; near tie secondary/reference area ≥0.80; reference fraction &lt;0.50; reference overlap in own box/ref area &lt;0.50; zero in-box area; reference differs from global largest; exclusive peer-box intrusion/ref area ≥0.25; decoder corruption warning. Flag possible truncation (XML truncated or final mask touches image edge), possible occlusion (peer overlap ≥0.05 or verified disconnected parts). The archive also uses peer ground-truth capture; unavailable without reference GT in full ImageNet, so mark unavailable, not zero. Do not require ImageNet-S to construct the repository.

For within-image duplicate candidates, flag box IoU ≥0.50, box containment (intersection/min area) ≥0.90, or mask IoU ≥0.70. Inspect label, mask and geometry before deciding distinctness; retain valid boxes in master, record confirmed duplicates and omit redundant copies from distinct-sample manifest. No blanket overlap suppression. Store SHA-256 of source file bytes and 64-bit dHash; flag exact matches or Hamming distance ≤4. Preserve original train/val labels and group all instances of each source. For a confirmed duplicate cluster crossing official splits, quarantine from active split lists pending explicit disposition; never silently move official samples. This conservative conflict policy is a recorded implementation choice, not a benchmark result.

### Execution and recovery

Validate originals and XML, encode each image once with HQ-SAM 2, prompt each valid target independently, label native 8-connected components for diagnostics, choose the diagnostic reference component, apply `C0` all-component pass-through (`filtered_mask == raw_mask`, zero DINOv2) and `D_adapt` adaptive dilation, then crop tight rectangular bounds (`native_tight_rect_v1`). Record component geometry, decisions, geometric QC flags (omitting `SIMILARITY_UNCERTAIN` under C0), duplicate candidates, class coverage, size strata, exclusions and split membership.

Publish PNGs atomically and checkpoint instance records with transient packed mask BLOBs in SQLite. Verify artifacts before reuse. Stream metadata to Zstandard Parquet, check schema, row counts, identities, checksums and decoded masks before compacting the database. Rehydrate masks from verified Parquet via a temporary indexed store when rebuilding reports. Resume only under matching immutable inputs, configuration and implementation provenance.

## 06A / Permanent datasets

### ImageNet-BBox

### Eligibility

Enumerate all official ImageNet-1K training and validation images.

Include every readable source image that contains at least one valid original localization bounding box corresponding to the source target class.

Do not restrict the inventory by benchmark membership, per-class quotas or box count. Do not generate artificial bounding boxes for unannotated images.

Follow the implementation record for:

- XML parsing.
- WordNet label validation.
- Bounding-box coordinate correction.
- EXIF orientation.
- Image integrity.
- Annotation dimension validation.
- Invalid bounding-box handling.
- Duplicate annotation detection.

If some boxes are invalid, retain the image if at least one valid target bounding box remains.

### Storage

Preserve the original source image bytes and matching original XML annotations.

```text
ImageNet-BBox/
├── images/
│   ├── train/<wnid>/
│   └── validation/<wnid>/
├── annotations/
│   ├── train/
│   └── validation/
├── metadata/
│   ├── source_manifest.parquet
│   ├── bounding_box_manifest.parquet
│   └── class_mapping.json
├── quality_control/
├── reports/
├── README.md
└── DATASET_CARD.md
```

Use physical copies or verified filesystem links. Document the storage mechanism and any dependency on external source directories.

Preserve official split membership, source identifiers, class labels, hashes and annotation provenance.

Record all exclusions and their reasons.

### Native rectangular foreground storage

Take the half-open tight rectangle of the final expanded Boolean mask in the EXIF-oriented source frame. Save the cropped RGB as lossless uint8 PNG, retaining its original foreground values and setting other pixels to black. Save the aligned crop mask at the same dimensions with `packbits_v1` (C order, big bit order, zero trailing bits). Persist its SHA-256 and foreground count, the PNG hash, source dimensions, crop bounds, identity, label, QC and provenance. Preserve rejection records for empty results. Permanent records use the tight rectangle without resizing or an external border. Historical schema 1.2.0 square artifacts are decoded and sliced using their recorded offsets. The existing extraction writer and Arrow schema are the legacy implementation. [Reader contract](DATASET_CARD.md)

## 06B / Reproducibility

### Master seed

Use the recorded master seed:

```yaml
reproducibility:
  master_seed: 42
```

Initialize relevant random generators consistently, including Python, NumPy and PyTorch CPU/CUDA generators where used.

Use deterministic operations where supported.

Record operations that cannot be made deterministic.

Do not claim that setting random seeds alone guarantees bit-exact reproducibility.

### Derived random seeds

Whenever randomness is required, derive stable, operation-specific seeds from the master seed and relevant identifiers.

The derivation must support:

- Operation name.
- Source image ID.
- Instance ID.
- Experiment or run identifier.
- Epoch number, where applicable.
- Random stream identifier.

Use a stable algorithm such as SHA-256 over a documented canonical serialization of these fields.

Do not use Python's built-in `hash()` for persistent seed derivation.

Record the seed derivation algorithm, its version and the integer range used by each RNG library.

Do not make per-sample randomness depend on worker execution order, batch order or processing interruptions.

### Seed provenance

For every stochastic operation, record:

- Master seed.
- Derived seed or reproducible derivation inputs.
- RNG library and algorithm.
- Relevant configuration.
- Software version.
- Associated sample or run identifier.

For dataset sampling and partitioning, preserve the exact selected sample IDs and split manifests. The researcher approved 700 known, 100 proxy-unknown validation and 200 final unknown test classes, seed 42, `branch_balanced_random`, DAG-safe Wu-Palmer similarity with 100 adjacent and 100 distant classes. Known training uses official train sources; known validation and test use a source-disjoint 50/50 official validation split. Known identities are identical in all three roles. Proxy unknowns are limited to explicitly approved validation and recipe selection. Final unknowns are held out from model selection. Use one frozen partition across all architectures, preprocessing conditions and approved repeats. Taxonomic tiers describe WordNet relatedness.

The current foreground extraction and centring operations should not introduce unnecessary randomness.

### General training reproducibility requirements

Training reproducibility is governed by the following preservation requirements.

Retain all of the following.

- Weight initialization seed and initial checkpoint.
- Data sampler and shuffling seeds.
- Epoch-specific randomness.
- Augmentation seeds or reproducible transformation records.
- Synthetic background/noise seeds.
- Random generator states.
- Model, optimizer and scheduler states.
- Mixed-precision scaler state, where applicable.
- Epoch, global step and sampler progress.
- Software, hardware and configuration provenance.

Do not reinitialize identical random streams every epoch. Generate a reproducible sequence that varies across epochs.

For controlled experimental comparisons, use matched random streams, data partitions and initial states wherever scientifically appropriate.

Use fixed evaluation data and deterministic evaluation transforms, or explicitly recorded evaluation randomness.

Seed derivation v1 uses the first four SHA-256 bytes (unsigned big-endian, 0 through 4294967295 for all generators) of compact UTF-8 JSON [42,operation,source_id,instance_id,run_id,epoch,stream], empty strings for absent IDs and null for absent epoch. Initialize global generators with 42. Under the researcher-approved universal single-seed policy (`2026-12-23`, `src/standard_vit/repro.py::repeat_policy`), all six architectures plus ViT-SupCon and Hiera-MAE run **one initial repeat** (`repeat = 1`, reserved label seed `42`, derived via `seed("training", run="<prefix>:repeat-1", stream="global")`); two additional independent repeats (`repeat = 2, 3`, reserved label seeds `43, 44`) remain supported in code and deterministically derived via `seed("training", run="<prefix>:repeat-N", stream="global")` **only** after explicit researcher authorization. DataLoader workers use the picklable `WorkerInit` initializer (`seed("dataloader_worker", run=run, epoch=epoch, stream=str(worker_id))`) without resetting global RNG inside training loops. Noise atlases remain fixed across repeats at master seed `42`. Preserve every confirmed duplicate in master storage and exclude redundant samples from active lists. Report unresolved candidates.

## 07 / Metadata schema and acquisition

[METADATA_SCHEMA.json](../configs/METADATA_SCHEMA.json) active version 1.3.0 defines field order, types and nullability (`preprocessing_version = "1.3"` for active `C0 + D_adapt`, `supported_preprocessing_versions = ["1.2", "1.3"]`, `parquet_compression = "zstd"`). Use the 13-field source and 10-field box manifests under `ImageNet-BBox/metadata`. `ImageNet-Instance-Foreground/annotations/metadata.parquet` has 85 fields keyed by `instance_id`. It joins source identity, split and WNID, boxes, extraction measurements, flags, disposition, geometry, provenance, `storage_layout`, `stored_height`, `stored_width` and final output. Under schema 1.3.0 (`storage_layout = "native_tight_rect_v1"`), `stored_height == crop_h` and `stored_width == crop_w`, while the seven nullable square-padding fields (`canvas_size`, `pad_top`, `pad_bottom`, `pad_left`, `pad_right`, `dx`, `dy`) are `null`. Active `C0 + D_adapt` rows truthfully record `component_filtering_strategy = "C0"`, `boundary_expansion_strategy = "D_adapt"`, `feature_extractor_architecture = "none"`, `feature_extractor_checkpoint = "none"`, `similarity_threshold = null`, `component_similarity_scores = {}`, `component_rejection_reasons = {}`, `rejected_component_ids = []`, and `component_filtered_mask_area_px == raw_mask_area_px` (with zero fabricated DINOv2 values). Historical `1.2` (`C2`) and schema `1.2.0` (82 fields, centered square with four padding widths and translation offsets) remain supported for reading legacy artifacts. Resolve original paths under `ImageNet-BBox` and final paths under `ImageNet-Instance-Foreground`. Only active split CSVs define membership.

Store `mask_packed` as nullable Arrow binary. Use `mask_height`, `mask_width`, `mask_encoding_version`, `mask_bit_order` and `mask_packed_sha256`. Record `final_image_path` and `final_image_sha256` separately. Preserve source dimensions and crop bounds.

### Acquisition and persistence

The researcher authorizes acquisition of all necessary ImageNet-1K ILSVRC2012 CLS-LOC inputs, including official annotations, devkit, training images and verified validation replacement or repair. Exclude unrelated variants and the full ImageNet database. Respect provider authentication, terms and access restrictions. Inventory original localization XML and official labels before selecting images. Verify trusted checksums, compute local SHA-256, reject unsafe paths and reconcile split counts and identities. Preserve original bytes and archives. Read eligible originals directly from archives where feasible.

Use a standalone single-writer manager outside the dataset trees with an atomic local manifest, durable partial files, bounded exponential retries and verified completed-file reuse. Recheck local chunks on relaunch. Append only on matching HTTP 206 ranges, total size and stable remote validator. Preserve partials on changed identity, ignored ranges, authorization errors or HTTP 416. Refresh expired links privately. Finalize by atomic rename after integrity checks. Allow whole-file fallback only for approved small resources. Require demonstrated recovery before large transfers. Never record credentials or signed URLs in reports or Git.

## 08 / Evidence and version provenance

### Adopted-method evidence (`C0 + D_adapt` v1.3 and historical C2 archive)

- **Active `C0 + D_adapt` (`v1.3`) evidence (`2026-12-21`)**: Following the R3.8 `316.78`-hour GPU-budget halt under `C2 + D_adapt` (`199.20h` DINOv2 CUDA compute floor), the five-way evaluation in [`FOREGROUND_FILTERING_REVIEW.md`](FOREGROUND_FILTERING_REVIEW.md) (reusing 2,352 raw HQ-SAM 2 instances / 11,366 components and 130 non-calibration Tier-1 verified masks from historical evidence revision `b81bb69d6576aa0dab419d838a53258abc260dcb`) measured `0.867695` mIoU, `0.892546` Boundary F1, `0.937303` foreground recall, `0.924336` foreground precision, and `3.85%` failure rate for `P1 (C0 + D_adapt)` with `64.40` projected construction hours (`4.92×` speedup vs `316.78h`), `199.93 GB` projected peak storage, and `588.33 GiB` projected remaining free space. Production v1.3 C0 subset verification (`C:/OSR-Training/analysis/v1.3-c0/resource_recalc_v13_c0.json`, `128` sources / `147` nonempty boxes on NVIDIA RTX 4000 Ada, zero DINOv2) measured **`64.28` projected construction GPU hours** (`gate_passed: true`, `<= 125.0h`), `159.67 GB` steady / `199.47 GB` peak simultaneous disk, and `632,135,255,510` B (`~588.72 GiB`) remaining free reserve (`>= 100 GiB`).
- **Historical `C2 + D_adapt` validation archive (superseded for active production extraction)**: HQ-SAM 2 selected on 2,000-image image-level benchmark (mIoU 0.8299) and 153 visually verified instance references (mIoU 0.8552 vs 0.8458 for SAM 3.1 PVS). Historical C2 threshold 0.300 calibrated on 116 components; held-out 88 components: F1 0.7244, recall 0.9200, precision 0.5974. Historical C2 is not statistically superior to all-component retention, but was conservative relative to largest-only filtering. Final historical C2 + D_adapt Tier-1 mIoU 0.857098, Boundary F1 0.886629, failure 3.27% (153-instance cohort); Tier-2 approximate mIoU gain +0.004030 vs C0+D0. Fixed 2px dilation reduced Tier-1 mIoU; not adopted.

These benchmark cohorts include watershed-assisted visually verified masks; Tier-2 is approximate; raw-mask unwanted fragments (`38/88` held-out secondary components) remain retained under C0. No claim of perfect extraction, identity verification, dataset novelty, or bit-for-bit reproducibility across hardware.

### Authoritative source files

PREPROCESSING_VALIDATION_REVIEW.zip (uploaded 05 Dec 2026; ZIP CRC check passed). Archive SHA-256:

~~~
43226bae84d9b08480839c1ad014e41104a4c5e2575b44518b787d1926ec51a6
~~~

| Archive file | Role |
| --- | --- |
| PREPROCESSING_CONFIG.yaml | Environment, checkpoints, thresholds, QC and storage policy; D_adapt promoted to active policy by user. |
| MASTER_DATASET_SPEC.md / METADATA_SCHEMA.json | Historical architecture and superseded 60-field schema. |
| scripts/run_instance_inference.py / prepare_dataset.py | HQ-SAM 2 API and benchmark coordinate handling. |
| scripts/analyze_components.py / run_dinov2_components.py | Reference ordering, masked feature pipeline, float16 cosine calculation. |
| scripts/evaluate_components_and_combined.py / run_boundary_experiment.py | C2 selection, filtered-area radius, guarded exact EDT. |
| PREPROCESSING_RECOMMENDATION.md / COMBINED_PREPROCESSING_COMPARISON.csv | Reported decision evidence. |

### Revision log

| Version / date | Decision change |
| --- | --- |
| 2.10 / 2026-12-29 | Completed evaluation-lifecycle integration: resolved `BUG-051` (`SiglipVisionModel.vision_model` rectangular forward), enabled configured `S11` kNN sensitivity calibration/evaluation independently on `known_validation` (reference `k=20` fixed), reused exact chunked top-k search in semantic retrieval, hardened standalone `fit-ovr`/`evaluate-ovr` CLI with full cohort/receipt/archive/approval checks, wired `--overlay-dir` and `--osr-calibration` across all six runners, connected secondary OvR, multi-shard semantic analysis, attribution diagnostics, and 6-comparison scalar paired reports into `scripts/evaluate_study.py::execute_lifecycle()` and report aggregation (`38/38` CPU tests PASS). Preprocessing remains `v1.3`, schema `1.3.0`. |
| 2.9 / 2026-12-29 | Extended post-training shared OSR evaluation from 8 to 11 primary detectors (`S09` MSP, `S10` OpenMax with documented SciPy Weibull backend, `S11` exhaustive chunked cosine/L2 kNN with source-image exclusion), producing `660` primary detector evaluation combinations (`30` runs × `2` views × `11` detectors) without adding training runs or changing preprocessing (`v1.3`, schema `1.3.0`) or training recipes. Added separate secondary frozen-feature OvR evaluator, comprehensive semantic representation analysis (`Hit`/`Precision`/`kNN` vote, extended geometry/silhouette, effective rank/diversity, adjacent-unknown separability, PCA/UMAP with explicit unavailable guard), 11-probe OSR/per-class stability & area-adjusted attribution diagnostics, and 6-comparison scalar paired summary (`E3 vs E4` priority). |
| 2.8 / 2026-12-29 | Recorded the researcher's nine accepted batch, accumulation and LR settings for Q8. Preprocessing remains v1.3, schema 1.3.0. |
| 2.7 / 2026-12-29 | Adopted the Q8 early-stopping-only policy for 11 stages, the three loss thresholds, continuation schedules and duration-based queue ordering. Preprocessing remains v1.3, schema 1.3.0. |
| 2.3 / 2026-12-23 | Recorded researcher-approved class partition methodology and source-role policy (RD-016). Preprocessing remains v1.3, schema 1.3.0. |
| 2.2 / 2026-12-23 | Completed final pre-training integration corrections directly on `main` (new main-only development policy, no additional feature branches): (1) completed full 10-step automatic OSR evaluation lifecycle in `scripts/evaluate_study.py` (`schema: 2`, `osr_common_evaluation_v3`, `--execute-all`, verified `.provenance.json` + SHA-256 artifact reuse, fail-closed tamper rejection, gated oracle excluded) and generalized `src/osr/artifacts.py` + `src/standard_vit/features.py` (`reference_condition` override) for canonical `E1`–`E5` / `RESNET-E1..E5` dynamic exports; (2) enforced unconditional common `--bucket-bank` across all five conditions (`E1`–`E5`) during evaluation (`allow_rect` on `E1` inference in `src/{vit_supcon,hiera_mae}/study.py`) and fixed `vit`/`hiera` `--output` directory resolution; (3) strengthened `scripts/run_study.py` fail-closed preflight (clean repo, dataset/relocation gate, receipt, approved class partition, resolved recipe/config validity, resource report, bucket bank/noise atlas, `pair.json`, actual approval file existence + SHA-256 + full stage payload binding), parent/config checkpoint post-verification, and `final-model-registry.json` (`schema: 2`) recipe binding via `load_registered_recipe()` (preventing silent pilot fallback in evaluation); and (4) implemented verified NVMe relocation-evidence contract (`src/experiments/relocation.py`, `scripts/verify_relocation.py`, `src/standard_vit/study.py::load_cohort()`, `BUG-018` software gate) preserving immutable original production provenance. Dataset extraction (`C0 + D_adapt`, `v1.3`, schema `1.3.0`) and actual NVMe files remain untouched. |
| 2.1 / 2026-12-23 | Implemented and CPU-verified all 15 previously pending non-ResNet `E2`/`E3`/`E5` runtime preprocessing adapters (`src/experiments/adapters.py`, `src/{vit_supcon,hiera_mae,dinov3,convnextv2,siglip2}/`), `state_dict`-preserving rectangular support (`dynamic_img_size=True` for ViT-B/16; cached zero-param `Unroll`/`Reroll` + bicubic `pos_embed`/`decoder_pos_embed` for Hiera-Base sparse MAE; `DynamicMultiCrop` preserving aspect ratio & E5 foreground parity for DINOv3 axial RoPE; stride-32 FG-FCMAE aligned masks for ConvNeXt V2; `interpolate_pos_encoding` for SigLIP 2), unified 6-architecture execution orchestrator (`scripts/run_study.py`, replacing `_execute_multistage_placeholder` with fail-closed preflight + post-verification + final model registration), 60-cell common evaluation orchestrator (`scripts/evaluate_study.py`, `6 × 5 × 2`), and architecture-scoped `paired_run_prefix` fixing shared seed/init provenance across `E1`–`E5` (`configs/experiment_registry.json`, `pending_e1_e5_adapter_experiments: []`). GPU verification and post-dataset gates remain pending; live `C0 + D_adapt` extraction and NVMe migration (`BUG-018`) untouched. |
| 2.0 / 2026-12-23 | Finalized exactly six recognition architectures, one training pipeline each, five preprocessing experiments (`E1`–`E5`) per architecture, `master_seed: 42`, `initial_repeats: 1`, and **`30` primary runs** via canonical registry [`configs/experiment_registry.json`](../configs/experiment_registry.json) / [`src/experiments/study_registry.py`](../src/experiments/study_registry.py) and [`scripts/run_study.py`](../scripts/run_study.py). Removed superseded standalone supervised ViT/Hiera entry points and configs, `VIT-F01`/`VIT-F02`/`VIT-BENCHMARK`, `dinov3_vits16`, ConvNeXt V2 `standard_fcmae` and `--supervised-only`, and standalone fixed-batch `configs/resnet50.json` (preserving shared infrastructure and `src/resnet50/schedule.py`). Documented explicit pending `E2`/`E3`/`E5` runtime preprocessing adapter dependencies for non-ResNet architectures. Dataset extraction (`C0 + D_adapt` v1.3, HQ-SAM 2, schema `1.3.0`) unchanged. |
| 1.15 / 2026-12-23 | Integrated `feat/integrate-supcon-hiera-opt-policy` (`b006518`) into `main` (`239eb6f`), preserving live `C0 + D_adapt` extraction (`v1.3`, schema `1.3.0`) and `dba5746` adaptive ResNet-50 scheduling. Adopted the researcher-approved universal single-seed policy (`master_seed: 42`, `initial_repeats: 1`, `additional_repeats_reserved: 2` with reserved label seeds `43`/`44` and deterministic SHA-256 seed derivation v1) across all six architectures plus ViT-SupCon and Hiera-MAE (`configs/resnet50_adaptive.json` and `configs/siglip2.json` set to `repeats: 1`; legacy `configs/resnet50.json` preserved untouched at `repeats: 3`; `initial_repeats: 1` added to ViT/Hiera/SupCon/MAE registries; `configs/optimization_policies.json` updated), added picklable `WorkerInit` DataLoader seeding, and added dataset-independent partition, matched-cohort, bucket/atlas verification, ResNet-50 training/evaluation orchestrators, and fail-closed readiness gate. Class partition remains proposed pending researcher approval (`docs/CLASS_PARTITION_RECOMMENDATION.md`); NVMe migration (`BUG-018`) remains deferred. |
| 1.14 / 2026-12-22 | Integrated researcher-approved Hiera-Base two-stage sparse MAE (`§16`, `feat/hiera-mae`) and ViT-B/16 two-stage SupCon (`§12.1`, `feat/vit-supcon`) alongside ResNet-50 adaptive progressive batch-size scheduling (`§11`, `§15`, `origin/main` `v1.13`), and added reusable shared optimization-policy infrastructure (`src/optimization/`, `§17`) with pilot-recipe artifacts clearly separated from approved production defaults. Preserved `HIERA-ORIGINAL`/`HIERA-FOREGROUND`, `VIT-E01`/`VIT-E02`, `configs/resnet50.json`, `configs/resnet50_adaptive.json`, `configs/dinov3.json`, `configs/siglip2.json`, and preprocessing `v1.3` (`C0 + D_adapt`, schema `1.3.0`). |
| 1.14 (branch `feat/hiera-mae`) / 2026-12-21 | Added researcher-approved Hiera-Base two-stage sparse Masked Autoencoder (MAE) pretraining + end-to-end supervised fine-tuning (`HIERA-MAE-ORIGINAL`, `HIERA-MAE-FOREGROUND`, §16) aligned with official `facebookresearch/hiera` (`b12b842542ee5c757fcfec8c41f6b56fcbe89b65`, adapted to `q_pool=3` for exact 1:1 `timm==1.0.31` `hiera_base_224` transfer and padding-aware FP32 reconstruction over valid image content). Preserved `HIERA-ORIGINAL`/`HIERA-FOREGROUND` as inactive historical references, left dataset extraction (`v1.3`, `C0 + D_adapt`, schema `1.3.0`) and other architectures unchanged. |
| 1.13 / 2026-12-22 | Recorded the researcher-approved, software-verified progressive effective batch-size schedule (`adaptive_progressive_cosine_v1`, `configs/resnet50_adaptive.json`, checkpoint format `osr-resnet50-adaptive-v1`) and cosine-calibrated linear noise-scale learning rate (`linear_noise_scale_v1`, `scale_lr: false`) for ResNet-50 V1.5 (`§11`, `§15`), preserving the historical fixed-batch recipe (`configs/resnet50.json`, `osr-resnet50-v1`), standard BatchNorm, architecture, and preprocessing v1.3 (`C0 + D_adapt`) / schema `1.3.0`. Empirical benefits on the production cohort and OSR task remain unverified pending dataset completion and approved validation runs. |
| 1.13 (branch `feat/vit-supcon`) / 2026-12-21 | Added researcher-approved ViT-B/16 two-stage Supervised Contrastive Learning (`VIT-SUPCON-ORIGINAL`, `VIT-SUPCON-FOREGROUND`, §12.1) as the primary ViT training strategy while preserving historical cross-entropy §12 (`VIT-E01`, `VIT-E02`) and leaving dataset preprocessing (`v1.3`, `C0 + D_adapt`, schema `1.3.0`), Hiera, ResNet-50, DINOv3, ConvNeXt V2, and SigLIP 2 unchanged. |
| 1.12 / 2026-12-21 | Researcher approved migration from `C2 + D_adapt` (`v1.2`) to **`C0 + D_adapt` (`v1.3`)** under active schema `1.3.0` (`native_tight_rect_v1`): retained all HQ-SAM 2 raw foreground components intact (`filtered_mask == raw_mask`, zero DINOv2 loading/hashing/embeddings during extraction), bumped `preprocessing_version` to `"1.3"` while preserving `"1.2"`/`"1.2.0"` read compatibility and DINOv3 downstream recognition, and recorded P1 subset/production benchmark evidence (`64.40h` P1 / `64.28h` C0 benchmark vs `316.78h` C2, `4.92×` speedup), `D_adapt` background-pixel trade-off, and raw-mask unwanted-fragment limitation. |
| 1.11 / 2026-12-17 | Updated Section 07 to active schema 1.3.0 (85 fields, `native_tight_rect_v1`, `stored_height == crop_h`, `stored_width == crop_w`, nullable square-padding fields `null`) while keeping preprocessing rules frozen at v1.2 and retaining read support for historical schema 1.2.0 (82 fields). |
| 1.10 / 2026-12-17 | Approved the native rectangular serialization contract and five-condition dynamic ResNet-50 preprocessing. |
| 1.9 / 2026-12-11 | Added the researcher-approved post-training S01–S08 scoring protocol in §14. Preprocessing v1.2 and schema 1.2.0 continue to govern the dataset pipeline. |
| 1.8 / 2026-12-11 | Added approved SigLIP 2 Base/16 downstream recognition and reproducibility rules in §13. Preprocessing stays at v1.2 and the metadata schema at 1.2.0. |
| 1.7 / 2026-12-11 | Integrated the previously approved standard ViT-B/16 recognition specification in §12. Preprocessing stays at v1.2 and the metadata schema at 1.2.0. |
| 1.6 / 2026-12-11 | Record the Architecture 04 audit and approved foreground-weighted FCMAE in §10.1. |
| 1.5 / 2026-12-10 | Record the approved scratch TorchVision ResNet-50 V1.5 implementation in §11. |
| 1.4 / 2026-12-10 | Record the approved ConvNeXt V2-Base and FCMAE implementation in §10. Preprocessing remains at v1.2 and Arrow schema at 1.2.0. |
| 1.3 / 2026-12-10 | Record the approved scratch DINOv3 implementation in §09. Preprocessing remains at v1.2 and Arrow schema at 1.2.0. |
| 1.2 / 2026-12-08 | Researcher extended acquisition authorization across all required CLS-LOC phases. No scientific change. |
| 1.2 / 2026-12-08 | Researcher approved compact final masks, in-memory intermediates, unified metadata and persistent annotation-first recovery. Scientific settings unchanged. |
| 1.1 / 2026-12-07 | Researcher approved permanent BBox copies, centred square black RGB and aligned masks, separate final manifest and seed provenance. |
| 1.0 / 2026-12-05 | Initial controlled record. User selects C2 + D_adapt as active method; retains original masks and all accepted preprocessing policies. Exact code details transcribed from supplied archive. |

Reproduction boundary: upstream git commits, downloaded original ImageNet bytes and model weights are not embedded in the archive or this document. Benchmark decoding used Pillow RGB for segmentation and OpenCV RGB for components; production uses one consistent RGB decode and explicit EXIF handling, as specified above. Thus the record enables reconstruction of the chosen algorithm but cannot guarantee identical bytes without the same pinned code, data, decoding and runtime.

## 09 / DINOv3 recognition

The recognition implementation is derived independently from the DINOv3 methodology. It uses the ImageNet fast training recipe for initial SSL and the Gram recipe for subsequent anchoring. The pinned Meta revision is `6876159a11b4df116f30f667f8c9888617df0751`. The upstream DINOv3 License was reviewed. The implementation uses original PyTorch code and scratch initialization. [DINOv3 paper](https://arxiv.org/abs/2508.10104) · [Upstream revision](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751) · [Upstream license](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md)

| Backbone | Patch | Embedding | Blocks | Heads | MLP ratio | Parameters at zero storage tokens |
| --- | --- | --- | --- | --- | --- | ---: |
| `dinov3_vitb16` | 16 × 16 | 768 | 12 | 12 | 4 | 85,666,560 |

*(Note: Alternative backbone `dinov3_vits16` was removed on `2026-12-23`; only scratch `dinov3_vitb16` is retained. Authoritative record and code agree on scratch initialization.)*

The normalized feature interface returns the final class embedding, row-major patch embeddings, grid dimensions and storage-token embeddings. Token order is CLS, configured storage tokens, then RGB patch tokens. Masked patch embeddings are replaced before attention. Axial RoPE rotates patch queries and keys using separate height and width normalization, patch-center coordinates and base 100. RoPE arithmetic is FP32. Blocks use pre-LayerNorm, GELU, LayerScale and fixed-count residual sample dropping on each branch during training. Standard attention can be selected explicitly in place of PyTorch SDPA with the same scale and softmax. Scratch initialization uses truncated-normal linear weights, normal CLS and storage tokens, fan-in-uniform patch projection and zeroed mask token. The teacher is an exact copy of the full initialized student, including both heads. [Fast ImageNet recipe](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/configs/train/vitl_im1k_lin834.yaml)

SSL takes identically augmented global tensors for the masked student and unmasked teacher and adds local crops for the student. Separate DINO and iBOT MLP heads use a unit-normalized bottleneck and bias-free prototype layer. DINO averages eligible teacher–student image-view pairs, including all local-to-global pairs and excluding the matching global-view diagonal by default. iBOT selects corresponding masked patch rows, balances them independently and gives each masked crop total weight one before dividing by all global crops. Teacher target normalization uses three Sinkhorn iterations in log space in FP32. KoLeo uses the nearest distinct normalized class embedding within each physical global view and sums the per-view penalties. The recipe weights are DINO 1, iBOT 1, KoLeo 0.1. With accumulation, all three objectives retain physical-micro-batch statistics. The no-gradient teacher advances by EMA after each successful student update. [Default SSL recipe](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/configs/ssl_default_config.yaml)

Image augmentation uses bicubic independently sampled global and local crops, horizontal flip, jitter, grayscale, blur, solarization and ImageNet RGB normalization. The configurable crop defaults are 224 and 96 pixels, with scale ranges [0.32, 1.0] and [0.05, 0.32]. For the two alternating global branches, effective blur probabilities are 0 and 0.9 at the pinned revision because its blur helper passes the complement into torchvision's application probability. Local blur probability is 0.5. Only the second global branch applies solarization, with probability 0.2. Optional diagnostics measure native mask mass inside local crop rectangles using the canonical packed mask. They record empty and near-empty counts and leave augmentation draws independent of mask membership. Patch-aligned multi-crop dimensions bypass adaptive dimension bucketing. [Upstream augmentations](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/data/augmentations.py) · [Upstream blur helper](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/data/transforms.py)

The separate Gram stage starts the student and EMA teacher from completed SSL for the same condition, cohort and recipe. Its frozen anchor starts from that teacher backbone and refreshes by an optional scheduled copy of the same run's EMA teacher. An aligned global crop can use higher resolution for the anchor. Its dense feature grid is resized by bicubic interpolation before patch selection. The default uses all patches in each image and the mean squared difference of signed pairwise cosine similarities. The implementation also supports masked or unmasked selection with batch-level similarities. A fixed configurable Gram weight and fresh AdamW state are used for this stage. [Upstream Gram recipe](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/configs/train/dinov3_vit7b16_gram_anchor.yaml)

The two profiles use one approved exposure list and WNID split. Original RGB and stored foreground PNG share instance identities, ordering, initialization and scheduler settings. Training rows must be official-train, canonically active foreground pairs. Source and original-image digest grouping enforce downstream partition boundaries. All training XML object classes must be known. Original files, PNGs and XML are validated against their canonical identities. This interface records native mask coverage and source repetitions inherent in the supplied list.

Native Windows uses ordinary PyTorch, a guarded CLI and spawn-compatible workers, including zero-worker mode. AdamW, cosine schedules, temperature and learning-rate warmup, layer-wise decay, clipping and prototype-layer LR freeze use successful optimizer-step positions. FP16 uses gradient scaling. BF16 and FP32 are supported explicitly. Atomic checkpoints bind stage, condition, full configuration and class split/cohort digests, and include both networks, both heads, optimizer/scaler, progress, RNG and the Gram teacher when applicable. The seed policy uses the existing SHA-256 derivation with per-sample augmentation and per-epoch order. Exact equality across GPU models, drivers or attention backends is outside the verification.

Downstream training freezes the EMA backbone and fits one linear head of size K from the final normalized class token. Known-validation top-1 selects the head and ties keep the earliest epoch. The shared ViT evaluator supplies raw maximum-logit knownness, known-validation calibration, closed-set accuracy, AUROC, OSCR, TNR at 95% TPR, and per-difficulty results when the shared split supplies those labels. Both conditions can use the same original-image test cohort. Upstream linear benchmarks optionally compare multiple heads and aggregate intermediate-layer features. [Upstream linear evaluation](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/eval/linear.py)

Synthetic verification exercised B/16 and S/16 at standard crop sizes and a rectangular resolution, SDPA and standard attention parity, direct loss-equation comparisons, mask correspondence, finite gradients and EMA. A Windows worker loaded the same deterministic crops as worker-zero mode. A synthetic paired cohort exercised mid-epoch restart, condition-bound checkpoints, Gram refresh, frozen linear heads and common-original evaluation. Same-host CPU restart reproduced the uninterrupted teacher tensors exactly. [Measured verification and runtime](PROJECT_STATUS.md#dinov3-windows-training-and-evaluation-2026-12-10)

## 10 / ConvNeXt V2-Base and FCMAE

Architecture 04 uses `timm==1.0.31` with `convnextv2_base`, `pretrained=False`, four stages of depths `[3, 3, 27, 3]` and widths `[128, 256, 512, 1024]`. Every block has a 7 × 7 depthwise convolution, channel LayerNorm, 4× linear expansion, GELU, GRN, linear projection, configured stochastic depth and a residual. There are 36 blocks and stride-32 spatial reduction. GRN uses the per-sample spatial channel L2 norm, relative normalization by mean channel response plus epsilon, and learnable residual scale and bias initialized to zero. Timm initializes linear and convolution weights with truncated normal standard deviation 0.02 and zero bias. Global average pooling and affine LayerNorm produce 1,024 features. The randomly initialized classification head has K outputs, with 88,717,800 total parameters when K is 1,000. [Woo et al., ConvNeXt V2](https://arxiv.org/abs/2301.00808) · [Official dense architecture](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2.py)

FCMAE uses the authors' dense masked convolution approach in standard PyTorch. A Boolean patch grid with hidden value 1 expands to scales 32 at the input and 8, 4, 2, 1 at encoder stages. The input is zeroed before the stem. Stage downsampling uses nonoverlapping, patch-aligned windows and each result is zeroed at hidden positions. Each block zeroes hidden positions both before and after the depthwise convolution, before computing FP32 GRN statistics, and after residual addition. This excludes hidden activations induced by convolution, LayerNorm, linear biases or residual paths. The spatial encoder parameters use the same timm names and layout as the dense classifier. The sparse PyTorch reference uses MinkowskiEngine with active coordinate storage. This implementation computes dense tensors and has different memory and compute requirements. [Author's dense masking reference](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/TRAINING.md) · [Official sparse encoder](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2_sparse.py)

The final feature map passes through a 1 × 1 projection to 512 channels, substitution of a learned mask token at hidden sites, one standard ConvNeXt V2 block, and a 1 × 1 projection to 3,072 pixel predictions per patch. The decoder and projections use the dense weight initialization above. The mask token uses a normal distribution with standard deviation 0.02. Images use explicit rectangular grids of 32 × 32 patches. Independent normal-noise ranks retain `int(eligible_patches * (1 - mask_ratio))` visible patches. At 224 × 224 without letterboxing, 19 of 49 are visible and 30 are hidden. The shared default mask ratio is 0.60. Paired seeds derive from master seed 42, the source and instance IDs and the epoch for training. Validation omits the epoch to fix the draw. [Official FCMAE model](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/fcmae.py) · [Official pretraining configuration](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/main_pretrain.py)

Targets default to per-patch normalized ImageNet-standardized RGB using the sample variance and epsilon `1e-6`. The standard baseline averages per-patch MSE over hidden, valid patches, with FP32 target statistics and loss reductions. Letterboxing uses the shared aspect-preserving transform. The optional bucket list is assigned by nearest observed log aspect ratio. New letterbox pixels have a separate validity map. Fully artificial patches are excluded from mask ranking and loss, partial patches use only valid pixels for statistics and MSE, and at least one eligible patch stays visible in a padded grid with multiple candidates. Existing black pixels in the stored dataset canvas count as image content. Both conditions use the same validity rule, loss and random mask procedure. The standard baseline reduces by scored patches across accumulated microbatches. Section 10.1 defines the primary objective.

The two profiles share a content-addressed cohort, class mapping and recipe. `CNX-E01` trains both stages on original images and `CNX-E02` trains both on stored foreground images. Training is restricted to original official-train, known training assignments with canonical active membership. The shared reader confirms source and digest grouping, image and annotation hashes, and that all annotated training objects belong to the known set. Mixed known and non-known training sources are rejected for both profiles. Bucket assignment uses observed image dimensions and a fixed configured list. ImageNet normalization constants are fixed. The data reader allows multiple instance exposures per source when the supplied cohort includes them. Foreground construction uses externally trained HQ-SAM 2 under the frozen v1.3 (`C0 + D_adapt`) preprocessing specification (historical v1.2 baselines used HQ-SAM 2 + DINOv2 C2). The recognition model itself initializes at random. Using an external ImageNet recognition checkpoint would constitute a distinct transfer protocol.

Fine-tuning transfers every spatial tensor from the completed FCMAE checkpoint and checks keys, shape, dtype and exact values. Decoder components are discarded and the newly initialized post-pool normalization and K-way head are retained. AdamW updates all layers using cross-entropy. Both stages support warmup, cosine decay, optional gradient clipping, mixed precision and accumulation. The shared image policy uses bicubic letterboxing with deterministic horizontal flips during training. The upstream fine-tuning entry point also exposes erasing, Mixup and CutMix. The paired project recipe omits them and uses plain cross-entropy, a constant configured weight decay within each stage, and a single learning-rate schedule for all trainable layers. The classifier uses the timm default head initialization scale of 1. [Official fine-tuning configuration](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/main_finetune.py)

Each stage uses two rotating atomic checkpoint slots and an atomically published SHA-256 pointer. Checkpoints record model, optimizer, scheduler, scaler, RNG and sampler state, successful update and epoch counters, resolved recipe, Git and runtime versions, and class and cohort identifiers. The per-epoch order and per-instance draws are deterministic. The fine-tuning identity records the pretraining checkpoint digest. Same-host CPU restart at a saved mid-epoch optimizer update reproduced model tensors exactly in both stages. Raw classifier logits use shared validation-calibrated MLS. Feature export before fine-tuning uses unmasked encoder maps, spatial means and non-affine LayerNorm with epsilon `1e-6`. Fine-tuned features come from the trained pooling and affine normalization. Reconstruction reporting averages squared errors by valid pixel counts and uses stored, aligned masks where available.

The pinned official revision is `2553895753323c6fe0b2bf390683f5ea358a42b9`. The upstream repository licenses code under MIT and released ImageNet model weights under CC BY-NC 4.0. The project uses timm and local PyTorch integration without vendored Meta source or released weights. The Windows verification environment used Python 3.12.10, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128 and timm 1.0.31. The synthetic checks covered Base construction, patch and prediction shapes, independent masks, GRN reductions, constant black targets, masked-only loss, gradients, strict transfer, exact leakage invariance and the shared OSR and checkpoint interfaces. [Pinned license](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/LICENSE) · [Windows commands](models/CONVNEXTV2.md)

### 10.1 / Architecture audit and foreground-aware reconstruction

The original classifier and decoder pass the revised audit in timm 1.0.31. The stem is a 4 × 4 convolution at stride 4 followed by channel LayerNorm. Three transitions use channel LayerNorm and 2 × 2 stride-2 convolutions. At 224 × 224 the four maps have shapes `[B,128,56,56]`, `[B,256,28,28]`, `[B,512,14,14]` and `[B,1024,7,7]`. Tests verify depthwise groups, expansion and projection widths, GELU, zero-initialized GRN, stochastic-depth configuration, residuals, global mean and affine normalization. The classifier produces `[B,1024]` features, `[B,K]` logits and `[B]` MLS on square and rectangular inputs. The dense masked encoder excludes hidden activations from convolution and GRN at every scale. The one-block 512-channel decoder produces 3,072 predictions per patch. Hidden input perturbations preserve encoder outputs and predictions under fixed masks. The implementation retains dense initialization and rectangular, padding-aware masks as adaptations of the reference. [Paper](https://arxiv.org/html/2301.00808) · [Dense architecture](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2.py) · [Sparse encoder](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2_sparse.py)

FG-FCMAE is the **sole active** ConvNeXt V2-Base reconstruction objective (superseded `standard_fcmae` and `--supervised-only` paths removed on `2026-12-23`). For spatial pixel `i`, use random-hidden flag `m_i`, valid-region flag `v_i`, target-instance membership `f_i` and background weight `b = 0.0`. The error is mean squared error across the three RGB channels. Define `w_i = m_i × v_i × (f_i + b × (1 - f_i)) = m_i × v_i × f_i`. The objective is `sum(w_i × error_i) / sum(w_i)` with `target_normalization = "foreground"` and `norm_pix_loss = true`. Canonical profiles are `CONVNEXTV2-E1` through `CONVNEXTV2-E5` (all five runtime adapters implemented and CPU-verified via `src/experiments/adapters.py` on `2026-12-23`; GPU verification and post-dataset approvals remain pending). Segmentation and target statistics are used exclusively in loss and diagnostics. Patch selection and its deterministic seeds remain independent of segmentation.

With foreground target normalization, every valid foreground RGB scalar in a patch contributes to its FP32 mean and sample variance. For selected elements, `mean = sum(x) / count`, `variance = sum((x - mean)^2) / max(count - 1, 1)`, and `target = (x - mean) / sqrt(variance + 1e-6)`. Empty sets have no target contribution. With positive background weight, valid background scalars use the same calculation over their own set in the patch, including background-only patches. `valid` normalization uses all valid RGB elements in the patch. `standard_fcmae` retains equal weighting of scored patches when valid pixel counts differ between patches.

Packed masks are read from the canonical Parquet. An instance-to-row-group/offset index supports lazy reads with worker-local handles. The cache holds at most one projected group of up to 32 MiB per process, with 32-row streaming for large groups. The preflight iterates packed records in bounded batches and checks bytes, hash, count and geometry for both image frames. The original target mask maps to EXIF-transposed source coordinates using canonical crop and padding offsets. The foreground PNG uses the centered instance mask. Binary masks use nearest-neighbor interpolation and the same aspect fit, offsets and flip as RGB. New letterbox padding has a separate validity mask. Stored PNG borders remain image content with foreground membership zero. Invalid masks produce an instance/source audit and block training pending correction to the shared reviewed cohort.

Each effective group counts scored foreground pixels and weighted background pixels before backward. Each micro-batch divides its numerator by that common denominator. Zero-contribution micro-batches leave the gradient unchanged. An empty effective group fails with its IDs and coverage before any optimizer or learning-rate scheduler update. Validation aggregates numerator and denominator across its fixed masks. Diagnostics record effective weight, mask coverage, target-space error and separate RGB error derived from ground-truth patch statistics. The primary zero-weight background is excluded from the RGB and target-space metrics.

Explicit objectives use checkpoint format `osr-convnextv2-v2`. The full recipe contributes to both checkpoint identity and the paired-run hash. The legacy recipe shape retains its exact config hash and v1 checkpoint format with the standard objective. CPU synthetic verification reproduced both stages after restart, exercised both primary input profiles, and confirmed legacy standard training without packed masks. It matched accumulated updates to a combined reference and verified exact direct-gradient zeros outside the scored selection. [PowerShell commands](models/CONVNEXTV2.md) · [Measured verification](PROJECT_STATUS.md#foreground-aware-fcmae-and-architecture-04-audit-2026-12-11)

## 11 / Standard ResNet-50 V1.5

Architecture 05 uses `torchvision==0.25.0+cu128` and `resnet50(weights=None, num_classes=K)` with standard convolutional Kaiming initialization. The stem is 7 × 7 stride 2, BatchNorm, ReLU and max pooling. The four bottleneck stages contain `[3, 4, 6, 3]` blocks with widths `[256, 512, 1024, 2048]`. V1.5 places each stage's bottleneck downsampling stride in the 3 × 3 convolution. At 224 × 224 the stage grids are 56 × 56, 28 × 28, 14 × 14 and 7 × 7. Adaptive average pooling exposes an unnormalized `[B, 2048]` embedding. A linear classifier maps it to `[B, K]` raw logits. The parameter count is `23,508,032 + 2,049K`, with 25,557,032 parameters at K = 1,000. All layers are trainable. The wrapper exposes optional pooled or spatial stage outputs and the last `layer4` block for gradient-based attribution. [TorchVision specification](https://docs.pytorch.org/vision/stable/models/resnet.html) · [Original ResNet paper](https://arxiv.org/abs/1512.03385) · [Model implementation](../src/models/resnet50.py)

The legacy original and foreground profiles use the shared canonical paired exposure list, split and class mapping. Paired seeds initialize all parameters and buffers identically and bind the SHA-256 fingerprint across the two runs. Source-identity and digest checks enforce partition integrity. The reader checks annotated training-object labels and rejects conflicting selected labels for repeated originals. Each profile uses the same aspect-preserving letterbox, fixed RGB normalization and seeded horizontal flip. A reference square size of 224 × 224 is configured. Optional homogeneous rectangular batches use the existing nearest-aspect bucket assignment. The recognition wrapper consumes the stored foreground images from the frozen preprocessing pipeline.

The supervised objective is plain known-class cross-entropy. On `2026-12-23`, the adaptive progressive batch-size recipe (`configs/resnet50_adaptive.json`, policy `adaptive_progressive_cosine_v1` v1, checkpoint format `osr-resnet50-adaptive-v1`, [`src/resnet50/schedule.py`](../src/resnet50/schedule.py)) became the **sole active ResNet-50 production recipe**; standalone fixed-batch `configs/resnet50.json` and `RESNET-ORIGINAL`/`RESNET-FOREGROUND` execution profiles were removed (canonical IDs are `RESNET-E1` through `RESNET-E5`, migrated from `RESNET-E1-v2`..`RESNET-E5-v2`). It keeps the same ResNet-50 V1.5 architecture, SGD optimizer (`momentum: 0.9`, `weight_decay: 0.0001`, single optimizer instance preserving momentum buffers across all transitions), 90 epochs, 5 warmup epochs, `reference_lr: 0.1`, `reference_batch_size: 256`, and physical micro-batch size `32`, while stepping the target effective batch size deterministically across inclusive epochs: `1–5` (`b=32, A=8, B=256`), `6–48` (`b=32, A=8, B=256`), `49–62` (`b=32, A=16, B=512`), and `63–90` (`b=32, A=32, B=1024`). Under `linear_noise_scale_v1`, `training.scale_lr` must be `false` (enforced fail-closed in config loading and `fit()` to prevent double scaling), and each optimizer update uses `η_adaptive(t) = η_cos(s_ref) × (B_e / B_0)`, preserving the approximate noise scale `η_adaptive(t) / B_e = η_cos(s_ref) / B_0` (`g ≈ ηN / [B(1 − m)]`, Smith et al., ICLR 2018; Devarakonda et al., AdaBatch 2017). Reference progress `s_ref` is mapped from epoch and sample-exposure progress (`s_ref = e × U_0 + clamp(x_before / (N_e − last_group_size_e), 0, 1) × (U_0 − 1)` for `U_e > 1`, with single-update edge rules matching warmup peak and final zero-LR endpoint; `U_0 = ceil(N / B_0)` dynamic, `U_e = ceil(N / B_e)` dynamic, `U_total = sum_e U_e`, `S_total = 90 × N`), matching the fixed-batch integer schedule identically when `B_e = B_0`.

Sequential gradient accumulation divides summed cross-entropy losses over all micro-batches in each optimizer group by the epoch's target effective batch size `B_e` (preserving the dynamic-tail convention on the final short group). BatchNorm continues to operate per physical micro-batch with trainable affine parameters, running statistics, singleton-tail `.eval()` protection, and AMP overflow buffer restoration (no SyncBatchNorm, Ghost BatchNorm, GroupNorm, or frozen BatchNorm); sequential accumulation is therefore not mathematically identical to a physically larger batch when batch-dependent operations are present. Effective update groups use the same exposure rules across conditions. Total exposure depends on each condition’s stopping point. The shared known-validation balanced accuracy selects the best checkpoint, with lower validation loss and earlier epoch breaking ties. Epoch-boundary resume restores parameters, buffers, optimizer (including momentum buffers), deterministic scheduler state, scaler, RNG, schedule/bank identity, and exposure progress from verified rotating checkpoints; cross-format resume between `osr-resnet50-v1` and `osr-resnet50-adaptive-v1` fails closed. Empirical effects of the adaptive schedule on ImageNet-1K and OSR metrics remain unverified. [Adaptive recipe](../configs/resnet50_adaptive.json) · [Training implementation](../src/resnet50/trainer.py)

Cross-evaluation uses MLS and negative energy from a single logits pass per partition. Threshold calibration uses known validation in the training image condition at 95% known acceptance. Test-swept AUROC, OSCR and TNR at 95% known TPR are reported separately. Parquet exports carry checkpoint and manifest digests, class and cohort identities, preprocessing, partition, seed, raw logits and pooled embeddings. Synthetic checks exercised the square and rectangular paths, raw logits parity, intermediate shapes, gradient-based attribution compatibility, SGD, paired initialization, BatchNorm restore, all four cross-evaluations and known-training export. [PowerShell commands](models/RESNET50.md) · [Measured verification](PROJECT_STATUS.md#standard-resnet-50-v15-2026-12-10)

## 12 / ViT-B/16 two-stage Supervised Contrastive Learning (SupCon)

On `2026-12-21` (finalized `2026-12-23`), the researcher established canonical two-stage Supervised Contrastive Learning (Khosla et al., NeurIPS 2020, [arXiv:2004.11362](https://arxiv.org/abs/2004.11362)) as the **sole active** ViT-B/16 training pipeline (`VIT-E1` through `VIT-E5`). Standalone end-to-end supervised cross-entropy (`VIT-E01`/`VIT-E02`), pretrained fallback (`VIT-F01`/`VIT-F02`), and `VIT-BENCHMARK` entry points/configs were removed on `2026-12-23` while preserving shared `src/standard_vit/` infrastructure. Dataset preprocessing (`v1.3`, `C0 + D_adapt`, schema `1.3.0`) is unaffected.

- **Backbone & initialization**: Exact standard `timm` `vit_base_patch16_224` encoder (`pretrained=False`, 224 × 224 RGB, 16 × 16 patches, 196 spatial tokens + 1 CLS token, learned absolute position embeddings, width 768, 12 blocks, 12 heads, MLP 3,072). No VIPeR, positional-embedding shuffling, MAE, or architectural modifications. Paired conditions share identical encoder, projection-head, and Stage 2 classifier initial states derived from `master_seed: 42` via SHA-256 seed derivation v1.
- **Stage 1 (SupCon representation learning)**: Two independently seeded, label-preserving augmented views per exposure (`B` exposures → `2B` views) pass through the encoder and a separate projection head `768 -> Linear(768) -> ReLU -> Linear(128) -> L2 norm` (FP32). The 768-D CLS vector and 128-D projection embedding remain explicitly separated. Objective is canonical two-view SupCon loss in FP32 with reference temperature `τ = 0.1` (configurable, not experimentally tuned), self-exclusion from both `P(i)` and `A(i)`, and no joint cross-entropy loss. Invalid temperatures, nonfinite/unnormalized embeddings, unknown labels, missing positives, and single-class batches fail closed.
- **Matched two-view augmentation & class-balanced sampler**: Retains approved aspect-preserving 224 × 224 letterboxing and independent SHA-256 view streams (`view_1`, `view_2`) with zero cross-condition view mixing and no saved augmented images. Stronger augmentations (`color_jitter`, `grayscale`, mild affine) are exposed only as disabled candidate options. Optional deterministic class-balanced batch sampler uses initial reference `8` classes × `4` samples (`32` exposures → `64` views → `64 × 64` similarity matrix), prefers distinct source images per class, forbids silent rare-class oversampling by default, and logs physical contrastive batch size separately from effective optimizer batch size (gradient accumulation does not expand the similarity matrix).
- **Stage 2 (Frozen-backbone linear probe)**: Loads the verified completed Stage 1 encoder checkpoint, removes the projection head from the classification path, freezes all encoder parameters (`requires_grad=False`), keeps the encoder in `.eval()` mode, and trains only a newly initialized `Linear(768, K)` head (`K` from the approved known-class mapping) with hard-label cross-entropy. Encoder weight invariance and nonzero classifier gradients are verified each epoch. Best checkpoint selection uses `known_validation` top-1 (earliest tie).
- **OSR & feature separation**: Primary export exposes native 768-D CLS embeddings compatible with `S01`–`S08` (including COSTARR) via existing `src/osr/` without modification. Stage 1 128-D projection embeddings are restricted to separate `diagnostic_only` artifacts and must never be substituted as classifier input.
- **Implementation & runbook**: Isolated package [`src/vit_supcon/`](../src/vit_supcon/), CLI [`scripts/vit_supcon.py`](../scripts/vit_supcon.py), profiles [`configs/vit_supcon.json`](../configs/vit_supcon.json), template [`configs/vit_supcon_recipe.template.json`](../configs/vit_supcon_recipe.template.json), and runbook [`docs/models/VIT_SUPCON.md`](models/VIT_SUPCON.md). Final Stage 1/2 training hyperparameters and GPU resource budgets remain pending researcher approval after production dataset construction releases the GPU.

## 13 / SigLIP 2 Base/16 recognition

Use `google/siglip2-base-patch16-224` revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`. Its 1,500,800,904-byte safetensors file has SHA-256 `612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b`. The pinned adapter uses Transformers 4.57.6, Hugging Face Hub 0.36.0, Tokenizers 0.22.2 and the base PyTorch requirements. Hugging Face exposes this fixed-grid SigLIP 2 checkpoint as `SiglipModel`. Vision and text each have 12 layers, 12 heads, width 768 and MLP width 3,072. Vision embeds 16 × 16 RGB patches and adds a learned 196 × 768 absolute position table. Post-encoder normalization and native multi-head attention pooling produce 768 visual features. The text tower has 256,000 vocabulary entries and 64 positions. It projects the last pooled position to 768 features. [Checkpoint and configuration](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2) · [Pinned Transformers implementation](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/siglip/modeling_siglip.py)

The pretrained model has 375,187,970 parameters. Training updates 92,884,226 parameters, including all vision and pooling weights and the two learned scalars. The 282,303,744 text parameters are frozen and only used to build the cache. Image steps use the cached bank as a nonpersistent, detached buffer. Image-text logits use unit L2 visual and text vectors, FP32 dot products, one exponential of the learned log scale, and the learned shared bias. The pretrained scalar values are 4.724453449 for the log scale and −16.771724701 for bias. Nonfinite logits and nonpositive or nonfinite scales fail explicitly. The supervised objective reduces stable, unweighted binary cross-entropy over all B × K image-class pairs. Each image matches the text for its own label, including when other images repeat that label. Separate mean positive and negative pair losses are reported. [SigLIP](https://arxiv.org/abs/2303.15343) · [SigLIP 2](https://arxiv.org/abs/2502.14786) · [Google Big Vision](https://github.com/google-research/big_vision)

Use the reviewed known-class index order and canonical WNID mapping. Generate the single template `A photo of a {class_name}.` and retain both its displayed form and lowercased tokenizer input. The first official synset synonym is used except for the WNID-specific disambiguations derived from the devkit glosses. The native Gemma tokenizer right-pads to 64, appends EOS and supplies token IDs to the native text tower. Text encoding runs in FP32 CPU inference with one thread. The atomically published cache binds the exact weights, tokenizer and software versions, split digest, class names and indices, template, text dimensions, normalization and vector digest. Both fine-tuning conditions and the pretrained reference share this cache.

Recognition resizes each input once using aspect-preserving bilinear fit with black letterbox padding to 224 × 224. The loader converts EXIF-oriented RGB bytes to [0,1] by division by 255 and applies mean and standard deviation 0.5 per channel. The visual wrapper accepts only the reference square grid. The shared canonical paired cohort preserves source IDs, hashes, split memberships and matched instance exposures. Train and evaluation views use the same normalization. The training view allows the shared seeded horizontal flip.

Both profiles share the AdamW recipe, successful-update warmup and cosine schedule, and effective batch size. Checkpoint selection takes the earliest best top-1 epoch on the configured known validation view. Rotating epoch checkpoints restore vision, scale, bias, optimizer, scheduler, scaler and RNG state. They bind code, recipe, initialization, dataset, text cache and progress. The shared classifier adapter exposes the pooled visual representation. Feature export also supports its unit-normalized alignment representation.

Knownness increases with MLS, MSP, negative energy, maximum image-text cosine, maximum sigmoid and MCM. MCM takes the largest softmax value over raw cosines divided by its temperature once. Per-checkpoint scoring thresholds use known validation at 95% acceptance and transfer unchanged to the two held-out views. Optional visual-centroid cosine fits unit-normalized visual centroids on known training images. No text bank is involved in that fit. The optional retrieval gallery uses known training visual features. Existing native-mask inference perturbations yield pooled visual stability, classification consistency and MLS changes. Maximizing cosine, logits and sigmoid gives equivalent rankings for a fixed positive scale and shared bias up to numerical ties. [MCM scoring formulation](https://arxiv.org/html/2211.13445#S3) · [PowerShell commands and limitations](models/SIGLIP2.md)

## 14 / Post-training scoring

Use one frozen classifier per approved recognition checkpoint. The first eight approved knownness rules are maximum raw logit, negative energy, maximum class-conditional diagonal Gaussian log-density, negative minimum shared within-class Ledoit–Wolf Mahalanobis squared distance, maximum class-conditional diagonal GMM log-density, COSTARR, negative minimum squared Euclidean centroid distance and maximum unit cosine centroid similarity. The [scoring runbook](models/OSR_SCORING.md) defines the numerical implementations. The primary pooled-feature reference uses native representations and float64 fitting. PCA is disabled in the reference. Diagonal GMM uses training-only BIC with candidate counts 1, 2, 4 and 8. Statistical class scores use equal class treatment.

Use the checkpoint's approved reference view for fitting and independent known-validation calibration. The pretrained SigLIP 2 reference uses the approved reference view and COSTARR's effective linear layer consists of the normalized visual input, the scaled ordered normalized text weights and the learned bias. Compute COSTARR class prototypes and extrema from correctly classified known-training inputs, and require feature-to-logit verification. The detector score favors known classes, and the unchanged classifier prediction supplies the primary class prediction.

Accept scores at or above the highest known-validation threshold attaining at least 95% empirical acceptance. Reuse that threshold and fitted detector for both held-out views. Fit, calibration and test partitions remain distinct. Compare the paired original-trained and foreground-trained runs within the same test condition. See the existing [experiment plan](EXPERIMENT_PLAN.md) for E1–E5.


### 14A / SSB-inspired semantic difficulty evaluation

The 2026-12-30 authorization extends RD-025 with two secondary semantic strata and their differences. The eleven primary scorers include the eight above plus MSP, OpenMax and kNN. The primary endpoint remains overall AUOSCR. For each checkpoint, fit on known training and calibrate on independent known validation once per scorer. Use the original reference for E1, foreground for E4 and the study selection view for E2, E3 and E5. ResNet-50 uses the selection view for all five profiles. The selection view is foreground. Both test views use the same frozen detector and calibration. Class-specific E5 noise belongs exclusively to training. The original classifier supplies OSCR predictions, including for OpenMax.

Use the approved [partition](cand_700k_100uv_200u.json) and its frozen DAG-safe Wu–Palmer evidence. The canonical JSON digest is `35b9e7e615ee42f8c5213e411ece62cb87a2e8d4c278c721153baea7aff4a704`. The class-list digest is `46fb70a6799d4464c83b7eccc44dca4cb485ed1eef4549aa67616978026fa4d6`. The seed is 42. The common evaluator checks all test identities, preserves the 700 known classes and uses the 200 held-out unknowns in Overall. It selects the 100 distant classes for Easy and the 100 adjacent classes for Hard. All groups use identical known test instances. The 100 proxy classes remain in unknown validation. [OSR scoring](models/OSR_SCORING.md) specifies metrics, pairing and exports.

## 15 / Dynamic ResNet-50 preprocessing

Use ImageNet mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225] after RGB compositing and conversion to float32 in [0, 1]. Fit E2–E5 uniformly with scale `min(H/h,W/w)`, integer round-to-even and half residual padding rounded down on the leading side. Use area downsampling, bilinear upsampling and exact copies for equal dimensions. Use premultiplied mask coverage and the existing adaptive mask threshold. Preserve the foreground, content and external padding masks.

Training shares flip probability 0.5, ColorJitter probability 0.5 with brightness, contrast and saturation 0.2 and hue 0.05, and grayscale probability 0.1 with RGB output. Seed each draw from master seed 42, versioned source/instance and repeat identifiers and epoch. For E3–E5 compute contrast statistics from currently transformed foreground pixels and apply the same operation order and parameters. Recompose E4's black and E5's noise only after photometry. External padding never contributes to jitter statistics. Primary evaluation uses deterministic full photographs and separately identified annotation-guided foregrounds.

E5 uses one lossless atlas per canonical WNID from the versioned coordinate-tile generator. Sample binary 0/255 at equal probability with identical RGB channels. Atlas axes use the maximum frozen bucket dimensions. For an axis of length n, indices represent coordinates starting at `-(n // 2)`. Read the matching center coordinates without interpolation. Bind the bank digest, file and RGB hashes, shape, generator configuration and WNID seed. Only an approved known training WNID selects its class atlas in the primary pipeline.

The common ResNet-50 bank uses direct padding optimization and observable shape routing. Begin at area 224 × 224, alignment 32 and 5% area tolerance. Shape-homogeneous physical batches preserve matched instance exposures, with paired epochs and an identical adaptive optimizer-update schedule across `RESNET-E1`–`RESNET-E5` (`osr-resnet50-adaptive-v1`, bound into the frozen bank selection and recipe digest). Protect singleton physical batches using existing BatchNorm running statistics and maintain standard V1.5 adaptive pooling and native 2,048-dimensional features. [Experiment conditions and gates](EXPERIMENT_PLAN.md)

## 16 / Hiera-Base two-stage sparse Masked Autoencoder (MAE)

On `2026-12-21` (finalized `2026-12-23`), the researcher established two-stage sparse hierarchical MAE pretraining followed by end-to-end supervised fine-tuning (`HIERA-E1` through `HIERA-E5`) as the **sole active** Hiera-Base training pipeline; standalone supervised-from-scratch Hiera (`HIERA-ORIGINAL`/`HIERA-FOREGROUND`, `configs/hiera.json`, `scripts/hiera.py`) was removed on `2026-12-23`. Primary references: Ryali et al., ICML 2023 ([arXiv:2306.00989](https://arxiv.org/abs/2306.00989)) and official `facebookresearch/hiera` at commit `b12b842542ee5c757fcfec8c41f6b56fcbe89b65` (Apache 2.0 source license; zero pretrained weights downloaded or used).

- **Backbone**: Exact `timm==1.0.31` `hiera_base_224` (`pretrained=False`, RGB 224 × 224, patch stride 4, 4 stages of widths `(96, 192, 384, 768)`, depths `(2, 3, 16, 3)`, heads `(1, 2, 4, 8)`, mask unit `32 × 32` px → `7 × 7 = 49` units, dense stage grids `56², 28², 14², 7²`, final pooled dim `768`).
- **Stage 1 (Sparse MAE pretraining, `known_train` only)**: Configurable reference `mask_ratio = 0.60` (`len_keep = int(49 * 0.40) = 19` visible, `30` masked), deterministic SHA-256 per-instance/per-epoch mask draws (`master_seed: 42`) independent of class label and foreground membership. Sparse encoder processes visible mask units only across all 4 stages (`8×8, 4×4, 2×2, 1×1` per unit under `q_pool=3`, matched 1:1 to `timm`'s `hiera_base_224` classifier). Official `multi_scale_fusion_heads` formula generalized to `q_pool=3` fuses all 4 stages via strided `Conv2d` (`8×8, 4×4, 2×2`) + `Identity` → sum → `LayerNorm(768)`. Official MAE decoder: width `512`, depth `8` `HieraBlock`s, `16` heads, `mlp_ratio=4.0`, `decoder_pos_embed [1, 49, 512]`, `Linear(512, 3072)` predicting `32 × 32 × 3` CHW-per-unit targets matching `get_pixel_label_2d`.
- **Padding-aware standard MAE loss (FP32)**: Reconstructs ALL valid image content (no foreground loss weighting; distinct from ConvNeXt V2 FG-FCMAE). External letterbox padding is excluded from target mean, target variance, and MSE using explicit runtime geometry `valid_mask` (never inferred from black RGB). Foreground masks are strictly read-only diagnostics (`fg_only_mse`, `bg_only_mse`, `masked_fg_fraction`, `bg_only_masked_units`, `zero_variance_units`).
- **Stage 2 (End-to-end supervised fine-tuning)**: Loads verified Stage 1 encoder checkpoint, discards decoder/fusion/mask tokens, strictly transfers all encoder tensors (and optional `encoder_norm → head.norm`) into `HieraBase224Classifier(K)` (`K` from approved split), keeps ALL encoder stages and head trainable (`requires_grad=True`, unlike ViT-SupCon linear probing), trains with cross-entropy, selects best checkpoint on `known_validation` top-1, and integrates unmodified with `src/osr/` (`S01`–`S08` including COSTARR on 768-D pooled features).
- **Implementation & runbook**: Isolated package [`src/hiera_mae/`](../src/hiera_mae/), CLI [`scripts/hiera_mae.py`](../scripts/hiera_mae.py), profiles [`configs/hiera_mae.json`](../configs/hiera_mae.json), template [`configs/hiera_mae_recipe.template.json`](../configs/hiera_mae_recipe.template.json), and runbook [`docs/models/HIERA_MAE.md`](models/HIERA_MAE.md). Final Stage 1/2 training hyperparameters and GPU resource budgets remain pending researcher approval.

## 17 / Shared architecture-aware optimization policy framework

- **Reusable infrastructure ([`src/optimization/`](../src/optimization/))**: Implements validated fixed effective batch sizing, linear warmup + cosine decay (`inclusive_minus_one` and `dinov3_step` modes preserving all legacy scheduler endpoints), configurable batch-size LR scaling with double-scaling guard and cap, gradient accumulation / clipping / AMP overflow gating (`accumulate_and_step` advances optimization-dependent schedules **only** on successful optimizer updates), optional exposure-based progressive AdamW scheduling (`adamw_progressive_sqrt_v1`: `60% @ 1×, 20% @ 2×, 20% @ 4×` sample-exposure budget with bounded transition handling, `max_lr_cap`, `max_transition_lr_ratio`, `transition_ramp_updates`, and state-preserving transitions without mutating AdamW `betas`/`eps`), step telemetry (`OptimizationStepTracker`), and guarded pilot planning (`src/optimization/pilot.py`, `scripts/optimization_policy.py`).
- **Theoretical caveat (AdamW progressive LR heuristic)**: Applying `scaled_lr = cosine_reference_lr * sqrt(current_effective_batch / reference_effective_batch)` while holding AdamW `betas` and `epsilon` fixed is an **experimental heuristic**, **not** theoretically equivalent to the full Adam SDE scaling rule of Malladi et al. (NeurIPS 2022), which additionally scales `1 - beta1`, `1 - beta2`, and `epsilon`.
- **Preservation boundaries**:
  - **ResNet-50**: Authorized `adaptive_progressive_cosine_v1` (`src/resnet50/schedule.py`, `configs/resnet50_adaptive.json`) is the sole active recipe and remains unmodified.
  - **DINOv3 SSL/Gram**: Exposes read-only `reference_lr_scaling_info()` (`sqrt_wrt_1024`, actual scaled LR `~1.77e-4` at `B=32`) and preserves EMA, teacher-temperature, weight-decay (`0.04 → 0.4`), layer-decay, patch-LR multiplier, KoLeo (`micro_batch_size >= 2`), and prototype-freeze schedules. Progressive batch transitions are **not** activated.
  - **SigLIP 2**: Fixed-batch fine-tuning uses `B=32, lr=5e-6, wd=0.01, warmup=1/10`.
  - **ViT-SupCon**: Preserves physical contrastive batch `8×4=32` (`64` views, `64×64` similarity matrix; accumulation **never** expands the similarity matrix), 768-D CLS primary OSR representation, and 128-D projection diagnostic-only separation.
  - **Hiera-MAE & ConvNeXt V2**: Preserve sparse Hiera MAE (`q_pool=3`, decoder `512/8/16`, `mask_ratio=0.60`, padding-aware FP32 MSE) and ConvNeXt V2 FG-FCMAE (`b=0`, foreground-weighted normalized reconstruction) objectives and mask policies unchanged.
- **Recipe resolution**: [`configs/optimization_policies.json`](../configs/optimization_policies.json) and `configs/recipes/*_pilot.json` supply pilot defaults. The [Q8 builder](../scripts/build_approval_package.py) applies the researcher-approved settings below and binds each resolved recipe to its checkpoint policy and resource evidence.


## Unified validation checkpoint selection (researcher authorization, 2026-12-23)

The 30-run study uses foreground validation. In the revised Q8 recipes, every optimization stage runs until patience expires. Epoch and update horizons control the learning-rate schedule. Warmup and transition grace suspend patience. Exact metric improvements select the best checkpoint even when the improvement is too small to reset patience. The [checkpoint policy](../configs/checkpoint_policy.json) defines the metric, direction, patience and meaningful change for each stage.

- Classification (ResNet-50, ViT linear probe, Hiera fine-tune, DINOv3 linear probe, ConvNeXt V2 fine-tune, SigLIP 2 fine-tune): maximize dataset-level balanced accuracy, break exact ties by lower known validation classification loss and then earlier epoch. Balanced accuracy is mean recall over represented known classes. Macro precision and F1 use the union of classes with true or predicted support, treating undefined class precision as zero. SigLIP 2 uses its class-aware sigmoid objective for validation loss; other classifiers use cross entropy.
- ViT Stage 1: minimize validation two-view SupCon loss on a fixed known-validation cohort and deterministic embedding batch order. Hiera MAE and ConvNeXt V2 FCMAE: minimize validation reconstruction objective on known-validation samples with fixed per-instance validation masking. DINOv3 SSL and Gram maximize balanced k-NN accuracy using the EMA teacher, a fixed known-training reference and known-validation samples.
- Trainable stages retain their existing identity-bound atomic resume formats and durable progress pointers, which publish `last.pt` and selected `best.pt` snapshots. Best weights are restored at training completion and verified before stage verification, final testing and feature export. Best and resume snapshots are independent of subsequent in-memory updates. The stage pointer and digest identify the committed checkpoint; incomplete or corrupt best artifacts block evaluation. A historical run lacking the new balanced/reconstruction/contrastive selection history cannot be retroactively certified under this policy; new runs must use the updated implementation.
- Classification validation uses known validation for classification metrics and the independent unknown-validation partition, when present, only for MLS-based OSR monitoring. Unknown test exposure is prohibited. Missing unknown validation yields null OSCR/AUROC/PR-AUC. Global scoring uses combined predictions and knownness scores; PR-AUC is trapezoidal area under precision-recall with known as positive, score ties grouped and initial point recall zero/precision one. Existing AUIN is the same calculation; AUOUT reverses the positive class and score. No average precision is reported. OSR metrics never enter selection, patience or learning-rate scheduling. Final detection and calibrated feature-based methods retain known-training-only fit and known-validation calibration.
- Resume state records selection history, best epoch/value/loss, meaningful-improvement anchor and patience, stopping reason and existing optimizer/scheduler/scaler/sampler/RNG state. Final-model registry includes per-stage selection summaries where applicable and selected SHA-256. Existing final evaluation results retain checkpoint identity and the test suite includes top-1/top-5, balanced accuracy, macro precision/recall/F1, confusion matrix, OSCR, AUROC, PR-AUC and TNR@95.

Actual production dataset-dependent training, checkpoint recovery, validation distributions, detector fitting and final evaluation remain pending. Preprocessing v1.3, source-image disjoint splits, dataset count, seed, architecture count and experiment count are unchanged.

## 18 / Approved implementation decisions and Q8 revision

The 28 December decisions cover initialization, geometry, data loading and common validation. The 29 December revision governs stopping and execution order.

- **Approved `RD-016` class manifest**: [`docs/cand_700k_100uv_200u.json`](cand_700k_100uv_200u.json) is approved directly on `main` (`approved: true`, `class_lists_sha256: 46fb70a6799d4464c83b7eccc44dca4cb485ed1eef4549aa67616978026fa4d6`, `700/100/200` [`100` adj + `100` dist], seed `42`, 50/50 source-grouped val/test).
- **Cohort-layer duplicate exclusions (`RD-022` / `BUG-024`)**: Conflicting-WNID exact SHA-256 exclusion (`exclude_all_conflicting_wnid_exact_sha256_v1`) plus optional `--confirmed-near-duplicates` manifest (`.cache/pending-patches/bug024/confirmed_near_duplicate_exclusions_v1.json`, `14` confirmed `d=0`/`d=1` pairs, `28` src / `28` inst, `payload_sha256: 71de9edb...`). Valid `FLAGGED_FOR_REVIEW` rows (including `131` `dHash` collisions and `n03781244_9319__box_00`) are retained with staged sensitivity reporting (`src/experiments/sensitivity.py`).
- **Deterministic bicubic `pos_embed` interpolation (`BUG-025`, Option A)**: Exact differentiable 1D separable bicubic operator `M_h @ X @ M_w.T` (`src/models/pos_embed.py`), caching only constant geometric weight matrices (never trainable embeddings or parameters, `state_dict()` unchanged), preserving `torch.use_deterministic_algorithms(True)` and architecture-specific `antialias`/`align_corners` across `vit:supcon_stage1`, `hiera:mae_pretrain`, `hiera:finetune`, and `siglip2:finetune` (CUDA-verified across all 4 stages; SigLIP 2 parity `0.00e+00`).
- **Windows-safe persistent DataLoader (`BUG-026`)**: Shared `worker_loader_kwargs()` and `SharedEpoch` (`torch.tensor(..., dtype=torch.int64).share_memory_()`) in `src/experiments/dataloader.py`, ensuring `persistent_workers=(num_workers > 0)`, configurable `prefetch_factor`, `pin_memory`, `non_blocking` transfers, and epoch propagation under Windows `spawn` across all 6 architectures.
- **Common foreground-only checkpoint selection (`RD-023`, Option B)**: Active `selection_condition` set to `"foreground"` across active recipes (`vit_supcon_pilot.json`, `hiera_mae_pilot.json`), `src/optimization/pilot.py`, and queued workflows; final evaluation remains on both `original` and `foreground` views; `E5` class noise and `unknown_test` remain prohibited in selection.
- **Q8 early-stopping, DINOv3 k-NN, final NVMe calibration & restartable queue (integrated at `5d50b02`)**:
  - Classification and DINOv3 k-NN use a meaningful improvement of 0.001 and patience of 15 validations. ViT SupCon uses 0.00743 and 15. Hiera MAE uses 0.00152 and 20. ConvNeXt V2 FG-FCMAE uses 0.00158 and 20. The three loss stages minimize validation loss.
  - `src/dinov3/knn.py` + `src/dinov3/{config,ssl,trainer,cli}.py` + `configs/dinov3.json` + `scripts/run_study.py`: deterministic EMA-teacher weighted k-NN validation (`k=20, temp=0.07`, fixed class-balanced `known_train` reference, common `foreground` `known_validation` view, `unknown_test` rejected, collapse diagnostics separated, equivalent-epoch interval, Gram anchor-refresh grace windows, `ssl/best.pt` → `gram/best.pt` → `linear/*/best.pt` SHA-256 lineage, and `deterministic_bicubic_interpolate_2d` in `dinov3/ssl.py`).
  - `src/experiments/calibration.py` + `scripts/calibrate_batch_sizes.py`: real `--mode final` bucketed NVMe path (frequent + max-area buckets, default `0,2,4,8,12,16` worker sweep, explicit DINOv3 `b=4 vs 16` `koleo_comparison` report).
  - The early_stopping_only mode uses schedule_epochs or schedule_steps without a fixed termination budget. Validation occurs each epoch, or at the configured equivalent-epoch interval for SSL and Gram. The existing finite mode retains its original limits and checkpoint format. Interrupted or failed stages cannot advance on a schedule boundary.
  - `scripts/train_queue.py`: restartable sequential 30-run single-GPU orchestrator (increasing estimated architecture time, atomic `queue_state.json`, skips verified completed runs, resumes interrupted runs, launch strictly gated on `--budget-approval` + `--approval-map` + all verified artifacts). Prioritized `src/` ahead of `scripts/` in all 3 new CLI entry points to prevent `scripts/{osr,convnextv2}.py` shadowing.

### Q8 continuation and checkpoint identity

Cosine schedules hold their final positive LR beyond the horizon. ResNet-50 holds the final 1,024 effective batch and a reference LR floor of 1% before batch scaling. The DINOv3 linear probe has a 1% LR floor. DINOv3 SSL and Gram hold the scaled minimum LR, final weight decay and teacher temperature, with teacher momentum capped at 0.9999. Prototype unfreezing and the configured Gram refreshes retain their original update coordinates and grace windows.

The resolved recipe binds the policy and schedule. Resume checks the saved validation cadence, grace, anchor, patience and checkpoint lineage. The latest durable checkpoint supplies optimizer and scheduler state. Downstream stages and evaluation use the validated best weights. Queue state binds the exact sequence of experiment IDs and approval digest.

### Researcher-approved Q8 configurations (2026-12-29)

Each row applies to all five conditions. Physical batch counts images per forward pass. Accumulation counts micro-batches per optimizer update. The learning rate is the peak for AdamW (effective peak after one `sqrt(32/1024)` scaling for DINOv3 SSL/Gram) and the adaptive reference for SGD.

| Stage | Optimizer | Physical batch | Accumulation | LR |
| --- | --- | ---: | --- | ---: |
| ResNet-50 | Progressive SGD | 32 | 8 → 16 → 32 | 0.1 |
| ViT SupCon | AdamW | 32 | 4 | 0.000125 |
| ViT linear probe | AdamW | 64 | 2 | 0.002 |
| Hiera MAE | AdamW | 64 | 2 | 0.00015 |
| Hiera fine-tuning | AdamW | 64 | 2 | 0.000125 |
| ConvNeXt V2 FG-FCMAE | AdamW | 16 | 8 | 0.00015 |
| ConvNeXt V2 fine-tuning | AdamW | 16 | 8 | 0.000125 |
| SigLIP 2 fine-tuning | AdamW | 16 | 2 | 0.000005 |
| DINOv3 SSL | AdamW | 16 | 2 | 0.0003535533905932738 (`base 0.002`) |
| DINOv3 Gram | AdamW | 16 | 2 | 0.0003535533905932738 (`base 0.002`) |
| DINOv3 linear probe | AdamW | 16 | 1 | 0.001 |

**DINOv3 SSL/Gram rationale and limitations (approved 2026-12-29)**: Adopted physical batch `16`, gradient accumulation `2` (effective batch `32`), shared unscaled base LR `0.002`, and effective peak LR `0.0003535533905932738` (~`0.0003535534`, single `sqrt(32/1024)` scaling before group multipliers and prototype freezing) based on the completed corrected GPU pilot (`q8-dinov3-corrected-v1`, report SHA-256 `8d88fe94...`). Batch `16×2` delivered `43–45%` higher SSL throughput and `16–18%` higher Gram throughput vs `4×8` with comparable/higher k-NN and zero Gram collapse warnings. Base LR `0.002` (`2×`) tied for the highest SSL paired k-NN (`0.8750%`), cleared the endpoint unit-feature-spread warning in both views (`0.002105` / `0.002280` vs `0.001` threshold), and lowered SSL gradient clipping (`37` vs `66/68` at `0.5×`). **Limitations**: short bounded screens do not establish full-run convergence or OSR performance; the Gram pilot depended on the `0.5×` SSL parent checkpoints (`original_0.5x.pt` `3e5eddd...`, `foreground_0.5x.pt` `f9e58e2...`) chosen by the first tied maximum rule rather than `2×` SSL parents; `10/16` SSL intervals emitted collapse warnings, requiring full-run collapse monitoring.

**OSR evaluation memory allowance (provisional 2026-12-29)**: [`configs/osr.json`](../configs/osr.json) sets `resources.memory_mib = 49152` (`48 GiB`, raised from `8192 MiB`) on the `127.65 GiB` host (`101.25 GiB` free at audit) so exact full-dimensional `float64` Ledoit–Wolf Mahalanobis (`12,147–32,553 MiB`) and optional full-SVD PCA (`16,970–45,414 MiB`) pass fail-closed checks across all six architectures without subsampling, dimensionality reduction, or approximate alternatives. Stage signatures, resource approval, Q8 finalization and launch authorization remain separate gates (`launch_authorized=false`).
