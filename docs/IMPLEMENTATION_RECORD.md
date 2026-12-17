CONTROLLED RESEARCH RECORD

# OSR Research Implementation Record

Version 1.11  \|  17 December 2026  \|  Preprocessing specification v1.2, native schema 1.3.0, and recognition/scoring methods

Purpose: authoritative, cumulative implementation instructions for the clean OSR Research repository. The separate test research repository contains exploratory experiments. Recreate the selected method directly; do not rerun model comparisons, threshold sweeps or ablation studies. This document describes adopted decisions only, not future work.

## 01 / Frozen decisions

| Item | Adopted value |
| --- | --- |
| Dataset | ImageNet-1K / ILSVRC2012 CLS-LOC; official train and validation partitions; eligible source images have at least one valid target-class XML box. |
| Unit and label | One distinct validated target box = one independent object sample; label from XML WNID. |
| Segmentation | HQ-SAM 2 Hiera-Large + HQ adapter; box-guided, modal masks. |
| Component filtering (C2) | 1-pixel 8-connectivity; largest in-box component as reference; frozen DINOv2 masked patch features; cosine ≥ 0.300. |
| Boundary policy (D_adapt) | Adaptive 0/1/2 px by filtered foreground area; exact Euclidean dilation, rejected-component guard. User-selected default; overrides archive D0 default. |
| Geometry and storage | Native tight rectangular RGB PNG and packed final mask. Preserve source RGB and source-relative geometry. |
| Data quality | Validate annotations; retain component decisions; flag uncertainty/duplicates; source-level partition integrity; Parquet metadata. |
| Production output | ImageNet-Instance-Foreground master repository; final active foreground layer = C2 + D_adapt. |

### Document control

This is the canonical versioned decision record. Each adopted change replaces the active rule and is recorded with date, version and source. Keep the latest copy in the clean project alongside the pinned configuration and source-code provenance. Do not interpret exploratory options in the validation archive as active settings.

Sections 01–08 specify native-resolution dataset construction and reproducibility. Subsequent sections record adopted recognition implementation decisions.

## 02 / Runtime and dataset ingestion

### Pinned environment and checkpoints

Validation environment: Windows 11; Python 3.12.10; NVIDIA RTX 4000 Ada (20 GB); CUDA 12.8; torch 2.10.0+cu128; timm 1.0.31; numpy 1.26.4; scipy 1.13.1; opencv-python-headless 4.10.0; scikit-image 0.24.0; pandas 2.2.3; pyarrow 17.0.0; Pillow 13.0.0. Seed 42. Use evaluation mode and no gradients. On Windows, import torch before cv2/numpy/pandas as in the archived implementation.

| Checkpoint / model | SHA-256 (verify before use) |
| --- | --- |
| sam2.1_hq_hiera_large.pt<br>898,844,313 bytes | 03b8be4b4f282c3d7365715a033918d9ac67cbc597660ccc274448aa1c8cdb05 |
| vit_giant_patch14_dinov2.safetensors<br>4,545,971,222 bytes | 949077749c7a414f3443a007cf021d085bc11deb0b08959a6e32e170b1e8e359 |

HQ-SAM 2 source: https://github.com/SysCV/sam-hq (sam-hq2 subdirectory). DINOv2 timm identifier: vit_giant_patch14_dinov2.lvd142m. Keep repository revision IDs, actual package lockfile, hardware and decoding details with the clean implementation; the validation archive does not contain the exact upstream commit IDs or weights.

### Source discovery and eligibility

Use authorized ImageNet-1K CLS-LOC images and matching original localization XMLs. Enumerate train and validation, not only the ImageNet-S benchmark subset. Map image label to WNID using official class metadata; validate n + eight digits AND membership of the 1,000-class mapping. Select XML object entries whose &lt;name> equals the source target WNID. Use the box label for the sample. Log absent XML, missing image, invalid WNID, mismatched targets, and invalid individual boxes; retain other valid boxes from the same image.

Decode RGB uint8; check existence, Image.verify(), full decode, positive image/XML dimensions, EXIF orientation and libjpeg warnings. Use one consistent decoded RGB array for masks, embeddings and extraction. Flag corrupt JPEG warnings, reject unreadable images. For EXIF transforms, apply the corresponding geometric transform to annotation coordinates in the same coordinate frame; flag unresolved frame ambiguity rather than guessing.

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

Keep component count, reference fraction = ref area/raw area, min Euclidean distance from each secondary component to C1, bbox overlap and exclusive peer-box intrusion. Distances of 2/3 pixels are proximity information only; no merging. For single-component masks bypass feature inference for the filtering decision and retain C1; record empty similarity/secondary lists.

### C. Non-destructive rule

One annotated instance can contain several visible disconnected regions. The filtered mask may retain several components; preserve relative coordinates and transparency. No generated pixels, hole filling, repositioning, or largest-component-only deletion policy.

## 04 / Semantic component filtering (C2)

### A. DINOv2 input construction

Frozen timm ViT-g/14 (1,136,479,232 parameters; 1,536-dimensional embeddings; 14 px patches; 1 prefix token). Load local checkpoint, eval(), requires_grad_(False). Use CUDA bfloat16 autocast for forward_features; float32 pooling. Batch 32 in validation. For multi-component instances, process each component separately, including C1.

1. Crop original RGB and component Boolean mask to its tight bbox. Normalize float32 RGB/255 by mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]. Set all non-component pixels to exactly 0 in normalized space, excluding all other components.

2. Scale longest crop side to 518; nw=max(1,min(518,round(cw\*scale))), nh likewise. Resize normalized RGB using INTER_AREA for downscale, INTER_CUBIC otherwise. Resize mask as float32 with INTER_AREA for downscale, INTER_NEAREST otherwise. Place both in 518×518 zero canvases at top=(518−nh)//2, left=(518−nw)//2. RGB output CHW float32.

3. Reshape canvas mask to (37,14,37,14); mean over axes (1,3) produces 37×37 foreground patch fractions. If weight sum &lt;1e−6 use per-patch maxima; if still &lt;1e−6 set center patch weight to 1. Flatten in row-major order.

### B. Mask-weighted embedding

~~~
tokens = model.forward_features(x).float()[:, 1:, :]
w = patch_weights.unsqueeze(-1)
f = (tokens*w).sum(dim=1) / w.sum(dim=1).clamp(min=1e-6)
f = torch.nn.functional.normalize(f, dim=-1)
archive = f.cpu().numpy().astype(np.float16)
~~~

For reproducibility match the archived implementation: cast in-memory float16 embeddings back to float32 before similarity. Do not use CLS token pooling for decisions. Use frozen reference and candidate features from identical preprocessing.

### C. Fixed acceptance rule

~~~
v1, vi = archive_ref.astype(np.float32), archive_i.astype(np.float32)
s = dot(v1, vi) / max(1e-12, norm(v1)*norm(vi))
keep = is_reference or (s >= 0.300)
F = logical_OR(all retained component masks)
R = raw & ~F
~~~

No secondary-to-secondary acceptance chaining. Flag scores in [0.260,0.340) and components &lt;25 native pixels for review; these flags alone do not override the threshold. Persist each score, accepted/rejected IDs, reason (ACCEPTED_REFERENCE / ACCEPTED_SIMILARITY / REJECTED_LOW_SIMILARITY), and geometry keyed by component ID. Keep raw masks and embeddings in memory only. Similarity is not an identity probability; reference failures and lookalike peers remain possible.

## 05 / Adaptive dilation and serialization

### A. Active boundary policy: C2 + D_adapt

This user-selected active policy supersedes the fixed D0 default in the validation YAML. Use filtered-mask area A = count_nonzero(F), not raw area, box area, image size, or resized component area.

| Filtered mask area A (native pixels) | Radius r (pixels) |
| --- | --- |
| A &lt; 4,096 | 0 |
| 4,096 ≤ A &lt; 32,768 | 1 |
| A ≥ 32,768 | 2 |

Compute Euclidean distance to the nearest retained foreground pixel in the native image. Guard with R (rejected raw components) so those pixels cannot reappear. Native image bounds only; never clip to XML. No inpainting or separate morphological closing. Keep r=0 exactly unchanged. An empty filtered mask is a rejected/invalid instance, not an invitation to dilate.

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

Validate originals and XML, encode each image, prompt each valid target independently, label native components, choose the reference, apply masked DINOv2 C2 and guarded adaptive dilation, then crop and centre. Record component geometry, decisions, QC, duplicate candidates, class coverage, size strata, exclusions and split membership.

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

For dataset sampling and partitioning, preserve the exact selected sample IDs and split manifests.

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

Seed derivation v1 uses the first four SHA-256 bytes (unsigned big-endian, 0 through 4294967295 for all generators) of compact UTF-8 JSON [42,operation,source_id,instance_id,run_id,epoch,stream], empty strings for absent IDs and null for absent epoch. Initialize global generators with 42. Preserve every confirmed duplicate in master storage and exclude redundant samples from active lists. Report unresolved candidates.

## 07 / Metadata schema and acquisition

[METADATA_SCHEMA.json](../configs/METADATA_SCHEMA.json) active version 1.3.0 defines field order, types and nullability (`preprocessing_version = "1.2"`, `parquet_compression = "zstd"`). Use the 13-field source and 10-field box manifests under `ImageNet-BBox/metadata`. `ImageNet-Instance-Foreground/annotations/metadata.parquet` has 85 fields keyed by `instance_id`. It joins source identity, split and WNID, boxes, extraction measurements, flags, disposition, geometry, provenance, `storage_layout`, `stored_height`, `stored_width` and final output. Under schema 1.3.0 (`storage_layout = "native_tight_rect_v1"`), `stored_height == crop_h` and `stored_width == crop_w`, while the seven nullable square-padding fields (`canvas_size`, `pad_top`, `pad_bottom`, `pad_left`, `pad_right`, `dx`, `dy`) are `null`. Historical schema 1.2.0 (82 fields, centered square with four padding widths and translation offsets) remains supported for reading legacy artifacts. Resolve original paths under `ImageNet-BBox` and final paths under `ImageNet-Instance-Foreground`. Only active split CSVs define membership.

Store `mask_packed` as nullable Arrow binary. Use `mask_height`, `mask_width`, `mask_encoding_version`, `mask_bit_order` and `mask_packed_sha256`. Record `final_image_path` and `final_image_sha256` separately. Preserve source dimensions and crop bounds.

### Acquisition and persistence

The researcher authorizes acquisition of all necessary ImageNet-1K ILSVRC2012 CLS-LOC inputs, including official annotations, devkit, training images and verified validation replacement or repair. Exclude unrelated variants and the full ImageNet database. Respect provider authentication, terms and access restrictions. Inventory original localization XML and official labels before selecting images. Verify trusted checksums, compute local SHA-256, reject unsafe paths and reconcile split counts and identities. Preserve original bytes and archives. Read eligible originals directly from archives where feasible.

Use a standalone single-writer manager outside the dataset trees with an atomic local manifest, durable partial files, bounded exponential retries and verified completed-file reuse. Recheck local chunks on relaunch. Append only on matching HTTP 206 ranges, total size and stable remote validator. Preserve partials on changed identity, ignored ranges, authorization errors or HTTP 416. Refresh expired links privately. Finalize by atomic rename after integrity checks. Allow whole-file fallback only for approved small resources. Require demonstrated recovery before large transfers. Never record credentials or signed URLs in reports or Git.

## 08 / Evidence and version provenance

### Adopted-method evidence (reported validation)

HQ-SAM 2 selected on 2,000-image image-level benchmark (mIoU 0.8299) and 153 visually verified instance references (mIoU 0.8552 vs 0.8458 for SAM 3.1 PVS). C2 threshold 0.300 calibrated on 116 components; held-out 88 components: F1 0.7244, recall 0.9200, precision 0.5974. C2 is not statistically superior to all-component retention, but is conservative relative to largest-only filtering. Final adaptive combination C2 + D_adapt: Tier-1 mIoU 0.857098, Boundary F1 0.886629, failure 3.27%; Tier-2 approximate mIoU gain +0.004030 vs C0+D0. Fixed 2px dilation reduced Tier-1 mIoU; not adopted.

These are archive-reported validation results, not a new inference run. References include watershed-assisted visually verified masks; Tier-2 is approximate; component similarity is weak on lookalike objects and tiny fragments. No claim of perfect extraction, identity verification, dataset novelty, or bit-for-bit reproducibility across hardware.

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
| `dinov3_vits16` | 16 × 16 | 384 | 12 | 6 | 4 | 21,599,616 |

The normalized feature interface returns the final class embedding, row-major patch embeddings, grid dimensions and storage-token embeddings. Token order is CLS, configured storage tokens, then RGB patch tokens. Masked patch embeddings are replaced before attention. Axial RoPE rotates patch queries and keys using separate height and width normalization, patch-center coordinates and base 100. RoPE arithmetic is FP32. Blocks use pre-LayerNorm, GELU, LayerScale and fixed-count residual sample dropping on each branch during training. Standard attention can be selected explicitly in place of PyTorch SDPA with the same scale and softmax. Scratch initialization uses truncated-normal linear weights, normal CLS and storage tokens, fan-in-uniform patch projection and zeroed mask token. The teacher is an exact copy of the full initialized student, including both heads. [Fast ImageNet recipe](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/configs/train/vitl_im1k_lin834.yaml)

SSL takes identically augmented global tensors for the masked student and unmasked teacher and adds local crops for the student. Separate DINO and iBOT MLP heads use a unit-normalized bottleneck and bias-free prototype layer. DINO averages eligible teacher–student image-view pairs, including all local-to-global pairs and excluding the matching global-view diagonal by default. iBOT selects corresponding masked patch rows, balances them independently and gives each masked crop total weight one before dividing by all global crops. Teacher target normalization uses three Sinkhorn iterations in log space in FP32. KoLeo uses the nearest distinct normalized class embedding within each physical global view and sums the per-view penalties. The recipe weights are DINO 1, iBOT 1, KoLeo 0.1. With accumulation, all three objectives retain physical-micro-batch statistics. The no-gradient teacher advances by EMA after each successful student update. [Default SSL recipe](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/configs/ssl_default_config.yaml)

Image augmentation uses bicubic independently sampled global and local crops, horizontal flip, jitter, grayscale, blur, solarization and ImageNet RGB normalization. The configurable crop defaults are 224 and 96 pixels, with scale ranges [0.32, 1.0] and [0.05, 0.32]. For the two alternating global branches, effective blur probabilities are 0 and 0.9 at the pinned revision because its blur helper passes the complement into torchvision's application probability. Local blur probability is 0.5. Only the second global branch applies solarization, with probability 0.2. Optional diagnostics measure native mask mass inside local crop rectangles using the canonical packed mask. They record empty and near-empty counts and leave augmentation draws independent of mask membership. Patch-aligned multi-crop dimensions bypass adaptive dimension bucketing. [Upstream augmentations](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/data/augmentations.py) · [Upstream blur helper](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/data/transforms.py)

The separate Gram stage starts the student and EMA teacher from completed SSL for the same condition, cohort and recipe. Its frozen anchor starts from that teacher backbone and refreshes by an optional scheduled copy of the same run's EMA teacher. An aligned global crop can use higher resolution for the anchor. Its dense feature grid is resized by bicubic interpolation before patch selection. The default uses all patches in each image and the mean squared difference of signed pairwise cosine similarities. The implementation also supports masked or unmasked selection with batch-level similarities. A fixed configurable Gram weight and fresh AdamW state are used for this stage. [Upstream Gram recipe](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/configs/train/dinov3_vit7b16_gram_anchor.yaml)

The two profiles use one approved exposure list and WNID split. Original RGB and stored foreground PNG share instance identities, ordering, initialization and update budgets. Training rows must be official-train, canonically active foreground pairs. Source and original-image digest grouping enforce downstream partition boundaries. All training XML object classes must be known. Original files, PNGs and XML are validated against their canonical identities. This interface records native mask coverage and source repetitions inherent in the supplied list.

Native Windows uses ordinary PyTorch, a guarded CLI and spawn-compatible workers, including zero-worker mode. AdamW, cosine schedules, temperature and learning-rate warmup, layer-wise decay, clipping and prototype-layer LR freeze use successful optimizer-step positions. FP16 uses gradient scaling. BF16 and FP32 are supported explicitly. Atomic checkpoints bind stage, condition, full configuration and class split/cohort digests, and include both networks, both heads, optimizer/scaler, progress, RNG and the Gram teacher when applicable. The seed policy uses the existing SHA-256 derivation with per-sample augmentation and per-epoch order. Exact equality across GPU models, drivers or attention backends is outside the verification.

Downstream training freezes the EMA backbone and fits one linear head of size K from the final normalized class token. Known-validation top-1 selects the head and ties keep the earliest epoch. The shared ViT evaluator supplies raw maximum-logit knownness, known-validation calibration, closed-set accuracy, AUROC, OSCR, TNR at 95% TPR, and per-difficulty results when the shared split supplies those labels. Both conditions can use the same original-image test cohort. Upstream linear benchmarks optionally compare multiple heads and aggregate intermediate-layer features. [Upstream linear evaluation](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/eval/linear.py)

Synthetic verification exercised B/16 and S/16 at standard crop sizes and a rectangular resolution, SDPA and standard attention parity, direct loss-equation comparisons, mask correspondence, finite gradients and EMA. A Windows worker loaded the same deterministic crops as worker-zero mode. A synthetic paired cohort exercised mid-epoch restart, condition-bound checkpoints, Gram refresh, frozen linear heads and common-original evaluation. Same-host CPU restart reproduced the uninterrupted teacher tensors exactly. [Measured verification and runtime](PROJECT_STATUS.md#dinov3-windows-training-and-evaluation-2026-12-10)

## 10 / ConvNeXt V2-Base and FCMAE

Architecture 04 uses `timm==1.0.31` with `convnextv2_base`, `pretrained=False`, four stages of depths `[3, 3, 27, 3]` and widths `[128, 256, 512, 1024]`. Every block has a 7 × 7 depthwise convolution, channel LayerNorm, 4× linear expansion, GELU, GRN, linear projection, configured stochastic depth and a residual. There are 36 blocks and stride-32 spatial reduction. GRN uses the per-sample spatial channel L2 norm, relative normalization by mean channel response plus epsilon, and learnable residual scale and bias initialized to zero. Timm initializes linear and convolution weights with truncated normal standard deviation 0.02 and zero bias. Global average pooling and affine LayerNorm produce 1,024 features. The randomly initialized classification head has K outputs, with 88,717,800 total parameters when K is 1,000. [Woo et al., ConvNeXt V2](https://arxiv.org/abs/2301.00808) · [Official dense architecture](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2.py)

FCMAE uses the authors' dense masked convolution approach in standard PyTorch. A Boolean patch grid with hidden value 1 expands to scales 32 at the input and 8, 4, 2, 1 at encoder stages. The input is zeroed before the stem. Stage downsampling uses nonoverlapping, patch-aligned windows and each result is zeroed at hidden positions. Each block zeroes hidden positions both before and after the depthwise convolution, before computing FP32 GRN statistics, and after residual addition. This excludes hidden activations induced by convolution, LayerNorm, linear biases or residual paths. The spatial encoder parameters use the same timm names and layout as the dense classifier. The sparse PyTorch reference uses MinkowskiEngine with active coordinate storage. This implementation computes dense tensors and has different memory and compute requirements. [Author's dense masking reference](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/TRAINING.md) · [Official sparse encoder](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2_sparse.py)

The final feature map passes through a 1 × 1 projection to 512 channels, substitution of a learned mask token at hidden sites, one standard ConvNeXt V2 block, and a 1 × 1 projection to 3,072 pixel predictions per patch. The decoder and projections use the dense weight initialization above. The mask token uses a normal distribution with standard deviation 0.02. Images use explicit rectangular grids of 32 × 32 patches. Independent normal-noise ranks retain `int(eligible_patches * (1 - mask_ratio))` visible patches. At 224 × 224 without letterboxing, 19 of 49 are visible and 30 are hidden. The shared default mask ratio is 0.60. Paired seeds derive from master seed 42, the source and instance IDs and the epoch for training. Validation omits the epoch to fix the draw. [Official FCMAE model](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/fcmae.py) · [Official pretraining configuration](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/main_pretrain.py)

Targets default to per-patch normalized ImageNet-standardized RGB using the sample variance and epsilon `1e-6`. The standard baseline averages per-patch MSE over hidden, valid patches, with FP32 target statistics and loss reductions. Letterboxing uses the shared aspect-preserving transform. The optional bucket list is assigned by nearest observed log aspect ratio. New letterbox pixels have a separate validity map. Fully artificial patches are excluded from mask ranking and loss, partial patches use only valid pixels for statistics and MSE, and at least one eligible patch stays visible in a padded grid with multiple candidates. Existing black pixels in the stored dataset canvas count as image content. Both conditions use the same validity rule, loss and random mask procedure. The standard baseline reduces by scored patches across accumulated microbatches. Section 10.1 defines the primary objective.

The two profiles share a content-addressed cohort, class mapping and recipe. `CNX-E01` trains both stages on original images and `CNX-E02` trains both on stored foreground images. Training is restricted to original official-train, known training assignments with canonical active membership. The shared reader confirms source and digest grouping, image and annotation hashes, and that all annotated training objects belong to the known set. Mixed known and non-known training sources are rejected for both profiles. Bucket assignment uses observed image dimensions and a fixed configured list. ImageNet normalization constants are fixed. The data reader allows multiple instance exposures per source when the supplied cohort includes them. Foreground construction uses externally trained HQ-SAM 2 and DINOv2 under the frozen preprocessing specification. The recognition model itself initializes at random. Using an external ImageNet recognition checkpoint would constitute a distinct transfer protocol.

Fine-tuning transfers every spatial tensor from the completed FCMAE checkpoint and checks keys, shape, dtype and exact values. Decoder components are discarded and the newly initialized post-pool normalization and K-way head are retained. AdamW updates all layers using cross-entropy. Both stages support warmup, cosine decay, optional gradient clipping, mixed precision and accumulation. The shared image policy uses bicubic letterboxing with deterministic horizontal flips during training. The upstream fine-tuning entry point also exposes erasing, Mixup and CutMix. The paired project recipe omits them and uses plain cross-entropy, a constant configured weight decay within each stage, and a single learning-rate schedule for all trainable layers. The classifier uses the timm default head initialization scale of 1. [Official fine-tuning configuration](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/main_finetune.py)

Each stage uses two rotating atomic checkpoint slots and an atomically published SHA-256 pointer. Checkpoints record model, optimizer, scheduler, scaler, RNG and sampler state, successful update and epoch counters, resolved recipe, Git and runtime versions, and class and cohort identifiers. The per-epoch order and per-instance draws are deterministic. The fine-tuning identity records the pretraining checkpoint digest. Same-host CPU restart at a saved mid-epoch optimizer update reproduced model tensors exactly in both stages. Raw classifier logits use shared validation-calibrated MLS. Feature export before fine-tuning uses unmasked encoder maps, spatial means and non-affine LayerNorm with epsilon `1e-6`. Fine-tuned features come from the trained pooling and affine normalization. Reconstruction reporting averages squared errors by valid pixel counts and uses stored, aligned masks where available.

The pinned official revision is `2553895753323c6fe0b2bf390683f5ea358a42b9`. The upstream repository licenses code under MIT and released ImageNet model weights under CC BY-NC 4.0. The project uses timm and local PyTorch integration without vendored Meta source or released weights. The Windows verification environment used Python 3.12.10, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128 and timm 1.0.31. The synthetic checks covered Base construction, patch and prediction shapes, independent masks, GRN reductions, constant black targets, masked-only loss, gradients, strict transfer, exact leakage invariance and the shared OSR and checkpoint interfaces. [Pinned license](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/LICENSE) · [Windows commands](models/CONVNEXTV2.md)

### 10.1 / Architecture audit and foreground-aware reconstruction

The original classifier and decoder pass the revised audit in timm 1.0.31. The stem is a 4 × 4 convolution at stride 4 followed by channel LayerNorm. Three transitions use channel LayerNorm and 2 × 2 stride-2 convolutions. At 224 × 224 the four maps have shapes `[B,128,56,56]`, `[B,256,28,28]`, `[B,512,14,14]` and `[B,1024,7,7]`. Tests verify depthwise groups, expansion and projection widths, GELU, zero-initialized GRN, stochastic-depth configuration, residuals, global mean and affine normalization. The classifier produces `[B,1024]` features, `[B,K]` logits and `[B]` MLS on square and rectangular inputs. The dense masked encoder excludes hidden activations from convolution and GRN at every scale. The one-block 512-channel decoder produces 3,072 predictions per patch. Hidden input perturbations preserve encoder outputs and predictions under fixed masks. The implementation retains dense initialization and rectangular, padding-aware masks as adaptations of the reference. [Paper](https://arxiv.org/html/2301.00808) · [Dense architecture](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2.py) · [Sparse encoder](https://github.com/facebookresearch/ConvNeXt-V2/blob/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2_sparse.py)

FG-FCMAE is the local reconstruction objective. For spatial pixel `i`, use random-hidden flag `m_i`, valid-region flag `v_i`, target-instance membership `f_i` and configured background weight `b`. The error is mean squared error across the three RGB channels. Define `w_i = m_i × v_i × (f_i + b × (1 - f_i))`. The objective is `sum(w_i × error_i) / sum(w_i)`. Both primary profiles use `b = 0`. The original-image input retains visible background context and the foreground input uses the stored foreground PNG. Segmentation and target statistics are used exclusively in loss and diagnostics. Patch selection and its deterministic seeds remain independent of segmentation.

With foreground target normalization, every valid foreground RGB scalar in a patch contributes to its FP32 mean and sample variance. For selected elements, `mean = sum(x) / count`, `variance = sum((x - mean)^2) / max(count - 1, 1)`, and `target = (x - mean) / sqrt(variance + 1e-6)`. Empty sets have no target contribution. With positive background weight, valid background scalars use the same calculation over their own set in the patch, including background-only patches. `valid` normalization uses all valid RGB elements in the patch. `standard_fcmae` retains equal weighting of scored patches when valid pixel counts differ between patches.

Packed masks are read from the canonical Parquet. An instance-to-row-group/offset index supports lazy reads with worker-local handles. The cache holds at most one projected group of up to 32 MiB per process, with 32-row streaming for large groups. The preflight iterates packed records in bounded batches and checks bytes, hash, count and geometry for both image frames. The original target mask maps to EXIF-transposed source coordinates using canonical crop and padding offsets. The foreground PNG uses the centered instance mask. Binary masks use nearest-neighbor interpolation and the same aspect fit, offsets and flip as RGB. New letterbox padding has a separate validity mask. Stored PNG borders remain image content with foreground membership zero. Invalid masks produce an instance/source audit and block training pending correction to the shared reviewed cohort.

Each effective group counts scored foreground pixels and weighted background pixels before backward. Each micro-batch divides its numerator by that common denominator. Zero-contribution micro-batches leave the gradient unchanged. An empty effective group fails with its IDs and coverage before any optimizer or learning-rate scheduler update. Validation aggregates numerator and denominator across its fixed masks. Diagnostics record effective weight, mask coverage, target-space error and separate RGB error derived from ground-truth patch statistics. The primary zero-weight background is excluded from the RGB and target-space metrics.

Explicit objectives use checkpoint format `osr-convnextv2-v2`. The full recipe contributes to both checkpoint identity and the paired-run hash. The legacy recipe shape retains its exact config hash and v1 checkpoint format with the standard objective. CPU synthetic verification reproduced both stages after restart, exercised both primary input profiles, and confirmed legacy standard training without packed masks. It matched accumulated updates to a combined reference and verified exact direct-gradient zeros outside the scored selection. [PowerShell commands](models/CONVNEXTV2.md) · [Measured verification](PROJECT_STATUS.md#foreground-aware-fcmae-and-architecture-04-audit-2026-12-11)

## 11 / Standard ResNet-50 V1.5

Architecture 05 uses `torchvision==0.25.0+cu128` and `resnet50(weights=None, num_classes=K)` with standard convolutional Kaiming initialization. The stem is 7 × 7 stride 2, BatchNorm, ReLU and max pooling. The four bottleneck stages contain `[3, 4, 6, 3]` blocks with widths `[256, 512, 1024, 2048]`. V1.5 places each stage's bottleneck downsampling stride in the 3 × 3 convolution. At 224 × 224 the stage grids are 56 × 56, 28 × 28, 14 × 14 and 7 × 7. Adaptive average pooling exposes an unnormalized `[B, 2048]` embedding. A linear classifier maps it to `[B, K]` raw logits. The parameter count is `23,508,032 + 2,049K`, with 25,557,032 parameters at K = 1,000. All layers are trainable. The wrapper exposes optional pooled or spatial stage outputs and the last `layer4` block for gradient-based attribution. [TorchVision specification](https://docs.pytorch.org/vision/stable/models/resnet.html) · [Original ResNet paper](https://arxiv.org/abs/1512.03385) · [Model implementation](../src/models/resnet50.py)

The legacy original and foreground profiles use the shared canonical paired exposure list, split and class mapping. Paired seeds initialize all parameters and buffers identically and bind the SHA-256 fingerprint across the two runs. Source-identity and digest checks enforce partition integrity. The reader checks annotated training-object labels and rejects conflicting selected labels for repeated originals. Each profile uses the same aspect-preserving letterbox, fixed RGB normalization and seeded horizontal flip. A reference square size of 224 × 224 is configured. Optional homogeneous rectangular batches use the existing nearest-aspect bucket assignment. The recognition wrapper consumes the stored foreground images from the frozen preprocessing pipeline.

The supervised objective is plain known-class cross-entropy. The reference configuration uses 90 epochs, SGD momentum 0.9, weight decay 0.0001, five warmup epochs and cosine decay with a reference learning rate of 0.1 at effective batch size 256. Optional linear scaling uses effective batch size on one device. Warmup and cosine advance on successful optimizer updates. The effective update groups contain the same number of exposures in each profile. BatchNorm calculates statistics in the physical batches, whose sizes are logged. The shared known-validation top-1 selects the earliest checkpoint in a tie. Epoch-boundary resume restores parameters, buffers, optimizer, scheduler, scaler, RNG and progress from verified rotating checkpoints. [Recipe](../configs/resnet50.json) · [Training implementation](../src/resnet50/trainer.py)

Cross-evaluation uses MLS and negative energy from a single logits pass per partition. Threshold calibration uses known validation in the training image condition at 95% known acceptance. Test-swept AUROC, OSCR and TNR at 95% known TPR are reported separately. Parquet exports carry checkpoint and manifest digests, class and cohort identities, preprocessing, partition, seed, raw logits and pooled embeddings. Synthetic checks exercised the square and rectangular paths, raw logits parity, intermediate shapes, gradient-based attribution compatibility, SGD, paired initialization, BatchNorm restore, all four cross-evaluations and known-training export. [PowerShell commands](models/RESNET50.md) · [Measured verification](PROJECT_STATUS.md#standard-resnet-50-v15-2026-12-10)

## 12 / Standard ViT-B/16 architecture and initialization

Instantiate timm 1.0.31 `vit_base_patch16_224` with `pretrained=False` and one output per approved known class. The fixed reference grid accepts RGB 224 × 224 and projects 16 × 16 patches in row-major order. The standard model prepends one trainable CLS token, adds learned absolute positions once, applies 12 encoder blocks at width 768 with 12 attention heads and a GELU MLP at width 3,072, and uses final layer normalization and the CLS representation for classification.

Train all parameters end to end with hard-label multiclass cross-entropy on logits from one ordinary forward pass per micro-batch. Use the exact same randomly initialized state file and SHA-256 for the original and foreground conditions within each trial. Derive initialization from master seed 42 and the trial identifier using seed derivation v1. The paired initialization and representative updates across the encoder were verified with generated RGB inputs. The [approved plan](EXPERIMENT_PLAN.md) defines the experimental conditions. The [verification report](STANDARD_VIT_VERIFICATION_REPORT.md) contains the measured architecture evidence.

Use Maximum Logit Score as the primary knownness score. Secondary MSP and energy knownness use the same checkpoints and logits. Calibration fits on known validation images of the checkpoint's training condition and transfers the threshold to either input condition. Checkpoint selection uses known validation top-1 under the shared selection protocol. Both conditions restore the same verified initial tensors, share paired sampler and flip RNG streams and checkpoint at epoch boundaries. The read-only feature adapter returns the final normalized CLS vector immediately before the head. See the [verification report](STANDARD_VIT_VERIFICATION_REPORT.md) for measured software checks.

## 13 / SigLIP 2 Base/16 recognition

Use `google/siglip2-base-patch16-224` revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`. Its 1,500,800,904-byte safetensors file has SHA-256 `612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b`. The pinned adapter uses Transformers 4.57.6, Hugging Face Hub 0.36.0, Tokenizers 0.22.2 and the base PyTorch requirements. Hugging Face exposes this fixed-grid SigLIP 2 checkpoint as `SiglipModel`. Vision and text each have 12 layers, 12 heads, width 768 and MLP width 3,072. Vision embeds 16 × 16 RGB patches and adds a learned 196 × 768 absolute position table. Post-encoder normalization and native multi-head attention pooling produce 768 visual features. The text tower has 256,000 vocabulary entries and 64 positions. It projects the last pooled position to 768 features. [Checkpoint and configuration](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2) · [Pinned Transformers implementation](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/siglip/modeling_siglip.py)

The pretrained model has 375,187,970 parameters. Training updates 92,884,226 parameters, including all vision and pooling weights and the two learned scalars. The 282,303,744 text parameters are frozen and only used to build the cache. Image steps use the cached bank as a nonpersistent, detached buffer. Image-text logits use unit L2 visual and text vectors, FP32 dot products, one exponential of the learned log scale, and the learned shared bias. The pretrained scalar values are 4.724453449 for the log scale and −16.771724701 for bias. Nonfinite logits and nonpositive or nonfinite scales fail explicitly. The supervised objective reduces stable, unweighted binary cross-entropy over all B × K image-class pairs. Each image matches the text for its own label, including when other images repeat that label. Separate mean positive and negative pair losses are reported. [SigLIP](https://arxiv.org/abs/2303.15343) · [SigLIP 2](https://arxiv.org/abs/2502.14786) · [Google Big Vision](https://github.com/google-research/big_vision)

Use the reviewed known-class index order and canonical WNID mapping. Generate the single template `A photo of a {class_name}.` and retain both its displayed form and lowercased tokenizer input. The first official synset synonym is used except for the WNID-specific disambiguations derived from the devkit glosses. The native Gemma tokenizer right-pads to 64, appends EOS and supplies token IDs to the native text tower. Text encoding runs in FP32 CPU inference with one thread. The atomically published cache binds the exact weights, tokenizer and software versions, split digest, class names and indices, template, text dimensions, normalization and vector digest. Both fine-tuning conditions and the pretrained reference share this cache.

Recognition resizes each input once using aspect-preserving bilinear fit with black letterbox padding to 224 × 224. The loader converts EXIF-oriented RGB bytes to [0,1] by division by 255 and applies mean and standard deviation 0.5 per channel. The visual wrapper accepts only the reference square grid. The shared canonical paired cohort preserves source IDs, hashes, split memberships and matched instance exposures. Train and evaluation views use the same normalization. The training view allows the shared seeded horizontal flip.

Both profiles share the AdamW recipe, successful-update warmup and cosine schedule, and effective batch size. Checkpoint selection takes the earliest best top-1 epoch on the configured known validation view. Rotating epoch checkpoints restore vision, scale, bias, optimizer, scheduler, scaler and RNG state. They bind code, recipe, initialization, dataset, text cache and progress. The shared classifier adapter exposes the pooled visual representation. Feature export also supports its unit-normalized alignment representation.

Knownness increases with MLS, MSP, negative energy, maximum image-text cosine, maximum sigmoid and MCM. MCM takes the largest softmax value over raw cosines divided by its temperature once. Per-checkpoint scoring thresholds use known validation at 95% acceptance and transfer unchanged to the two held-out views. Optional visual-centroid cosine fits unit-normalized visual centroids on known training images. No text bank is involved in that fit. The optional retrieval gallery uses known training visual features. Existing native-mask inference perturbations yield pooled visual stability, classification consistency and MLS changes. Maximizing cosine, logits and sigmoid gives equivalent rankings for a fixed positive scale and shared bias up to numerical ties. [MCM scoring formulation](https://arxiv.org/html/2211.13445#S3) · [PowerShell commands and limitations](models/SIGLIP2.md)

## 14 / Post-training scoring

Use one frozen classifier per approved recognition checkpoint. The eight approved knownness rules are maximum raw logit, negative energy, maximum class-conditional diagonal Gaussian log-density, negative minimum shared within-class Ledoit–Wolf Mahalanobis squared distance, maximum class-conditional diagonal GMM log-density, COSTARR, negative minimum squared Euclidean centroid distance and maximum unit cosine centroid similarity. The [scoring runbook](models/OSR_SCORING.md) defines the numerical implementations. The primary pooled-feature reference uses native representations and float64 fitting. PCA is disabled in the reference. Diagonal GMM uses training-only BIC with candidate counts 1, 2, 4 and 8. Statistical class scores use equal class treatment.

Use the checkpoint's training view for fitting and independent known-validation calibration. The pretrained SigLIP 2 reference uses the approved reference view and COSTARR's effective linear layer consists of the normalized visual input, the scaled ordered normalized text weights and the learned bias. Compute COSTARR class prototypes and extrema from correctly classified known-training inputs, and require feature-to-logit verification. The detector score favors known classes, and the unchanged classifier prediction supplies the primary class prediction.

Accept scores at or above the highest known-validation threshold attaining at least 95% empirical acceptance. Reuse that threshold and fitted detector for both held-out views. Fit, calibration and test partitions remain distinct. Compare the paired original-trained and foreground-trained runs within the same test condition. See the existing [experiment plan](EXPERIMENT_PLAN.md) for E1–E5.


## 15 / Dynamic ResNet-50 preprocessing

Use ImageNet mean [0.485, 0.456, 0.406] and standard deviation [0.229, 0.224, 0.225] after RGB compositing and conversion to float32 in [0, 1]. Fit E2–E5 uniformly with scale `min(H/h,W/w)`, integer round-to-even and half residual padding rounded down on the leading side. Use area downsampling, bilinear upsampling and exact copies for equal dimensions. Use premultiplied mask coverage and the existing adaptive mask threshold. Preserve the foreground, content and external padding masks.

Training shares flip probability 0.5, ColorJitter probability 0.5 with brightness, contrast and saturation 0.2 and hue 0.05, and grayscale probability 0.1 with RGB output. Seed each draw from master seed 42, versioned source/instance and repeat identifiers and epoch. For E3–E5 compute contrast statistics from currently transformed foreground pixels and apply the same operation order and parameters. Recompose E4's black and E5's noise only after photometry. External padding never contributes to jitter statistics. Primary evaluation uses deterministic full photographs and separately identified annotation-guided foregrounds.

E5 uses one lossless atlas per canonical WNID from the versioned coordinate-tile generator. Sample binary 0/255 at equal probability with identical RGB channels. Atlas axes use the maximum frozen bucket dimensions. For an axis of length n, indices represent coordinates starting at `-(n // 2)`. Read the matching center coordinates without interpolation. Bind the bank digest, file and RGB hashes, shape, generator configuration and WNID seed. Only an approved known training WNID selects its class atlas in the primary pipeline.

The common ResNet-50 bank uses direct padding optimization and observable shape routing. Begin at area 224 × 224, alignment 32 and 5% area tolerance. Shape-homogeneous physical batches preserve matched instance exposures, with paired epochs and an equal optimizer-update budget. Protect singleton physical batches using existing BatchNorm running statistics and maintain standard V1.5 adaptive pooling and native 2,048-dimensional features. [Experiment conditions and gates](EXPERIMENT_PLAN.md)
