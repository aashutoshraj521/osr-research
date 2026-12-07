CONTROLLED RESEARCH RECORD

# OSR Research Implementation Record

Version 1.1  \|  7 December 2026  \|  Adopted preprocessing specification

Purpose: authoritative, cumulative implementation instructions for the clean OSR Research repository. The separate test research repository contains exploratory experiments. Recreate the selected method directly; do not rerun model comparisons, threshold sweeps or ablation studies. This document describes adopted decisions only, not future work.

## 01 / Frozen decisions

| Item | Adopted value |
| --- | --- |
| Dataset | ImageNet-1K / ILSVRC2012 CLS-LOC; official train and validation partitions; eligible source images have at least one valid target-class XML box. |
| Unit and label | One distinct validated target box = one independent object sample; label from XML WNID. |
| Segmentation | HQ-SAM 2 Hiera-Large + HQ adapter; box-guided, modal masks. |
| Component filtering (C2) | 1-pixel 8-connectivity; largest in-box component as reference; frozen DINOv2 masked patch features; cosine ≥ 0.300. |
| Boundary policy (D_adapt) | Adaptive 0/1/2 px by filtered foreground area; exact Euclidean dilation, rejected-component guard. User-selected default; overrides archive D0 default. |
| Geometry and storage | Native-resolution full masks; tight RGBA crops; original retained RGB; no reconstruction or independent component movement. |
| Data quality | Validate annotations; preserve raw layers; flag uncertainty/duplicates; source-level partition integrity; Parquet metadata. |
| Production output | ImageNet-Instance-Foreground master repository; final active foreground layer = C2 + D_adapt. |

### Document control

This is the canonical versioned decision record. Each adopted change replaces the active rule and is recorded with date, version and source. Keep the latest copy in the clean project alongside the pinned configuration and source-code provenance. Do not interpret exploratory options in the validation archive as active settings.

Scope ends at native-resolution foreground dataset construction. The reproducibility policy also governs training.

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

Threshold the returned API mask exactly as above (not the low-resolution logits). The archived YAML calls this a logit threshold, but the actual inference script thresholds the API mask. Assert shape (H,W); save raw as uint8 PNG with values {0,1}. Store float(scores squeezed) as predicted IoU. Stability = count(low_res > 1) / count(low_res > −1), or 0 if denominator is zero. Reject empty masks, retain audit records and null foreground paths.

### B. Connected component analysis

Use cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8). Exclude label 0 (background). Neighbors are the eight immediately surrounding pixels; no dilation, closing, gap filling or larger connectivity radius beforehand. For each foreground label record total area, in-box area, tight half-open xyxy, centroid and native position.

Select C1 by max(in-box pixel count, total pixel count), lexicographic; if no component intersects the target box, choose largest global area and flag. Global-largest audit uses max(total area, in-box area). Resolve exact ties by original OpenCV label order (first). Preserve the entire selected component even outside the XML box. Rank remaining components by descending total area then descending in-box area; preserve label order on ties. IDs use &lt;instance_id>__comp_&lt;rank:03d>, C1 rank 001.

Keep component count, reference fraction = ref area/raw area, min Euclidean distance from each secondary component to C1, bbox overlap and exclusive peer-box intrusion. Distances of 2/3 pixels are proximity information only; no merging. For single-component masks bypass feature inference for the filtering decision and retain C1; record empty similarity/secondary lists and nullable embedding path as specified.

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

For reproducibility match the archived implementation: cast stored float16 embeddings back to float32 before similarity. Do not use CLS token pooling for decisions. Use frozen reference and candidate features from identical preprocessing.

### C. Fixed acceptance rule

~~~
v1, vi = archive_ref.astype(np.float32), archive_i.astype(np.float32)
s = dot(v1, vi) / max(1e-12, norm(v1)*norm(vi))
keep = is_reference or (s >= 0.300)
F = logical_OR(all retained component masks)
R = raw & ~F
~~~

No secondary-to-secondary acceptance chaining. Flag scores in [0.260,0.340) and components &lt;25 native pixels for review; these flags alone do not override the threshold. Persist each score, accepted/rejected IDs, reason (ACCEPTED_REFERENCE / ACCEPTED_SIMILARITY / REJECTED_LOW_SIMILARITY), geometry and float16 embedding keyed by component ID. Retain raw mask even if a component is rejected. Similarity is not an identity probability; reference failures and lookalike peers remain possible.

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

### B. Three permanent mask and foreground layers

For each M in raw, component_filtered (F), boundary_expanded (E), store full native (H,W) single-channel uint8 PNG exactly {0,1}. Generate an independent tight RGBA crop for each layer from the same original RGB. Retained pixels get original RGB and alpha 255, all other pixels RGB=0 and alpha=0. Tight crop uses min/max foreground coordinates with exclusive upper bounds (max+1). Store final crop coordinates in main metadata; record layer crop coordinates in layer manifest or recover from corresponding full mask.

~~~
rgba = np.zeros((H, W, 4), dtype=np.uint8)
rgba[M, :3] = rgb[M]
rgba[M, 3] = 255
y, x = np.where(M)
crop = rgba[y.min():y.max()+1, x.min():x.max()+1]
~~~

Use lossless PNG via Pillow RGBA or explicit RGBA→BGRA conversion for OpenCV. Verify exact retained RGB after reload, transparent zero background, mask/crop alignment and native aspect ratio. Do not permanently resize or change foreground colors. For empty masks store binary mask, null crop and foreground paths; retain rejection log. Use the expanded layer to construct the centred image.

## 06 / Quality control and dataset architecture

### Mandatory quality-control flags

Flag rather than discard on low predicted IoU &lt;0.70; near tie secondary/reference area ≥0.80; reference fraction &lt;0.50; reference overlap in own box/ref area &lt;0.50; zero in-box area; reference differs from global largest; exclusive peer-box intrusion/ref area ≥0.25; decoder corruption warning. Flag possible truncation (XML truncated or final mask touches image edge), possible occlusion (peer overlap ≥0.05 or verified disconnected parts). The archive also uses peer ground-truth capture; unavailable without reference GT in full ImageNet, so mark unavailable, not zero. Do not require ImageNet-S to construct the repository.

For within-image duplicate candidates, flag box IoU ≥0.50, box containment (intersection/min area) ≥0.90, or mask IoU ≥0.70. Inspect label, mask and geometry before deciding distinctness; retain valid boxes in master, record confirmed duplicates and omit redundant copies from distinct-sample manifest. No blanket overlap suppression. Store SHA-256 of source file bytes and 64-bit dHash; flag exact matches or Hamming distance ≤4. Preserve original train/val labels and group all instances of each source. For a confirmed duplicate cluster crossing official splits, quarantine from active split lists pending explicit disposition; never silently move official samples. This conservative conflict policy is a recorded implementation choice, not a benchmark result.

### Repository layout and outputs

~~~
ImageNet-Instance-Foreground/
  annotations/metadata.parquet, class_mapping.json, source_manifest.csv
  masks/{raw,component_filtered,boundary_expanded}/<wnid>/<instance_id>.png
  foregrounds/{raw,component_filtered,boundary_expanded}/<wnid>/<instance_id>.png
  components/metadata/, embeddings/
  quality_control/flagged_instances.csv, rejected_components.csv,
                  duplicate_candidates.csv, rejected_annotations.csv
  splits/train.csv, validation.csv
  reports/, scripts/, config.yaml, README.md, DATASET_CARD.md
~~~

Metadata is 60-field schema v1.0.0 (next pages), Apache Parquet with Snappy compression. Store component geometry/decisions in Parquet or CSV shards and normalized float16 1536-D embeddings in compressed NPZ/Parquet, keyed by component ID. Use deterministic identifiers, relative paths, checksum provenance and atomic/resumable commits; do not mark an instance complete until all required artifacts and metadata are valid. Report source/instance counts, class distribution across all 1,000 classes, exclusions, flags, duplicate candidates and size strata.

### Execution sequence and constraints

Ingest → validate XML → encode image → prompt each box → raw mask → 8-connected labels → reference → masked DINOv2 → C2 → adaptive guarded EDT → three RGB/alpha crops → quality logs → metadata and split manifests. Use the accepted settings without repeating research benchmarks. Routine production integrity assertions are required; they are not model-selection experiments.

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

### Centred square image construction

Let:

- `h`: Height of the tight foreground crop.
- `w`: Width of the tight foreground crop.
- `S = max(h, w)`: Square canvas size.

Calculate:

```python
top = (S - h) // 2
bottom = S - h - top

left = (S - w) // 2
right = S - w - left
```

Create a square black RGB canvas with shape `(S, S, 3)`.

Place the entire foreground crop at coordinates `(left, top)`.

Apply the identical translation and padding to its cropped binary mask.

Reference implementation:

```python
import numpy as np

mask = final_mask.astype(bool)

if not mask.any():
    raise ValueError("Empty final foreground mask")

ys, xs = np.where(mask)

y1, y2 = ys.min(), ys.max() + 1
x1, x2 = xs.min(), xs.max() + 1

crop_rgb = rgb[y1:y2, x1:x2].copy()
crop_mask = mask[y1:y2, x1:x2]

crop_rgb[~crop_mask] = 0

h, w = crop_mask.shape
S = max(h, w)

top = (S - h) // 2
left = (S - w) // 2

final_rgb = np.zeros((S, S, 3), dtype=np.uint8)
centred_mask = np.zeros((S, S), dtype=np.uint8)

final_rgb[top:top+h, left:left+w] = crop_rgb

centred_mask[top:top+h, left:left+w] = (
    crop_mask.astype(np.uint8)
)
```

### Centring requirements

- Vertically elongated foregrounds touch the top and bottom boundaries of the square.
- Horizontally elongated foregrounds touch the left and right boundaries.
- Equal-width and equal-height crops require no padding.
- Odd padding differences must be resolved deterministically using floor division for top and left, with the remaining pixel allocated to bottom or right.
- Centre the tight foreground bounding rectangle, not the foreground centre of mass.
- Move all retained components together.
- Do not interpolate, upscale or downscale at this stage.
- Do not introduce additional margins.
- Preserve the original source-relative mask and crop coordinates.
- Preserve genuinely black foreground pixels.
- Never infer mask membership from nonzero RGB values.

### Final image serialization

Save the final centred image as a lossless, three-channel RGB PNG.

Save the corresponding centred binary mask separately.

The centred mask must have exactly the same spatial dimensions as the final RGB image.

The transparent native-resolution foreground remains permanently available in the master repository.

Do not apply permanent normalization, colour enhancement, sharpening, blurring, histogram equalization or data augmentation.

### ImageNet-Instance-Foreground

```text
ImageNet-Instance-Foreground/
├── images/
│   ├── train/<wnid>/<instance_id>.png
│   └── validation/<wnid>/<instance_id>.png
├── masks/
│   ├── raw/
│   ├── component_filtered/
│   ├── boundary_expanded/
│   └── centred/
├── foregrounds/
│   ├── raw/
│   ├── component_filtered/
│   └── boundary_expanded/
├── components/
│   ├── metadata/
│   └── embeddings/
├── annotations/
│   ├── metadata.parquet
│   ├── final_image_manifest.parquet
│   ├── class_mapping.json
│   └── source_manifest.csv
├── quality_control/
├── splits/
│   ├── train.csv
│   └── validation.csv
├── reports/
├── config.yaml
├── README.md
└── DATASET_CARD.md
```

The `images/` directory contains the final centred, square, black-background RGB images.

The `foregrounds/` directory contains native-resolution transparent master foreground crops.

Preserve the previously approved 60-field metadata schema.

Extend the separate final-image manifest with:

- Instance ID.
- Source image ID and split.
- WordNet ID.
- Original crop coordinates.
- Original crop width and height.
- Square canvas size.
- Top, bottom, left and right padding.
- Foreground translation coordinates.
- Final image path.
- Centred mask path.
- Foreground pixel count.
- Black background pixel count.
- Final image SHA-256.
- Centred mask SHA-256.
- Quality-control disposition.
- Preprocessing configuration version.

Use deterministic identifiers and relative paths.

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

## 07 / Metadata schema (1 of 3)

Schema v1.0.0 • primary table annotations/metadata.parquet • PK instance_id. “Y” means nullable. All other fields are required and non-null. Types and field order follow METADATA_SCHEMA.json from the validation archive.

| Field | Type / nullable | Meaning |
| --- | --- | --- |
| instance_id | string | Deterministic unique sample identifier (&lt;source_image_id>__box_&lt;zero_padded_index>). |
| source_image_id | string | Source image stem (e.g., n01440764_10026 or ILSVRC2012_val_00018088). |
| source_split | string | Official ImageNet-1K partition preserved strictly per source_image_id. Allowed: train, validation. |
| source_image_sha256 | string | SHA-256 hash of decoded/raw source image bytes for exact-duplicate auditing. |
| source_image_dhash | string | 64-bit difference perceptual hash (dHash) for near-duplicate source image detection. |
| wnid | string | WordNet synset ID assigned from the bounding-box XML &lt;name> tag. |
| class_id | int32 | Integer class index mapped via annotations/class_mapping.json. |
| class_name | string | Human-readable ImageNet WordNet class label. |
| box_idx | int32 | Zero-based bounding-box index within the source XML annotation. |
| num_target_boxes_in_image | int32 | Total valid target-class bounding boxes in the source image. |
| original_bbox_xyxy | list&lt;int32> | Raw PASCAL VOC XML bounding box [xmin, ymin, xmax, ymax] prior to dimension scaling/clamping. |
| corrected_bbox_xyxy | list&lt;int32> | Validated and dimension-rescaled bounding box [x1, y1, x2, y2] in native image pixel coordinates (x2>x1, y2>y1). |
| bbox_dim_corrected | bool | True if XML size metadata differed from decoded image dimensions and required proportional rescaling. |
| exif_orientation_corrected | bool | True if JPEG EXIF Orientation tag != 1 required ImageOps.exif_transpose prior to box projection. |
| orig_width | int32 | Native source image width in pixels. |
| orig_height | int32 | Native source image height in pixels. |
| crop_bbox_xyxy | list&lt;int32> / Y | Tight foreground crop coordinates [cx1, cy1, cx2, cy2] of the final expanded mask relative to source image dimensions (null when expanded_mask_area_px == 0). |
| crop_width | int32 / Y | Width (cx2 - cx1) of the saved lossless RGBA foreground PNG at native resolution (null when mask is empty). |
| crop_height | int32 / Y | Height (cy2 - cy1) of the saved lossless RGBA foreground PNG at native resolution (null when mask is empty). |
| raw_mask_area_px | int64 | Foreground pixel count in the unfiltered HQ-SAM 2 binary mask. |

## 07 / Metadata schema (2 of 3)

Schema v1.0.0 • primary table annotations/metadata.parquet • PK instance_id. “Y” means nullable. All other fields are required and non-null. Types and field order follow METADATA_SCHEMA.json from the validation archive.

| Field | Type / nullable | Meaning |
| --- | --- | --- |
| component_filtered_mask_area_px | int64 | Foreground pixel count after connected-component filtering (before boundary expansion). |
| expanded_mask_area_px | int64 | Foreground pixel count in the final boundary-expanded mask (with rejected component exclusion). |
| hq_sam2_pred_iou | float32 | Native predicted IoU confidence score from HQ-SAM 2 API. |
| hq_sam2_stability_score | float32 | Low-resolution logit stability score (area(logits>1) / area(logits>-1)). |
| connectivity_convention | string | Connectivity convention applied to raw undilated mask. Allowed: 1px_8_connected. |
| connected_component_count | int32 | Total 1-pixel 8-connected components in the raw HQ-SAM 2 mask. |
| reference_component_id | string / Y | Component ID of primary reference component C1 (selected by foreground area inside target bbox, tie-broken by total area; null when raw_mask_area_px == 0). |
| largest_component_area_px | int64 | Total pixel area of reference component C1. |
| largest_component_fraction | float32 | Ratio largest_component_area_px / max(1, raw_mask_area_px). |
| secondary_component_ids | list&lt;string> | Ordered list of secondary component IDs (C2..Cn); empty list when connected_component_count == 1. |
| component_similarity_scores | map&lt;string, float32> | Map from component_id to cosine similarity with reference component C1 under frozen DINOv2 ViT-g/14. |
| similarity_threshold | float32 / Y | Validated similarity threshold applied for component retention (null if similarity gating bypassed or C0/C1). |
| accepted_component_ids | list&lt;string> | List of retained component IDs combined via logical OR (always includes C1 unless rejected by QC). |
| rejected_component_ids | list&lt;string> | List of excluded secondary component IDs. |
| component_rejection_reasons | map&lt;string, string> | Map from rejected component_id to explicit rejection reason code. |
| component_filtering_strategy | string | Component filtering policy applied. Allowed: C0, C1, C2, C3. |
| feature_extractor_architecture | string | Frozen semantic feature extractor architecture identifier (vit_giant_patch14_dinov2.lvd142m). |
| feature_extractor_checkpoint | string | Exact checkpoint filename and SHA-256 reference for reproducible embedding regeneration. |
| boundary_expansion_strategy | string | Boundary dilation variant identifier (e.g., D0, D1, or D_adapt). |
| boundary_expansion_radius_px | int32 | Exact Euclidean distance transform radius in pixels applied to this instance after component filtering. |

## 07 / Metadata schema (3 of 3)

Schema v1.0.0 • primary table annotations/metadata.parquet • PK instance_id. “Y” means nullable. All other fields are required and non-null. Types and field order follow METADATA_SCHEMA.json from the validation archive.

| Field | Type / nullable | Meaning |
| --- | --- | --- |
| additional_retained_px | int64 | Number of boundary-ring pixels added during expansion (expanded_mask_area_px - component_filtered_mask_area_px). |
| pixels_extending_outside_bbox | int64 | Final retained mask pixels located outside corrected_bbox_xyxy. |
| is_occluded | bool | True if peer box overlap >= 0.05 or validated disconnected visible parts indicate occlusion. |
| is_truncated | bool | True if XML &lt;truncated>==1 or final mask touches the native image border. |
| is_duplicate_candidate | bool | True if pairwise peer box_iou >= 0.50, box_containment >= 0.90, or mask_iou >= 0.70 within the same source image. |
| duplicate_peer_instance_ids | list&lt;string> | Peer instance_ids flagged as overlapping/duplicate candidates within the same image. |
| source_near_duplicate_flag | bool | True if source_image_sha256 collides or dHash Hamming distance &lt;= 4 against another source image. |
| jpeg_decode_warning | bool | True if libjpeg/decoder emitted corrupt Huffman code, truncated scan, or extraneous-byte warnings during source image decode. |
| qc_status | string | Instance quality-control disposition. Allowed: PASS, FLAGGED_FOR_REVIEW, REJECTED. |
| qc_flags | list&lt;string> | Diagnostic QC flags (e.g., REF_DIFFERS_FROM_GLOBAL_LARGEST, LOW_PRED_IOU, NEAR_TIE_COMPONENT, DUPLICATE_BOX, CORRUPT_JPEG_DECODE). |
| segmentation_model | string | Selected segmentation model identifier (hq_sam2). |
| segmentation_checkpoint | string | Segmentation checkpoint filename (sam2.1_hq_hiera_large.pt). |
| segmentation_checkpoint_sha256 | string | SHA-256 hash of sam2.1_hq_hiera_large.pt. |
| raw_mask_path | string | Relative path to lossless raw HQ-SAM 2 binary mask PNG. |
| filtered_mask_path | string | Relative path to lossless component-filtered binary mask PNG. |
| expanded_mask_path | string | Relative path to lossless final boundary-expanded binary mask PNG. |
| raw_fg_path | string / Y | Relative path to raw RGBA foreground PNG (null if raw_mask_area_px == 0). |
| filtered_fg_path | string / Y | Relative path to component-filtered RGBA foreground PNG (null if component_filtered_mask_area_px == 0). |
| expanded_fg_path | string / Y | Relative path to final boundary-expanded RGBA foreground PNG (null if expanded_mask_area_px == 0). |
| component_embeddings_path | string / Y | Relative path to component embeddings shard or null if single-component without embedding storage. |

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
| MASTER_DATASET_SPEC.md / METADATA_SCHEMA.json | Production architecture and complete 60-field schema. |
| scripts/run_instance_inference.py / prepare_dataset.py | HQ-SAM 2 API and benchmark coordinate handling. |
| scripts/analyze_components.py / run_dinov2_components.py | Reference ordering, masked feature pipeline, float16 cosine calculation. |
| scripts/evaluate_components_and_combined.py / run_boundary_experiment.py | C2 selection, filtered-area radius, guarded exact EDT. |
| PREPROCESSING_RECOMMENDATION.md / COMBINED_PREPROCESSING_COMPARISON.csv | Reported decision evidence. |

### Revision log

| Version / date | Decision change |
| --- | --- |
| 1.1 / 2026-12-07 | Researcher approved permanent BBox copies, centred square black RGB and aligned masks, separate final manifest and seed provenance. |
| 1.0 / 2026-12-05 | Initial controlled record. User selects C2 + D_adapt as active method; retains original masks and all accepted preprocessing policies. Exact code details transcribed from supplied archive. |

Reproduction boundary: upstream git commits, downloaded original ImageNet bytes and model weights are not embedded in the archive or this document. Benchmark decoding used Pillow RGB for segmentation and OpenCV RGB for components; production uses one consistent RGB decode and explicit EXIF handling, as specified above. Thus the record enables reconstruction of the chosen algorithm but cannot guarantee identical bytes without the same pinned code, data, decoding and runtime.
