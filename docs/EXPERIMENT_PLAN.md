# OSR Research — Approved Experimental Plan (`E1`–`E5`)

## Active primary ViT comparison · 2026-12-10

The researcher selected a fully trainable standard ViT-B/16 for the primary background study. The two approved conditions are `VIT-E01` (complete eligible original photographs) and `VIT-E02` (matched extracted foreground instances). Both use the same scratch initialization within each trial, known-class cross-entropy, and maximum logit score for OSR. Evaluation crosses the two trained checkpoints with the two shared input conditions. The paired ViT protocol is active for this comparison. The broader E1–E5 design below retains its recorded methodological gates. Additional preprocessing ablations and a separate pretrained comparison require explicit authorization.

Match source-instance exposures and target WNIDs across conditions. Preserve source-image grouping and original split provenance. Both conditions share the recipe, effective batch, training budget, sampling and applicable augmentations. Evaluate the same held-out source instances in all four training-by-input cells. Each checkpoint uses known validation images from its training input condition to calibrate score thresholds, which transfer unchanged across test conditions. Checkpoint selection uses the single known validation input condition specified in the shared recipe. Semantic and background probes are downstream inference with the same two checkpoints. See [project status](PROJECT_STATUS.md) for pending cohort, class split, exposure policy, shared recipe, validation, and resource decisions.

## Architecture 06 pretrained comparison · 2026-12-11

The researcher approved two matched SigLIP 2 fine-tuning profiles. `SIGLIP2-E01` uses eligible original photographs and `SIGLIP2-E02` uses their matched foreground instances. The two profiles share the checkpoint, prompts, initialization, exposure policy, class split, seed and optimization budget. Evaluate both profiles on the same held-out original and foreground cohorts, with an additional evaluation of the unfine-tuned checkpoint on those cohorts. Use known validation for checkpoint selection and score calibration. The [implementation record](IMPLEMENTATION_RECORD.md#13--siglip-2-base16-recognition) defines the model and objective.

The comparison asks whether foreground-centric fine-tuning improves semantic representations and rejection of semantically adjacent unknowns under external vision-language pretraining. Report accuracy, hard and easy unknown rejection when labels are available, semantic margins, class geometry and controlled background perturbations. Interpret framing, scale, multiplicity, class distribution and possible pretraining exposures alongside the two training conditions. Production execution awaits verified datasets and approval of the cohort, split and budget.

## Gated five-condition design

- **Status**: Approved experimental scope recorded (`2026-12-09`)
- **Execution Boundary**: Phase A covers in-memory utilities and synthetic checks only. Production dataset construction (`ImageNet-BBox` and `ImageNet-Instance-Foreground`) and pending methodological reviews must complete before any `E1`–`E5` training or ablation execution.

---

## 1. Approved Five-Condition Preprocessing Design

For each selected model architecture, the study evaluates **exactly five** primary training preprocessing conditions (`E1`–`E5`):

| Condition | Definition | Background Content | Source Basis |
| --- | --- | --- | --- |
| **`E1`** | Original eligible ImageNet images using conventional architecture-specific preprocessing | Full natural background | `ImageNet-BBox` eligible source images |
| **`E2`** | Original images with aspect-ratio-preserving square padding | Full natural background + square border padding | `ImageNet-BBox` eligible source images |
| **`E3`** | Object-localized crop retaining natural background using geometry matched to `E4` | Natural local background within matched crop + square padding | Matched crop geometry of `ImageNet-Instance-Foreground` (`C2 + D_adapt`) over original RGB |
| **`E4`** | Extracted foreground object with black background | Zeroed (`[0, 0, 0]`) background outside `C2 + D_adapt` expanded mask | `ImageNet-Instance-Foreground` (`C2 + D_adapt`) |
| **`E5`** | Identical foreground geometry with class-independent synthetic noise background | Class-independent synthetic noise outside `C2 + D_adapt` expanded mask | `ImageNet-Instance-Foreground` (`C2 + D_adapt`) RGB + mask |

### Replacement-Only Rule

The total number of primary training preprocessing conditions per selected architecture is **strictly capped at five (`E1`–`E5`)**. Any stronger or alternative preprocessing condition may **replace** an existing condition only after explicit researcher approval, rather than increasing the condition count beyond five.

---

## 2. Primary Research Hypothesis

> **Primary Hypothesis**: Suppressing natural background shortcuts improves semantic feature learning and rejection of semantically adjacent unknown objects in Open Set Recognition (OSR).

E1 to E2 can change visible content and scale together. E2 to E3 can change context, framing and enlargement. These contrasts cannot identify a single cause. A secondary hypothesis is that class-independent noise reduces reliance on constant-background cues. Neither hypothesis has been established.

---

## 3. Six Intended Experimental Comparisons

1. **`E1 vs E2`** — Compares outcomes after changing aspect-ratio-preserving square padding vs conventional architecture-specific crop/resize preprocessing on original full images.
2. **`E2 vs E3`** — Compares outcomes after changing localization, framing and apparent object scale while retaining natural local background.
3. **`E3 vs E4`** — Compares outcomes after changing removing natural local background in favor of a black background under identical foreground geometry.
4. **`E4 vs E5`** — Compares outcomes after changing a constant black background vs a class-independent synthetic noise background under identical foreground geometry and mask membership.
5. **`E1 vs E4`** — End-to-end comparison between conventional full-image preprocessing and extracted black-background foregrounds (`ImageNet-Instance-Foreground`).
6. **`E1 vs E5`** — End-to-end comparison between conventional full-image preprocessing and foregrounds composited on class-independent synthetic noise.

---

## 4. Ten Controlled Variables

Across all `E1`–`E5` training and comparison runs for a given architecture, the following **10 variables** must be held constant:

1. **Source-image cohorts**: Identical eligible ImageNet-1K CLS-LOC source image cohorts across compared conditions.
2. **Known/unknown class partitions**: Identical closed-set known and open-set unknown WNID splits across all conditions.
3. **Object geometry**: Matched crop coordinates, padding offsets, and foreground scale geometry across `E3`, `E4`, and `E5` (and consistent aspect-preserving geometry in `E2`).
4. **Multiple instances from the same source image**: Consistent handling of multi-box source images across conditions without cross-split leakage or uncontrolled weighting shifts.
5. **Training sample exposure**: Matched sample exposure counts / epoch schedules across conditions so performance differences are not driven by unequal data volume.
6. **Model architecture and initialization**: Identical backbone architecture, head design, and initial weights/seeds per compared model family.
7. **Input resolution**: Identical network input tensor resolution across conditions for a given architecture.
8. **Optimizer and training budget**: Identical optimizer, learning-rate schedule, regularization, batch size, and total training budget across conditions.
9. **OSR scoring methodology**: Identical open-set scoring function(s) and calibration protocol across all five conditions.
10. **Common evaluation conditions**: Identical fixed evaluation datasets, known/unknown test cohorts, and deterministic evaluation rules across conditions.

---

## 5. Methodological Notes & Diagnostic Allowance

### Padding-Geometry Shortcuts and Model Capacity Allocation

- Aspect-ratio-preserving square padding (`E2`, `E3`, `E4`, `E5`) introduces deterministic rectangular border regions whose dimensions reflect original image or tight-crop aspect ratios. Models can potentially exploit border/padding geometry as a spurious cue or allocate convolutional/attention capacity differently across foreground pixels vs zeroed/padded borders.
- Interpret E1–E3 jointly with framing, scale and context measurements. For E3–E5 check identical masks, foreground pixels and sampling geometry before attributing changes to backgrounds.
- Preserve genuinely black foreground pixels using explicit `packbits_v1` mask membership rather than nonzero-RGB heuristics (per [`IMPLEMENTATION_RECORD.md`](IMPLEMENTATION_RECORD.md) §06A).

### Diagnostic Inference Experiments

- **Diagnostic inference experiments** (e.g., probing trained `E1`–`E5` models on masked, background-swapped, or padded test probes) are explicitly permitted to interpret learned representations and shortcut reliance **without** adding any new primary training conditions beyond `E1`–`E5`.

---

## 6. Provenance & Dataset Preservation

Wherever feasible, preserve all intermediate geometry and provenance links across the two permanent datasets (`ImageNet-BBox` and `ImageNet-Instance-Foreground`, governed by [`IMPLEMENTATION_RECORD.md`](IMPLEMENTATION_RECORD.md) and [`configs/METADATA_SCHEMA.json`](../configs/METADATA_SCHEMA.json) v1.2.0):

- Original eligible source images and matching localization XML annotations (`ImageNet-BBox`).
- Centred foreground RGB PNGs and packed `packbits_v1` Boolean masks (`ImageNet-Instance-Foreground`).
- Source dimensions (`orig_height`, `orig_width`), crop bounds (`crop_bbox_xyxy`), square canvas size (`canvas_size`), and four padding offsets (`pad_top`, `pad_bottom`, `pad_left`, `pad_right`).
- Source-to-instance provenance (`source_image_id`, `instance_id`, split membership, WNID, duplicate/quarantine disposition, SHA-256 hashes, and seed derivation inputs).

Preserving these coordinates and masks allows deterministic reconstruction of `E1`, `E2`, `E3`, `E4`, and `E5` inputs from the two permanent datasets without re-running segmentation or altering frozen preprocessing outputs.

---

## 7. Items Explicitly Pending Final Methodological Review

The following four design decisions are **NOT finalized** and are **explicitly marked pending final methodological review** (via ChatGPT methodological review and explicit researcher approval) before any training or ablation code is written:

1. **Synthetic noise distribution** (for `E5` background generation and deterministic seed derivation).
2. **Sampling policy** (including multi-instance source handling and per-class/per-epoch sample selection).
3. **Evaluation transformations** (test-time preprocessing alignment across `E1`–`E5` and OSR evaluation transforms).
4. **Sample-matching strategy** (exact pairing/alignment of samples across conditions and confirmed-duplicate exclusions).

---

## 8. Phase A review queue

Square padding and control 7 remain in force. Variable rectangular batches conflict with fixed resolution even at equal pixel count. Adoption requires explicit review, including matched E3–E5 assignments based on the same native rectangle. Keep E1 conventional. Use only observable dimensions at inference, including unknowns. Never fit on validation, unknown or test samples. Freeze on known training data after partitions are approved. Mixed classes are permitted. Audit class diversity and geometry shortcuts descriptively.

The separate test-research prototype compares deterministic log-ratio K-means and direct grid search with a square baseline. See [readiness](PRE_DATASET_READINESS.md). No additional condition or permanent geometry change follows. Compare source-balanced rotation of one instance per epoch against repeating E1/E2 once per eligible instance, with explicit source weights and exposure counts. Neither policy is selected.

Compare shared foreground resampling against mask-aware resampling before choosing interpolation. Independent RGB filtering can mix background colors at boundaries. E5 distribution, channel dependence, refresh schedule, seeds and train/evaluation backgrounds remain open.

### Architecture checks pending selection

For CNNs trace strides and minimum feature maps through downsampling, check adaptive pooling versus fixed heads and BatchNorm behavior on partial batches. For ViTs check divisibility, rectangular patch grids, absolute position interpolation, relative offsets, attention masks and token cost. For windowed models inspect shifted windows, alignment, internal padding and resolution-dependent cost. Acceptance of a tensor does not establish accuracy. No forward pass was performed.

### Inference diagnostics pending trained models

Test background-only recognition, silhouette, padding geometry, scale and position sensitivity, background swaps, separate foreground/background occlusions and suitable attribution methods. Distinguish meaningful shape from artificial borders. Removing easy cues does not establish semantic learning or how spare capacity is used.
