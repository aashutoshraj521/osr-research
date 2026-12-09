# OSR Research — Approved Experimental Plan (`E1`–`E5`)

- **Status**: Approved experimental scope recorded (`2026-12-09`)
- **Execution Boundary**: **NOT implemented or trained in the current phase.** Production dataset construction (`ImageNet-BBox` and `ImageNet-Instance-Foreground`) and pending methodological reviews must complete before any `E1`–`E5` training or ablation execution.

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

By progressively isolating framing (`E1 → E2`), localization (`E2 → E3`), background removal (`E3 → E4`), and background replacement (`E4 → E5`), the five conditions separate background-shortcut reliance from spatial framing and foreground-boundary artifacts.

---

## 3. Six Intended Experimental Comparisons

1. **`E1 vs E2`** — Isolates the effect of aspect-ratio-preserving square padding vs conventional architecture-specific crop/resize preprocessing on original full images.
2. **`E2 vs E3`** — Isolates the effect of object localization (cropping to the foreground-matched region) while retaining natural local background.
3. **`E3 vs E4`** — Isolates the effect of removing natural local background in favor of a black background under identical foreground geometry.
4. **`E4 vs E5`** — Isolates the effect of a constant black background vs a class-independent synthetic noise background under identical foreground geometry and mask membership.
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
- Separating `E1 vs E2` and `E2 vs E3` explicitly measures padding-geometry effects independently of background suppression, while keeping `E3`, `E4`, and `E5` geometrically identical isolates natural background vs black canvas vs synthetic noise.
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

## 8. Non-Implementation Boundary

This document records approved experimental scope and pending methodological boundaries only. **No `E1`–`E5` data loaders, synthetic noise pipelines, model training scripts, or OSR evaluation/ablation runs are implemented or executed in the current acquisition/recovery phase.**
