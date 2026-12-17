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
| **`E5`** | Identical foreground geometry with **fixed class-specific synthetic noise background** (one deterministic WNID-keyed noise field reused across epochs/restarts/workers per class; configurable candidate: symmetric binary `{0, 255}` equal probability copied identically across RGB channels, `PENDING_RESEARCH_REVIEW`) | Fixed WNID-specific synthetic noise `N_c` outside `C2 + D_adapt` expanded mask `M` (`np.where(M[..., None], F, N_c)` strictly post-geometry) | `ImageNet-Instance-Foreground` (`C2 + D_adapt`) RGB + mask + canonical 1,000-WNID noise field |

### Replacement-Only Rule

The total number of primary training preprocessing conditions per selected architecture is **strictly capped at five (`E1`–`E5`)**. No sixth primary training condition is authorized. Any stronger or alternative preprocessing condition may **replace** an existing condition only after explicit researcher approval, rather than increasing the condition count beyond five.

---

## 2. Primary Research Hypothesis & Scientific Limitation

> **Primary Hypothesis**: Suppressing natural background shortcuts improves semantic feature learning and rejection of semantically adjacent unknown objects in Open Set Recognition (OSR).

E1 to E2 can change visible content and scale together. E2 to E3 can change context, framing and enlargement. These contrasts cannot identify a single cause. Under the revised `E5` condition, fixed class-specific synthetic noise intentionally introduces a deterministic class-correlated background signal during training across all instances sharing a WNID. **Strong closed-set accuracy or oracle OSR performance under `E5` must never be treated as proof that a model learned object semantics rather than the injected background shortcut.** Evaluation on common, label-independent inputs alongside controlled background-swapping, unseen-noise, background-only, silhouette, and occlusion diagnostics is mandatory to separate object representation learning from shortcut reliance. Neither hypothesis has been established.

---

## 3. Six Intended Experimental Comparisons

1. **`E1 vs E2`** — Compares outcomes after changing aspect-ratio-preserving padding (`E2`) vs conventional architecture-specific crop/resize preprocessing (`E1`) on original full images (`E1` never forces rectangular bucketing).
2. **`E2 vs E3`** — Compares outcomes after changing localization, framing and apparent object scale while retaining natural local background.
3. **`E3 vs E4`** — Compares outcomes after changing removing natural local background in favor of a constant black `[0, 0, 0]` background under identical foreground geometry.
4. **`E4 vs E5`** — Compares outcomes after changing a constant black background (`E4`) vs fixed WNID-specific synthetic noise (`E5`) under identical foreground geometry, bit-identical foreground pixels `F[M]`, and identical mask membership `M`.
5. **`E1 vs E4`** — End-to-end comparison between conventional full-image preprocessing and extracted black-background foregrounds (`ImageNet-Instance-Foreground`).
6. **`E1 vs E5`** — End-to-end comparison between conventional full-image preprocessing and foregrounds composited on fixed class-specific synthetic noise (`E5`).

---

## 4. Ten Controlled Variables

Across all `E1`–`E5` training and comparison runs for a given architecture, the following **10 variables** must be held constant:

1. **Source-image cohorts**: Identical eligible ImageNet-1K CLS-LOC source image cohorts across compared conditions.
2. **Known/unknown class partitions**: Identical closed-set known and open-set unknown WNID splits across all conditions.
3. **Object geometry**: Matched crop coordinates, padding offsets, and foreground scale geometry across `E3`, `E4`, and `E5` (and consistent aspect-preserving geometry in `E2`).
4. **Multiple instances from the same source image**: Consistent handling of multi-box source images (`source_image_id` grouping) across conditions without cross-split leakage or uncontrolled weighting shifts.
5. **Training sample exposure**: Matched sample exposure counts / epoch schedules across conditions so performance differences are not driven by unequal data volume.
6. **Model architecture and initialization**: Identical backbone architecture, head design, and initial weights/seeds per compared model family.
7. **Input resolution**: Identical network input geometry assignment per instance across `E3`, `E4`, and `E5` (and matched square or approved budget across conditions).
8. **Optimizer and training budget**: Identical optimizer, learning-rate schedule, regularization, batch size, and total training budget across conditions.
9. **OSR scoring methodology**: Identical open-set scoring function(s) and calibration protocol across all five conditions.
10. **Common evaluation conditions**: Identical fixed evaluation datasets, known/unknown test cohorts, and strictly label-independent evaluation preprocessing rules across conditions (no ground-truth test WNID or known/unknown status leakage).

---

## 5. Methodological Notes, Leakage Safeguards & Diagnostic Inference

### Padding-Geometry Shortcuts, Foreground Preservation & Noise Coordinate Consistency

- Aspect-ratio-preserving square or bucketed padding (`E2`–`E5`) introduces border regions whose dimensions reflect original image or recovered tight-foreground aspect ratios. Models can potentially exploit border/padding geometry as a spurious cue or allocate convolutional/attention capacity differently across foreground pixels vs zeroed/padded borders.
- Interpret `E1`–`E3` jointly with framing, scale and context measurements. For `E3`–`E5` verify identical masks, bit-identical foreground pixels `E4[M] == E5[M]` before normalization, and matched sampling geometry before attributing changes to backgrounds.
- Preserve genuinely black foreground pixels `[0, 0, 0]` using explicit `packbits_v1` Boolean mask membership rather than nonzero-RGB heuristics (per [`IMPLEMENTATION_RECORD.md`](IMPLEMENTATION_RECORD.md) §06A).
- For foreground resampling into square or rectangular targets, recover the tight foreground rectangle `[pad_top:pad_top+crop_h, pad_left:pad_left+crop_w]` first (stripping native square padding before uniform scaling `scale = min(H/h, W/w)`). Apply `E5` noise strictly **after** shared geometric transforms via coordinate-tiled deterministic SHA-256 hashing (`top_left [0:H, 0:W]` overlap without interpolation distortion) keyed only by `(wnid, noise_version, algorithm, master_seed=42)`, never `image_id`, `instance_id`, epoch, worker ID, execution order, or Python `hash()`.

### Strict Train/Eval Leakage Separation, 8 Diagnostics & Gated Oracle Probe

- Primary closed-set and open-set evaluation MUST use strictly label-independent, split-status-independent deterministic inputs implemented in [`src/experiments/diagnostics.py`](../src/experiments/diagnostics.py). True test WNIDs and known/unknown membership must NEVER select evaluation backgrounds or transforms.
- **Eight permitted downstream inference diagnostics** (using already trained checkpoints, adding zero extra primary training conditions):
  1. `EVAL_ORIGINAL` — Evaluation on original/natural-background images (primary-eligible).
  2. `EVAL_BLACK_BG` — Evaluation on `E4` black-background foregrounds (primary-eligible).
  3. `EVAL_INDEPENDENT_NOISE` — Evaluation with class-independent noise fields disjoint from WNID seeds (primary-eligible).
  4. `EVAL_UNSEEN_NOISE` — Evaluation with previously unseen held-out synthetic noise domain (primary-eligible).
  5. `EVAL_BACKGROUND_ONLY` — Background-only diagnostic with foreground masked out (diagnostic-only, `primary_metric_allowed=False`).
  6. `EVAL_SWAPPED_NOISE` — Known-class foreground paired with another known class's noise field (diagnostic-only).
  7. `EVAL_OCCLUDED` — Deterministic foreground/background/joint occlusion probes (diagnostic-only).
  8. `EVAL_PADDING_SILHOUETTE` — Texture-stripped binary/three-level silhouette & letterbox padding probes (diagnostic-only).
- **Explicitly Gated Oracle Diagnostic (`DIAGNOSTIC_ORACLE_KNOWN_NOISE`)**: Pairing known-class validation/test objects with their own training `N_c` requires explicit `allow_oracle=True` and `primary_metric=False`; it MUST NEVER be reported as primary closed-set accuracy or OSR performance.

---

## 6. Provenance & Dataset Preservation

Wherever feasible, preserve all intermediate geometry and provenance links across the two permanent datasets (`ImageNet-BBox` and `ImageNet-Instance-Foreground`, governed by [`IMPLEMENTATION_RECORD.md`](IMPLEMENTATION_RECORD.md) and [`configs/METADATA_SCHEMA.json`](../configs/METADATA_SCHEMA.json) v1.2.0):

- Original eligible source images and matching localization XML annotations (`ImageNet-BBox`).
- Centred foreground RGB PNGs and packed `packbits_v1` Boolean masks (`ImageNet-Instance-Foreground`).
- Source dimensions (`orig_height`, `orig_width`), crop bounds (`crop_bbox_xyxy`), square canvas size (`canvas_size`), and four padding offsets (`pad_top`, `pad_bottom`, `pad_left`, `pad_right`).
- Source-to-instance provenance (`source_image_id`, `instance_id`, split membership, WNID, duplicate/quarantine disposition, SHA-256 hashes, and seed derivation inputs).

Preserving these coordinates and masks allows deterministic reconstruction of `E1`, `E2`, `E3`, `E4`, and `E5` inputs from the two permanent datasets without storing separate E1–E5 image datasets or noise-composited copies.

---

## 7. Items Explicitly Pending Final Methodological Review (`PENDING_RESEARCH_REVIEW`)

The following design decisions are **NOT finalized** and remain **explicitly pending ChatGPT methodological review and researcher approval** before production training or model-level changes:

1. **Class-specific `E5` noise configuration**: Binary `{0, 255}` `identical_rgb` candidate vs continuous/independent-channel variants, coordinate crop rule (`top_left` vs `centered_origin`), evaluation default background choice among primary `EVAL_*` modes, and photometric interaction.
2. **Photometric augmentation scope & normalization timing**: Exact ColorJitter/blur scope (`none` vs `foreground_pre_composite` vs post-compositing) alongside post-compositing `(x / 255 - mean) / std` normalization.
3. **Foreground resampling & interpolation policy**: `mask_aware_foreground_resampling` (premultiplied `F * M / w`, zero background bleed and 100% thin/small component preservation in real smoke audit) vs `shared_foreground_resampling` vs `mask_interp` / `standard_rgb_interp`, and exact `cv2` kernel (`auto`/`area`/`bilinear`/`bicubic`).
4. **Multi-instance cohort & sampling policy**: `repeat_per_instance` (`7` exposures/epoch, max source weight `2.0` on smoke; weighted toward multi-object images) vs `source_balanced_rotation` (`5` exposures/epoch, uniform `1.0` source weight, full instance coverage in `>=2` epochs on smoke).
5. **Rectangular dimension bucketing vs Control 7 fixed square**: Exploratory analysis over `523,115` eligible training sources and `592,214` boxes shows `Method C` (`K=8`, `tol=5%`, stride 16) reduces mean external padding from `26.84% -> 2.45%` (sources) and `31.79% -> 8.24%` (boxes) at matched ~196-token budget while mixing `31.09` classes/batch, whereas class-wise mean dimensions incur label leakage, homogeneous-batch bias, and `28.91% > 35%` padding failures; see [geometry & compatibility report](PHASE3_GEOMETRY_AND_COMPATIBILITY.md). Currently, `DINOv3`, `ConvNeXt V2 + FCMAE`, and `ResNet-50` (with tail-batch `BatchNorm` protection) accept rectangular inputs, while `Standard ViT-B/16`, `Hiera-Base`, and `SigLIP 2 Base/16` are fixed at `224x224` as implemented. **Final frozen bucket fitting MUST NOT occur until the OSR known/unknown partition is approved** (fitting strictly on known-class training samples, never val/unknown/test).
6. **OSR partition, dog-breed WNID policy & production dataset construction authorization**: Final known/unknown WNID partition, whether the `21,439` dog-breed synonym XML exclusions are kept excluded, and explicit researcher authorization + budget sign-off (`~100–104h` GPU / `135.97 GB` steady / `170.82 GB` streaming peak) to launch full `src/build.py --config D:/osr_v12.yaml`.
