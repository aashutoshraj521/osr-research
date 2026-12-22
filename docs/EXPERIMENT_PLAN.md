# OSR Research — Approved Experimental Plan (`E1`–`E5`)

## Active primary ViT comparison · 2026-12-10

The researcher selected a fully trainable standard ViT-B/16 for the primary background study. The two approved conditions are `VIT-E01` (complete eligible original photographs) and `VIT-E02` (matched extracted foreground instances). Both use the same scratch initialization within each trial, known-class cross-entropy, and maximum logit score for OSR. Evaluation crosses the two trained checkpoints with the two shared input conditions. The paired ViT protocol is active for this comparison. The five-condition design below is initially approved for ResNet-50. Additional preprocessing ablations and a separate pretrained comparison require explicit authorization.

Match source-instance exposures and target WNIDs across conditions. Preserve source-image grouping and original split provenance. Both conditions share the recipe, effective batch, training budget, sampling and applicable augmentations. Evaluate the same held-out source instances in all four training-by-input cells. Each checkpoint uses known validation images from its training input condition to calibrate score thresholds, which transfer unchanged across test conditions. Checkpoint selection uses the single known validation input condition specified in the shared recipe. Semantic and background probes are downstream inference with the same two checkpoints. See [project status](PROJECT_STATUS.md) for pending cohort, class split, exposure policy, shared recipe, validation, and resource decisions.

## Architecture 06 pretrained comparison · 2026-12-11

The researcher approved two matched SigLIP 2 fine-tuning profiles. `SIGLIP2-E01` uses eligible original photographs and `SIGLIP2-E02` uses their matched foreground instances. The two profiles share the checkpoint, prompts, initialization, exposure policy, class split, seed and optimization budget. Evaluate both profiles on the same held-out original and foreground cohorts, with an additional evaluation of the unfine-tuned checkpoint on those cohorts. Use known validation for checkpoint selection and score calibration. The [implementation record](IMPLEMENTATION_RECORD.md#13--siglip-2-base16-recognition) defines the model and objective.

The comparison asks whether foreground-centric fine-tuning improves semantic representations and rejection of semantically adjacent unknowns under external vision-language pretraining. Report accuracy, hard and easy unknown rejection when labels are available, semantic margins, class geometry and controlled background perturbations. Interpret framing, scale, multiplicity, class distribution and possible pretraining exposures alongside the two training conditions. Production execution awaits verified datasets and approval of the cohort, split and budget.

## Approved ResNet-50 preprocessing study · 2026-12-17

Use five versioned training profiles `RESNET-E1-v2` through `RESNET-E5-v2`. The legacy `RESNET-ORIGINAL` and `RESNET-FOREGROUND` pair retains its historical recipe and evaluation identifiers.

| Condition | Training input |
| --- | --- |
| E1 | Complete eligible original. Resize the shorter side to 256 and center crop to 224 × 224. |
| E2 | Complete original, uniformly fitted and centered in an observable-geometry bucket. |
| E3 | Natural original RGB within the final mask's native tight rectangle, with matched foreground geometry and photometry. |
| E4 | The same resampled and augmented foreground on black. |
| E5 | The same foreground on centered, fixed binary noise for its known training WNID, including external padding. |

All five conditions use repeat-per-instance exposure, common initialization and the approved augmentation and normalization contract in the [implementation record](IMPLEMENTATION_RECORD.md#15--dynamic-resnet-50-preprocessing).

### Approved adaptive batch-size optimization policy · 2026-12-22

The researcher approved implementing progressive effective batch-size scaling with cosine-calibrated learning rates (`adaptive_progressive_cosine_v1`, `configs/resnet50_adaptive.json`, checkpoint format `osr-resnet50-adaptive-v1`) alongside the preserved historical fixed-batch recipe (`configs/resnet50.json`, `osr-resnet50-v1`). The schedule is deterministic and identical across all five approved profiles (`RESNET-E1-v2`–`RESNET-E5-v2`): epochs `1–5` (`b=32, A=8, B=256`), `6–48` (`b=32, A=8, B=256`), `49–62` (`b=32, A=16, B=512`), and `63–90` (`b=32, A=32, B=1024`), with `η_adaptive(t) = η_cos(s_ref) × (B_e / 256)` (`scale_lr: false`). No sixth primary training condition is introduced, and no model-specific or validation-loss-triggered transitions are permitted.

**Empirical status & bounded validation plan**: Software implementation is verified on synthetic fixtures; empirical benefits on our ImageNet-1K cohort and OSR task remain **unverified** (and theoretical ~31.10% optimizer-update reduction at `N = 592,214` is not a guaranteed wall-clock speedup). After the production C0 dataset and matched cohort are verified and resource approval is granted, compare fixed vs adaptive schedules on a bounded approved run using: (1) known validation accuracy, (2) known validation loss, (3) gradient norm variability, (4) training throughput (images/s and epoch time), (5) peak GPU and host-memory usage (including retained group micro-batches at `B=1024`), and (6) AUROC and OSCR on an independently approved proxy-unknown validation split if available. **Final test unknowns must never be used for recipe selection**, and equivalent closed-set accuracy must never be treated as proof of equivalent OSR performance.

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

### Geometry, shared photometry and interpretation

E2–E5 use rectangular runtime padding. Retain source-image weighting and report content and foreground occupancy, physical batch sizes and class diversity. Use explicit mask membership to compare E3–E5 before and after normalization. E5 class correlation is intentional and must be investigated with background diagnostics.

### Strict Train/Eval Leakage Separation, 8 Diagnostics & Gated Oracle Probe

- Primary closed-set and open-set evaluation MUST use strictly label-independent, split-status-independent deterministic inputs implemented in [`src/experiments/diagnostics.py`](../src/experiments/diagnostics.py). True test WNIDs and known/unknown membership must NEVER select evaluation backgrounds or transforms.
- **Eight permitted downstream inference diagnostics** use trained checkpoints. Primary evaluation for all five profiles uses two deterministic common views, original photographs and annotation-guided black foregrounds. The latter uses privileged localization.
  1. `EVAL_ORIGINAL` — Evaluation on original/natural-background images (primary-eligible).
  2. `EVAL_BLACK_BG` — Evaluation on `E4` black-background foregrounds (primary-eligible).
  3. `EVAL_INDEPENDENT_NOISE` — Evaluation with class-independent noise fields disjoint from WNID seeds.
  4. `EVAL_UNSEEN_NOISE` — Evaluation with previously unseen held-out synthetic noise domain (primary-eligible).
  5. `EVAL_BACKGROUND_ONLY` — Background-only diagnostic with foreground masked out (diagnostic-only, `primary_metric_allowed=False`).
  6. `EVAL_SWAPPED_NOISE` — Known-class foreground paired with another known class's noise field (diagnostic-only).
  7. `EVAL_OCCLUDED` — Deterministic foreground/background/joint occlusion probes (diagnostic-only).
  8. `EVAL_PADDING_SILHOUETTE` — Texture-stripped binary/three-level silhouette & letterbox padding probes (diagnostic-only).
- **Explicitly Gated Oracle Diagnostic (`DIAGNOSTIC_ORACLE_KNOWN_NOISE`)**: Pairing known-class validation/test objects with their own training `N_c` requires explicit `allow_oracle=True` and `primary_metric=False`; it MUST NEVER be reported as primary closed-set accuracy or OSR performance.

---

## 6. Provenance & Dataset Preservation

Keep the source ID and SHA-256, active instance ID, WNID, partition, source dimensions, native crop bounds and packed mask. Preserve source groups and quarantine decisions. Read existing square smoke data through its recorded border offsets. The new tight rectangular PNG and aligned mask interface belongs to the separate dataset construction task. [Dataset card](DATASET_CARD.md)

## 7. Production gates

Finalize the native foreground build and verify its manifests. Obtain an approved known/unknown split and cohort before fitting the shared ResNet-50 bucket bank on known training data. Freeze the selected bank and generate all 1,000 versioned noise PNGs from its maximum height and width. Approve the resource budget and stage receipt before training. Other architecture recipes retain their own approval scope. The dog-breed XML exclusions remain under the recorded label policy.
