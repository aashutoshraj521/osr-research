# OSR Research — Finalized Experimental Plan (6 Architectures × `E1`–`E5` = 30 Primary Runs)

- **Effective date**: `2026-12-23` (supersedes all previous two-condition architecture-specific plans and standalone supervised/fixed-batch alternatives).
- **Canonical registry**: [`configs/experiment_registry.json`](../configs/experiment_registry.json) / [`src/experiments/study_registry.py`](../src/experiments/study_registry.py) / [`scripts/run_study.py`](../scripts/run_study.py).
- **Universal single-seed initial policy**: **`master_seed = 42`**, **`initial_repeats = 1`** (`2` additional repeats reserved at label seeds `43`/`44` only after explicit researcher authorization; never launched automatically).

---

## 1. Finalized Six-Architecture Matrix (One Pipeline Each, 30 Complete Primary Runs)

Previous two-condition plans (`VIT-E01`/`VIT-E02`, `HIERA-ORIGINAL`/`HIERA-FOREGROUND`, `DINOv3-E1`/`DINOv3-E2`, `CNX-E01`/`CNX-E02`, `SIGLIP2-E01`/`SIGLIP2-E02`, `RESNET-ORIGINAL`/`RESNET-FOREGROUND`), intermediate versioned aliases (`VIT-SUPCON-*`, `HIERA-MAE-*`, `RESNET-E*-v2`), fallback/benchmark ViT entries (`VIT-F01`/`VIT-F02`/`VIT-BENCHMARK`), `dinov3_vits16`, ConvNeXt V2 `standard_fcmae`/`--supervised-only`, and standalone fixed-batch `configs/resnet50.json` are **no longer active** and are blocked from launching primary training.

| # | Architecture | Model ID | Initialization | Sole Active Training Pipeline | Primary Experiments (Seed `42`) | Optimizer | Active Runtime E1–E5 Adapter Status |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 1 | ViT-B/16 | `vit_base_patch16_224` | Scratch | Two-stage SupCon (`supcon_stage1` → `linear_probe`) | `VIT-E1`–`VIT-E5` | AdamW | Implemented for `E1`–`E5` |
| 2 | Hiera-Base | `hiera_base_224` | Scratch | Two-stage sparse MAE (`mae_pretrain` → `finetune`) | `HIERA-E1`–`HIERA-E5` | AdamW | Implemented for `E1`–`E5` |
| 3 | DINOv3 ViT-B/16 | `dinov3_vitb16` | Scratch (matches §09 & code) | `ssl` → `gram` → `linear_probe` (frozen EMA teacher) | `DINOV3-E1`–`DINOV3-E5` | AdamW (fixed effective batch) | Implemented for `E1`–`E5` |
| 4 | ConvNeXt V2-Base | `convnextv2_base` | Scratch | FG-FCMAE (`b=0`, `target_normalization="foreground"`) → `finetune` | `CONVNEXTV2-E1`–`CONVNEXTV2-E5` | AdamW | Implemented for `E1`–`E5` |
| 5 | SigLIP 2 Base/16 | `siglip2_base_patch16_224` | Pretrained `75de2d55...` (`sha256: 61292338...`) | Frozen text cache + image-text sigmoid `finetune` (`SIGLIP2-PRETRAINED` inference-only) | `SIGLIP2-E1`–`SIGLIP2-E5` | AdamW (fixed batch) | Implemented for `E1`–`E5` |
| 6 | ResNet-50 V1.5 | `resnet50` (`v1_5`) | Scratch | Adaptive progressive SGD with a 90-epoch schedule (`1–5:256, 6–48:256, 49–62:512, 63 onward:1024`) | `RESNET-E1`–`RESNET-E5` | SGD (`mom=0.9`, `wd=1e-4`, `ref_lr=0.1`) | Implemented for `E1`–`E5` |

**Total primary runs (initial seed `42`)**: `6 × 5 = 30` complete primary model-training runs. Intermediate stage checkpoints are pipeline artifacts inside one parent experiment directory, never separate primary experiments. Every experiment is initialized independently (no cross-condition warm-starting); within each architecture, comparable experiments share identical initial weights/buffers (or the exact pinned pretrained checkpoint for SigLIP 2).

### Common Five-Condition Design (`E1`–`E5`)

| Condition | Input Definition |
| --- | --- |
| `E1` | Complete original photograph with conventional architecture-specific preprocessing |
| `E2` | Complete original photograph with aspect-ratio-preserving preprocessing and dimension bucketing |
| `E3` | Original RGB within the native foreground tight rectangle, retaining natural local background |
| `E4` | Extracted foreground with a constant black background |
| `E5` | Extracted foreground composited onto the approved fixed class-specific binary noise background |

> **Replacement-only cap & faithful preprocessing rule**: Primary conditions are strictly capped at five (`E1`–`E5`). Square stretching must **never** be substituted silently for aspect-ratio-preserving `E2`. All `30` runtime preprocessing adapters are implemented and CPU-verified (`src/experiments/adapters.py`, `tests/test_e1_e5_adapters.py`); GPU verification, finalized dataset artifacts, class split approval, bucket bank freezing, noise atlas verification, and stage approvals remain pending before production training.

---

## 2. Primary Research Hypothesis & Scientific Limitations

> **Primary Hypothesis**: Suppressing natural background shortcuts improves semantic feature learning and rejection of semantically adjacent unknown objects in Open Set Recognition (OSR).

`E1` vs `E2` and `E2` vs `E3` alter multiple visual factors simultaneously (framing, visible context, scale, padding). `E3` vs `E4` isolates local background removal under matched foreground geometry. `E5` intentionally injects a deterministic WNID-correlated background signal during training; strong closed-set accuracy or oracle OSR performance under `E5` must **never** be interpreted as proof of object-semantic learning without common label-independent evaluation and controlled background diagnostics. External web pretraining of SigLIP 2 precludes strict unknown-class isolation.

---

## 3. Six Intended Comparisons & Ten Controlled Variables

**Six comparisons (within each architecture)**: (1) `E1 vs E2`, (2) `E2 vs E3`, (3) `E3 vs E4`, (4) `E4 vs E5`, (5) `E1 vs E4`, (6) `E1 vs E5`.

**Ten controlled variables**: (1) source-image cohorts, (2) known/unknown class partitions, (3) object geometry across `E3`–`E5` (and aspect-preserving `E2`), (4) multi-instance `source_image_id` grouping, (5) training sample exposure, (6) architecture and initialization, (7) input resolution policy, (8) optimizer and stopping policy, (9) OSR scoring methodology (`S01`–`S11`), and (10) common label-independent evaluation conditions.

---

## 4. Optimizer configuration and approvals

The [implementation record](IMPLEMENTATION_RECORD.md#researcher-approved-q8-configurations-2026-12-29) specifies the nine accepted stage configurations. The same configuration applies to every condition of an architecture. Each stage uses its own validation objective and patience. The sequential queue groups all five conditions by estimated total architecture duration.

The researcher authorized the corrected DINOv3 comparison on 2026-12-29 within the original 24 GPU-hour allowance. The batch comparison pairs 4×8 and 16×2 at effective batch 32 and the reference LR. The 16×2 screen compares 0.5×, 1× and 2×. Both E1 and E4 use the same foreground known-validation samples. Each Gram arm uses a verified SSL parent from its own view. These bounded pilots are outside the 30 primary experiments.

---

## 5. Evaluation, Leakage Separation & Controlled Diagnostics

- Primary evaluation uses common label-independent views (`original` and `foreground`) via [`scripts/evaluate_study.py`](../scripts/evaluate_study.py) — **`6 × 5 × 2 = 60` primary model-by-view combinations** (`10` per architecture; `SIGLIP2-PRETRAINED` listed separately and excluded from the `60`) — reusing the **single final trained checkpoint** per experiment and `180` reusable feature exports (`6` slices per checkpoint) across all **`11` primary OSR detectors** (`S01`–`S11`: `mls`, `energy`, `gaussian`, `mahalanobis`, `gmm`, `costarr`, `euclidean`, `cosine`, `msp`, `openmax`, `knn` → **`660` primary detector evaluation combinations**), plus architecture-specific SigLIP 2 VLM scores (`max cosine`, `max sigmoid`, `MCM`).
- Secondary diagnostic evaluation (never counted in the `30` training runs or `660` primary combinations): independent frozen-feature One-vs-Rest (`OvR`) logistic head ([`src/osr/ovr.py`](../src/osr/ovr.py), distinct from SigLIP 2 native sigmoid), comprehensive semantic representation analysis ([`src/standard_vit/representation.py`](../src/standard_vit/representation.py)), and 6-comparison scalar paired reporting prioritizing geometry-matched `E3 vs E4` ([`src/osr/summary.py`](../src/osr/summary.py)).
- Detectors fit exclusively on `known_train`; thresholds calibrate exclusively on `known_validation` (`95%` empirical acceptance); `unknown_test` is never used for tuning, calibration, or selection.
- Mandatory diagnostics (11 canonical probes): `EVAL_ORIGINAL`, `foreground` (`EVAL_BLACK_BG`), `natural_crop`, `EVAL_BACKGROUND_ONLY`, `EVAL_INDEPENDENT_NOISE`, `EVAL_UNSEEN_NOISE`, `swapped` (natural donor), `EVAL_SWAPPED_NOISE`, `EVAL_OCCLUDED`, `EVAL_PADDING_SILHOUETTE`, `EVAL_PADDING_ONLY`, plus gated `DIAGNOSTIC_ORACLE_KNOWN_NOISE` (`allow_oracle=True`, `primary_metric=False`).

## Approved class partition policy

All 30 primary runs share the researcher-approved RD-016 700/100/200 class policy at seed 42. The [approved manifest](cand_700k_100uv_200u.json) (`approved: true`, `class_lists_sha256: 46fb70a6799d4464c83b7eccc44dca4cb485ed1eef4549aa67616978026fa4d6`) received explicit researcher sign-off on `2026-12-28`. Known training comes from official train; official validation is split by source 50/50 between known validation and known test. Proxy unknown validation is limited to explicitly approved recipe selection and final unknown test classes remain held out. Two equal taxonomic tiers use DAG-safe Wu-Palmer similarity. The six architectures and five conditions retain one initial repeat and 60 primary model/view evaluation cells. Diagnostic probes are inference-only on the final recognition checkpoints.

## SSB-inspired secondary analysis approved 2026-12-30

Each of the six architectures contributes five checkpoints and two common test views. The eleven detectors give 660 evaluations and 1,980 group summaries. The 30 primary experiments retain one initial repeat. Overall AUOSCR is the primary endpoint. Easy, Hard, Easy minus Hard and per-class proximity analyses are secondary. The pretrained SigLIP 2 reference is reported separately because external image-text pretraining may have exposed it to unknown classes.

Within each matched architecture, seed, view and detector, report the second condition minus the first for all six approved comparisons. Prioritize E3 versus E4 for geometry-matched background removal. E1 versus E4 includes framing and geometry effects. E4 versus E5 tests the training background signal under common label-independent views. Report Hard AUOSCR, AUROC and rejection, plus the change in each Easy minus Hard gap. A negative gap change indicates a narrowing difference. Inspect both component scores to distinguish Hard improvement from Easy deterioration. Source bootstrap intervals describe test-sample variation conditional on the trained checkpoints. A single seed provides no estimate of training-seed variability.

The study adapts the semantic difficulty question from [Vaze et al., Open-Set Recognition: a Good Closed-Set Classifier is All You Need?, ICLR 2022, arXiv:2110.06207](https://arxiv.org/abs/2110.06207). It uses the project's own ImageNet partition and WordNet taxonomy. The original SSB dataset has a different construction. Taxonomic proximity and visual similarity measure different properties.

## Execution decisions through 2026-12-29

- **Common validation checkpoint selection (`RD-023`, Option B)**: Shared `selection_condition = "foreground"` across all 6 architectures and `E1`–`E5` (no `E5` class noise, no `unknown_test`); final evaluation retains both `original` and `foreground` views.
- **Sequential single-GPU training queue**. The order is SigLIP 2 → ResNet-50 → ViT → Hiera → ConvNeXt V2 → DINOv3. Each architecture runs E1–E5 at seed 42 for one initial repeat, with matched seeds, automatic resume and best-checkpoint restoration. The queue references the 11 detectors in the current registry.
- **Initialization confirmed**: Both Hiera-Base and DINOv3 ViT-B/16 train from scratch; SigLIP 2 retains pinned pretrained weights + frozen text cache.
- **LR calibration (`RD-014`)**: The three-rate pilot matrix uses known training and foreground known validation.
- **Dimension bucketing & noise atlas**: Measurement-based bucket selection fit strictly on finalized `known_train`, frozen prior to `E5` noise atlas generation and verification.
- **Q8 revision (2026-12-29)**. All 11 optimization stages use early stopping only. The [implementation record](IMPLEMENTATION_RECORD.md) specifies the approved thresholds, grace periods and scheduler continuation. Each condition can stop independently. Queue order uses the sum of estimated stage times for all five conditions, with ties resolved by architecture ID. The draft assumes the last meaningful improvement at the schedule horizon and full patience afterward. The alternative halfway scenario is a sensitivity check.
- **Approval status (2026-12-29)**. All 11 stage optimization configurations, the verified NVMe calibration report, all 6 architecture resource reports, all 55 stage-specific approval bindings (unsigned — `cryptographic_signature: null`), and Q8 budget finalization (`approved=true`, `q8_production_budget_finalized=true`) are finalized externally under `C:/OSR-Training/study/approval_package/` against the clean `main` commit. The final NVMe cleanup requires rebinding all 55 stages after the last push. The consolidated manifest records that commit and the refreshed hashes. **Only explicit launch authorization (`launch_authorized=false`) and any trusted-channel confirmation of `CONSOLIDATED_APPROVAL_MANIFEST.json` remain.**
