# OSR Research — Finalized Experimental Plan (6 Architectures × `E1`–`E5` = 30 Primary Runs)

- **Effective date**: `2026-12-23` (supersedes all previous two-condition architecture-specific plans and standalone supervised/fixed-batch alternatives).
- **Canonical registry**: [`configs/experiment_registry.json`](../configs/experiment_registry.json) / [`src/experiments/study_registry.py`](../src/experiments/study_registry.py) / [`scripts/run_study.py`](../scripts/run_study.py).
- **Universal single-seed initial policy**: **`master_seed = 42`**, **`initial_repeats = 1`** (`2` additional repeats reserved at label seeds `43`/`44` only after explicit researcher authorization; never launched automatically).

---

## 1. Finalized Six-Architecture Matrix (One Pipeline Each, 30 Complete Primary Runs)

Previous two-condition plans (`VIT-E01`/`VIT-E02`, `HIERA-ORIGINAL`/`HIERA-FOREGROUND`, `DINOv3-E1`/`DINOv3-E2`, `CNX-E01`/`CNX-E02`, `SIGLIP2-E01`/`SIGLIP2-E02`, `RESNET-ORIGINAL`/`RESNET-FOREGROUND`), intermediate versioned aliases (`VIT-SUPCON-*`, `HIERA-MAE-*`, `RESNET-E*-v2`), fallback/benchmark ViT entries (`VIT-F01`/`VIT-F02`/`VIT-BENCHMARK`), `dinov3_vits16`, ConvNeXt V2 `standard_fcmae`/`--supervised-only`, and standalone fixed-batch `configs/resnet50.json` are **no longer active** and are blocked from launching primary training.

| # | Architecture | Model ID | Initialization | Sole Active Training Pipeline | Primary Experiments (Seed `42`) | Optimizer | Active Runtime E1–E5 Adapter Status |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 1 | ViT-B/16 | `vit_base_patch16_224` | Scratch | Two-stage SupCon (`supcon_stage1` → `linear_probe`) | `VIT-E1`–`VIT-E5` | AdamW (pilot candidate) | **`E1`–`E5` implemented, CPU-verified** (GPU & data gates pending) |
| 2 | Hiera-Base | `hiera_base_224` | Scratch | Two-stage sparse MAE (`mae_pretrain` → `finetune`) | `HIERA-E1`–`HIERA-E5` | AdamW (pilot candidate) | **`E1`–`E5` implemented, CPU-verified** (GPU & data gates pending) |
| 3 | DINOv3 ViT-B/16 | `dinov3_vitb16` | Scratch (matches §09 & code) | `ssl` → `gram` → `linear_probe` (frozen EMA teacher) | `DINOV3-E1`–`DINOV3-E5` | AdamW (ref preserved; no progressive batching) | **`E1`–`E5` implemented, CPU-verified** (GPU & data gates pending) |
| 4 | ConvNeXt V2-Base | `convnextv2_base` | Scratch | FG-FCMAE (`b=0`, `target_normalization="foreground"`) → `finetune` | `CONVNEXTV2-E1`–`CONVNEXTV2-E5` | AdamW (pilot candidate) | **`E1`–`E5` implemented, CPU-verified** (GPU & data gates pending) |
| 5 | SigLIP 2 Base/16 | `siglip2_base_patch16_224` | Pretrained `75de2d55...` (`sha256: 61292338...`) | Frozen text cache + image-text sigmoid `finetune` (`SIGLIP2-PRETRAINED` inference-only) | `SIGLIP2-E1`–`SIGLIP2-E5` | AdamW (ref preserved; fixed batch) | **`E1`–`E5` implemented, CPU-verified** (GPU & data gates pending) |
| 6 | ResNet-50 V1.5 | `resnet50` (`v1_5`) | Scratch | 90-epoch adaptive progressive SGD (`1–5:256, 6–48:256, 49–62:512, 63–90:1024`) | `RESNET-E1`–`RESNET-E5` | SGD (`mom=0.9`, `wd=1e-4`, `ref_lr=0.1`) | **`E1`–`E5` implemented, CPU-verified** (GPU & data gates pending) |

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

**Ten controlled variables**: (1) source-image cohorts, (2) known/unknown class partitions, (3) object geometry across `E3`–`E5` (and aspect-preserving `E2`), (4) multi-instance `source_image_id` grouping, (5) training sample exposure, (6) architecture and initialization, (7) input resolution policy, (8) optimizer and training budget, (9) OSR scoring methodology (`S01`–`S08`), and (10) common label-independent evaluation conditions.

---

## 4. Finalized Optimizer Configuration (Six-Architecture Summary)

| Architecture | Optimizer | Config / Policy Source | Batch / Schedule Policy | Status |
| --- | --- | --- | --- | --- |
| ViT-B/16 | AdamW | `configs/recipes/vit_supcon_pilot.json` | Optional accum-only (never expands `64×64` sim matrix) | Pilot candidate (unverified) |
| Hiera-Base | AdamW | `configs/recipes/hiera_mae_pilot.json` | Fixed initially; optional experimental | Pilot candidate (unverified) |
| DINOv3 ViT-B/16 | AdamW | `configs/dinov3.json` | Fixed `B=32` SSL/Gram (`B=16` probe); progressive **disabled** | Existing reference preserved |
| ConvNeXt V2-Base | AdamW | `configs/recipes/convnextv2_pilot.json` | Fixed initially; optional experimental | Pilot candidate (unverified) |
| SigLIP 2 Base/16 | AdamW | `configs/siglip2.json` | Fixed `B=32` recommended initial | Existing reference preserved |
| ResNet-50 V1.5 | SGD (`mom=0.9`) | `configs/resnet50_adaptive.json` | **Sole active**: `adaptive_progressive_cosine_v1` (`1–5:256, 6–48:256, 49–62:512, 63–90:1024`, `b=32`) | Approved policy; software-verified; empirical unverified |

### Internal Training Stages & Optimizer Settings (10 Stage Entries)

| Architecture | Internal Stage | Ref. Batch | Peak LR | Weight Decay | Betas / Mom | Warmup | Min LR | Status |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| ViT-B/16 | `supcon_stage1` | `128` (`8×4` phys, `64×64` sim) | `2.5e-4` | `0.05` | `(0.9, 0.999)` | `10%` | `2.5e-6` | Pilot candidate |
| ViT-B/16 | `linear_probe` | `128` | `1.0e-3` | `0.0` | `(0.9, 0.999)` | `5%` | `1.0e-5` | Pilot candidate |
| Hiera-Base | `mae_pretrain` | `128` | `7.5e-5` | `0.05` | `(0.9, 0.95)` | `5%` | `7.5e-7` | Pilot candidate |
| Hiera-Base | `finetune` | `128` | `2.5e-4` | `0.05` | `(0.9, 0.999)` | `5%` | `2.5e-6` | Pilot candidate |
| DINOv3 ViT-B/16 | `ssl` / `gram` | `32` | `1.77e-4` (`0.001×√(32/1024)`) | `0.04 → 0.4` | `(0.9, 0.999)` | `100/1000` | `1.0e-6` | Existing ref |
| DINOv3 ViT-B/16 | `linear_probe` | `16` | `1.0e-3` | `0.0` | `(0.9, 0.999)` | `0` | `0.0` | Existing ref |
| ConvNeXt V2-Base | `fcmae_pretrain` | `128` | `7.5e-5` | `0.05` | `(0.9, 0.95)` | `5%` | `7.5e-7` | Pilot candidate |
| ConvNeXt V2-Base | `finetune` | `128` | `2.5e-4` | `0.05` | `(0.9, 0.999)` | `5%` | `2.5e-6` | Pilot candidate |
| SigLIP 2 Base/16 | `finetune` | `32` | `1.0e-5` | `0.01` | `(0.9, 0.999)` | `1/10 ep` | `1.0e-6` | Existing ref |
| ResNet-50 V1.5 | `train` | `256` (`→512→1024`) | `0.1` (cosine-scaled) | `0.0001` | `mom=0.9` | `5/90 ep` | `0.0` | Sole active adaptive |

> Pilot learning rates marked above are **candidate settings pending post-dataset validation and approval** — never empirically verified optimal values. Any bounded resource/optimization validation run is a readiness activity, not an additional primary training experiment.

---

## 5. Evaluation, Leakage Separation & Controlled Diagnostics

- Primary evaluation uses common label-independent views (`original` and `foreground`) via [`scripts/evaluate_study.py`](../scripts/evaluate_study.py) — **`6 × 5 × 2 = 60` primary model-by-view combinations** (`10` per architecture; `SIGLIP2-PRETRAINED` listed separately and excluded from the `60`) — reusing the **single final trained checkpoint** per experiment and `180` reusable feature exports (`6` slices per checkpoint) across all `8` OSR detectors (`mls`, `energy`, `gaussian`, `mahalanobis`, `gmm`, `costarr`, `euclidean`, `cosine`) plus architecture-specific MSP / SigLIP 2 VLM scores (`max cosine`, `max sigmoid`, `MCM`).
- Detectors fit exclusively on `known_train`; thresholds calibrate exclusively on `known_validation` (`95%` empirical acceptance); `unknown_test` is never used for tuning, calibration, or selection.
- Mandatory diagnostics: `EVAL_ORIGINAL`, `EVAL_BLACK_BG`, `EVAL_INDEPENDENT_NOISE`, `EVAL_UNSEEN_NOISE`, `EVAL_BACKGROUND_ONLY` (diagnostic-only), `EVAL_SWAPPED_NOISE` (diagnostic-only), `EVAL_OCCLUDED` (diagnostic-only), `EVAL_PADDING_SILHOUETTE` (diagnostic-only), and gated `DIAGNOSTIC_ORACLE_KNOWN_NOISE` (`allow_oracle=True`, `primary_metric=False`).

## Approved class partition policy

All 30 primary runs share the researcher-approved RD-016 700/100/200 class policy at seed 42. The [approved manifest](cand_700k_100uv_200u.json) (`approved: true`, `class_lists_sha256: 46fb70a6799d4464c83b7eccc44dca4cb485ed1eef4549aa67616978026fa4d6`) received explicit researcher sign-off on `2026-12-28`. Known training comes from official train; official validation is split by source 50/50 between known validation and known test. Proxy unknown validation is limited to explicitly approved recipe selection and final unknown test classes remain held out. Two equal taxonomic tiers use DAG-safe Wu-Palmer similarity. The six architectures and five conditions retain one initial repeat and 60 primary model/view evaluation cells. Diagnostic probes are inference-only on the final recognition checkpoints.

## Approved `Q1`–`Q7` & `Q9`–`Q13` execution decisions (2026-12-28; `Q8` pending)

- **Common validation checkpoint selection (`RD-023`, Option B)**: Shared `selection_condition = "foreground"` across all 6 architectures and `E1`–`E5` (no `E5` class noise, no `unknown_test`); final evaluation retains both `original` and `foreground` views.
- **Sequential single-GPU training queue (not launched)**: `1. ResNet-50` → `2. ViT` → `3. Hiera` → `4. ConvNeXt V2` → `5. SigLIP 2` → `6. DINOv3` (`E1`–`E5` each, `30` runs, seed `42`, `1` initial repeat, matched seeds within each architecture, automatic resume & best restoration, 8-detector OSR eval).
- **Initialization confirmed**: Both Hiera-Base and DINOv3 ViT-B/16 train from scratch; SigLIP 2 retains pinned pretrained weights + frozen text cache.
- **LR calibration (`RD-014`)**: Bounded `0.5× / 1× / 2×` pilot matrix prepared (AdamW except ResNet-50 SGD, fixed effective batch initially, no `unknown_test`).
- **Dimension bucketing & noise atlas**: Measurement-based bucket selection fit strictly on finalized `known_train`, frozen prior to `E5` noise atlas generation and verification.
- **`Q8` strategy approved (`2026-12-28`, exact numeric budgets pending measured NVMe pilots)**: Stage-specific maximum budgets with early stopping across all 11 stages (`patience=15` classification / SupCon / DINOv3 k-NN, `patience=20` Hiera MAE / ConvNeXt V2 FG-FCMAE; `min_delta=0.001` classification & k-NN, pilot-calibrated loss `min_delta` for SupCon/MAE/FCMAE; common `foreground` validation view). Exact production max epochs/steps, loss `min_delta`, resolved recipe hashes, post-NVMe final calibration/artifact approvals, and launch authorization remain pending.

## Verified NVMe pre-training artifacts & remaining launch gates (2026-12-28)

- All `Q1`–`Q13` software implementations are integrated on `main` (`46/46` focused tests PASS, `run_study.py --validate` & `optimization_policy.py validate-recipes` valid, launch strictly blocked).
- Verified `C:/OSR-Training/study/` hashes: `relocation_receipt.json` `c254bb48...`, `class_split.json` `fc6b0160...` (`class_lists_sha256: 46fb70a6...`), `cohort.csv` `88db0e3f...` (`413,868 / 492,330`), `dataset.json` `5f27b884...`, `K=8` `known_train`-only `bucket_bank.json` `51d03205...`, pixel-verified `E5` `noise_atlas/manifest.json` `415571e1...`, final NVMe calibration `1d60223f...` (`approved: false`), Q8 NVMe budget proposal `3349880c...` (`153.19 h` naive full-epoch pilots, `5,684.65 h` zero-early-stopping upper bound), and `sequential_30run_queue.json` `7d562cda...`.
- The matched dataset receipt is available at `C:/OSR-Training/v1.3-c0/dataset-receipt.json`. Remaining before launching the 30 runs: bounded pilot compute authorization, final Q8 max budgets / loss-scale `min_delta` / DINOv3 KoLeo `b=4 vs 16` / recipe hashes, `approved: true` on NVMe calibration report, and explicit launch authorization.
