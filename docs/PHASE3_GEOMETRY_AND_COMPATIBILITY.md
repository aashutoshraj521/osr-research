# Phase 3 Geometry Statistics, Exploratory Bucketing & Architecture Compatibility Report

This report preserves the prior geometry and compatibility measurements. The initial ResNet-50 study now uses the approved dynamic preprocessing contract and its own stride-32 analysis. [Dynamic ResNet-50 verification](RESNET50_DYNAMIC_PREPROCESSING.md)

**Scope & Status**: Pre-construction descriptive geometry analysis over the verified ImageNet-1K CLS-LOC audit dataset (`523,115` eligible training sources / `592,214` corrected XML target boxes; `49,921` validation sources / `80,364` boxes; `1,000` leaf WNIDs) plus exact tight-foreground decomposition on `D:/OSR-Datasets/smoke-v1.2` (`7` instances from `5` sources). External CSV, Zstd Parquet, JSON, and PNG plots reside outside Git in `D:/OSR-Datasets-v1.2-analysis/`. Final frozen rectangular buckets are **NOT** published or fitted here because the OSR known/unknown partition awaits researcher approval ([experiment plan](EXPERIMENT_PLAN.md)).

---

## 1. Real-Data Source vs. Localized Box & Foreground Geometry

Training and validation distributions are computed strictly separately (`src/experiments/geometry.py`, `scripts/analyze_geometry.py`):

| Metric | Train Sources (`523,115`) | Train Boxes (`592,214`) | Val Sources (`49,921`) | Val Boxes (`80,364`) | Smoke Tight FG (`7`) |
| --- | --- | --- | --- | --- | --- |
| Height mean / median (px) | `388.46 / 375.0` (`p5–p95: 190–500`) | `243.06 / 232.0` (`p5–p95: 53–473`) | `429.47 / 375.0` | `220.18 / 197.0` | `194.43 / 148.0` |
| Width mean / median (px) | `451.17 / 500.0` (`p5–p95: 200–500`) | `269.53 / 253.0` (`p5–p95: 53–499`) | `489.34 / 500.0` | `231.50 / 198.0` | `358.86 / 404.0` |
| Aspect Ratio (`W/H`) mean / median | `1.217 / 1.333` (`p5–p95: 0.67–1.55`) | `1.305 / 1.109` (`p5–p95: 0.42–2.74`) | `1.181 / 1.333` | `1.256 / 1.036` | `2.214 / 2.112` |
| Aspect Ratio std / min–max | `0.364` (`0.09–15.62`) | `1.146` (`0.01–84.71`) | `0.292` (`0.20–5.86`) | `1.219` (`0.02–62.38`) | `0.759` (`0.98–3.58`) |
| `224x224` Square Padding mean / p95 | `26.84% / 38.39%` | `31.79% / 70.09%` | `23.81% / 33.48%` | `32.63% / 73.66%` | `48.53% / 69.73%` |
| Source vs Box Area Ratio mean / median | — | `0.427 / 0.386` | — | `0.307 / 0.207` | — |
| Tight-Rect FG Occupancy (`fg / crop_area`) | — | — | — | — | `56.73%` mean (`50.90%` med) |
| Square Canvas FG Occupancy (`fg / S^2`) | — | — | — | — | `30.68%` mean (`23.25%` med) |

Key findings:
1. Full photographs concentrate near standard camera aspect ratios (`4:3` and `3:2`), causing `26.84%` mean square padding at `224x224`.
2. Localized target boxes span nearly two orders of magnitude wider aspect spread (`std = 1.146`, `p5–p95 = [0.42, 2.74]`), raising square padding to `31.79%` mean (`70.09%` at p95) on train and `32.63%` mean on val.
3. On real `smoke-v1.2` foregrounds, differentiating genuine foreground (`30.68%` of square canvas), internal non-object background inside the tight rectangle (`~25.6k` px mean), and external square padding (`48.55%` of native square canvas) shows that shrinking external padding frees canvas capacity specifically onto the tight object crop (`8.17%` external padding under stride-16 `K=8` buckets raises mean foreground occupancy from `30.68%` to `52.18%`).

---

## 2. Class-Wise Mean Dimension Evaluation

Descriptive 1,000-class aggregation (`evaluate_classwise_mean_dimensions`, `D:/OSR-Datasets-v1.2-analysis/classwise_mean_dimension_analysis_train_{sources,boxes}.csv`):
- **Train Sources (`523,115`)**: Oracle per-class mean dimensions `(H_c, W_c)` reduce mean padding from `26.84%` (`224x224`) to `19.32%` (`7.52` percentage points), with mean intra-class aspect CV `0.267`, `11.90%` of samples still exceeding `35%` padding, and `34.63%` failing in high-dispersion classes (`n04228054 ski`).
- **Train Boxes (`592,214`)**: Oracle per-class mean targets reduce mean padding from `31.79%` to `26.51%` (only **`5.28` pp**), while intra-class aspect CV averages `0.488`, **`28.91%` of boxes exceed `35%` padding** under their own class mean, and **`12.23%` suffer `> 2x` aspect mismatch** (reaching `67.4%–68.5%` >35%-padding failures and `38.9%–53.1%` >2x aspect mismatch in classes such as `n04118776 rule/ruler`, `n03680355 Loafer`, `n04238763 slide rule`, and `n04228054 ski`).
- **Policy Conclusion**: Class labels **MUST NOT** be deployed for bucket routing at inference or evaluation because (a) ground-truth WNIDs are unavailable during OSR inference and cause label leakage, (b) class-homogeneous batches bias BatchNorm/gradient diversity, and (c) intra-class variance defeats single per-class mean targets.

---

## 3. Exploratory Method A / B / C Bucketing Comparison

Prototype parity with `../test research/docs/bucket_fixture.json` verified **exact `0.0` discrepancy** across all 3 methods (`Method A`, `B`, `C`). Below is the exploratory comparison (`~50,176` px budget = `196` `16x16` tokens; fitted strictly on `train` splits and transferred via observable `(H, W)` alone to `val`):

| Dataset | Method & Config (`tol=5%`, `batch=32`) | Buckets `K` | Mean Pad | Agg Pad | p95 Pad | Mean Tokens (`p16`) | Fit Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_sources` (`523,115`) | Method A Square (`224x224`) | 1 | `26.84%` | `26.84%` | `38.39%` | `196.00` | `0.001s` |
| `train_sources` (`523,115`) | Method B K-means (`stride=16`, `K=8`) | 8 | `3.24%` | `3.27%` | `8.17%` | `193.78` | `0.117s` |
| `train_sources` (`523,115`) | **Method C Direct Opt (`stride=16`, `K=2`: `256x192, 192x256`)** | 2 | **`7.94%`** | **`7.94%`** | `25.00%` | **`192.00`** | `0.248s` |
| `train_sources` (`523,115`) | Method C Direct Opt (`stride=16`, `K=8`) | 8 | **`2.45%`** | **`2.43%`** | `6.62%` | `190.60` | `0.426s` |
| `train_sources` (`523,115`) | Method C Direct Opt (`stride=32`, `K=8`) | 8 | `5.55%` | `5.55%` | `13.02%` | `192.68` | `0.440s` |
| `train_boxes` (`592,214`) | Method A Square (`224x224`) | 1 | `31.79%` | `31.79%` | `70.09%` | `196.00` | `0.001s` |
| `train_boxes` (`592,214`) | Method B K-means (`stride=16`, `K=8`) | 8 | `9.21%` | `9.20%` | `20.00%` | `194.75` | `1.042s` |
| `train_boxes` (`592,214`) | Method C Direct Opt (`stride=16`, `K=8`) | 8 | **`8.24%`** | **`8.22%`** | `20.00%` | `196.22` | `0.626s` |
| `train_boxes` (`592,214`) | Method C Direct Opt (`stride=32`, `K=8`) | 8 | `8.91%` | `8.90%` | `17.71%` | `194.61` | `0.582s` |
| `train_boxes` (`592,214`) | Method C Direct Opt (`stride=16`, `K=16`) | 16 | **`4.63%`** | **`4.62%`** | `11.75%` | `193.42` | `0.934s` |

Trade-offs & complexity:
- **Exact vs Tolerant Budget**: With `area_tolerance=0.0` at `stride=16`, only `224x224`, `112x448`, `448x112` satisfy exact area `50,176` (`26.55%` source padding). A `5%` area tolerance unlocks balanced stride-16/32 geometries (`256x192`, `192x256`, `176x272`, `160x320`, etc.).
- **Compute vs Foreground Capacity**: Matched ~196-token budget keeps per-sample FLOPs approximately unchanged; rectangular bucketing improves efficiency by reallocating pixels from wasted border padding into resampled foreground pixels rather than lowering FLOPs.
- **Complexity & No Global Optimality Claim**: Method C aggregates samples via `O(N log N)` deduplication + `64x40` log-aspect/log-area binning when `n_unique_hw > 1024`, evaluates vectorized `(N_bins x M_candidates)` cost tables, initializes greedily, runs coordinate neighbor + 1-swap refinement, and re-verifies exact full-sample populations (`< 1s` on `592,214` boxes). It finds high-quality local optima without claiming global combinatorial optimality over all `M choose K` subsets.
- **Recommendation (Conditional, Pending Split & Architecture Review)**: `Method C` (`K=4` to `K=8` with `alignment=16` for ViT/DINOv3 or `alignment=32` when shared with ConvNeXt V2/ResNet-50, `area_tolerance=0.05`) outperforms `Method B` across every `K` while running `< 1s` and transferring cleanly to `validation` (`9.11%` val box padding at `K=8`, `0.0%` train-to-val label leakage). `BucketBatchSampler` on `train_boxes K=8` achieves `99.98%` batch utilization (`18,511` batches, `8` partial tail batches including one `B=1` tail on `288x176`, and `100%` class mixing across all multi-sample batches with mean `31.09` unique classes per batch of `32`).

---

## 4. Resampling Boundary Audit & Full-Dataset Cohort Exposure Policies

Measured across **all `7` real `smoke-v1.2` instances** (`D:/OSR-Datasets-v1.2-analysis/smoke_v1_2_resampling_audit.json`, under `Method C` `K=8` targets):
- `standard_rgb_interp`: mean boundary bleed `16.35` MAE (max `18.81`), foreground error `27.62` MAE, `all_e4_e5_foreground_equal=False`.
- `mask_interp`: mean boundary bleed `9.81` MAE (max `18.07`), foreground error `20.75` MAE, `all_e4_e5_foreground_equal=False`.
- `shared_foreground_resampling`: `0.0` bleed, `20.74` MAE boundary darkening, `all_e4_e5_foreground_equal=True` (and drops 1-px thin strokes when mask weight `< 0.5` under downscaling in synthetic torture tests).
- `mask_aware_foreground_resampling` (premultiplied `F * M / w`, area-adaptive thin-object threshold): **`0.0` bleed, `9.32` MAE** (lowest boundary distortion, `100%` thin/small retention, `all_e4_e5_foreground_equal=True`; `review_status=PENDING_RESEARCH_REVIEW`).

Full verified cohort exposure comparison across **`523,115` eligible training sources (`592,214` boxes)** and **`49,921` validation sources (`80,364` boxes)** (`D:/OSR-Datasets-v1.2-analysis/exposure_cohort_comparison.json` and `class_exposure_comparison_{train,val}.csv`):
- **Training Cohort**: `48,860` (`9.34%`) multi-instance sources (`1`–`17` boxes/source; `97.61%` have `<= 2` boxes):
  - `repeat_per_instance`: `592,214` exposures/epoch, max source weight `17x` (mean `1.13x`), class counts `92–1,408` (`15.30x` imbalance ratio, CV `0.270`), full coverage in `1` epoch.
  - `source_balanced_rotation`: `523,115` exposures/epoch, strictly `1x` source weight, class counts `91–1,258` (`13.82x` imbalance ratio, CV `0.236`), requires `17` epochs to cycle every box of the maximally crowded image (`review_status=PENDING_RESEARCH_REVIEW`).
- **Validation Cohort**: `11,700` (`23.44%`) multi-instance sources (`1`–`20` boxes/source): `repeat_per_instance` increases validation class imbalance from `1.16x` (`43–50` sources/class, CV `0.008`) under source-balanced sampling up to `5.50x` (`48–264` boxes/class, CV `0.452`).

Canonical 1,000-WNID noise manifest generated from `D:/OSR-Datasets/devkit/data/meta.mat` at `(224, 224)`: `D:/OSR-Datasets-v1.2-analysis/class_noise_manifest_v1.json` (`canonical_class_count=1,000`, `seed_collision_count=0`, `pattern_collision_count=0`, `duplicate_check_passed=true`).

---

## 5. Six-Architecture Rectangular Compatibility Matrix (`src/experiments/compatibility.py`)

Verified read-only against repository source files (`all_repo_references_verified=True`):

| Architecture | Model ID | Current Code | Adaptable | Divisor / Min HxW | Positional / Window Mechanism | Pooling, Head & Norm | Partial-Batch / FCMAE Notes |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| Standard ViT (`src/standard_vit/*`) | `vit_base_patch16_224` | Fixed `224x224` (`strict_img_size=True`) | Yes (if approved) | `16` / `16x16` | Learned `[1, 197, 768]`; `timm` supports `dynamic_img_size` bicubic pos interp (currently disabled); checkpoints shape-locked | CLS + LayerNorm -> `Linear(768, K)` | No BatchNorm; safe for `B=1`; `O(N^2)` attention tokens |
| Hiera-Base (`src/models/hiera.py`) | `hiera_base_224` | Fixed `224x224` | **No** | `32` / `224x224` | Fixed `[1, 3136, 96]` `pos_embed`, static `Unroll`/`Reroll`, `(8, 8)` `MaskUnitAttention`; no pos interp in `hiera_base_224` | Global mean pool over 49 tokens + LayerNorm -> `Linear(768, K)` | No BatchNorm; shape mismatches crash `Unroll.forward` |
| DINOv3 (`src/models/dinov3.py`) | `dinov3_vitb16` / `vits16` | **Rectangular OK** (backbone; SSL `MultiCrop` & `linear.py` use square configs) | Yes | `16` / `16x16` | No abs pos table; FP32 `AxialRotary` RoPE normalizes any `(H//16, W//16)` grid (`head_dim % 4 == 0`); 100% checkpoint-portable | CLS + LayerNorm -> `Linear(D, K)`; Gram bicubic-aligns grids | Linear probe safe for `B=1`; **SSL `koleo_loss` requires physical `B >= 2`** |
| ConvNeXt V2 + FCMAE (`src/convnextv2/*`) | `convnextv2_base` | **Rectangular OK** | Yes | `32` / `64x64` (`>= 2x2` patches) | Pure 7x7 depthwise + stride-32 convs (no positional tables); 100% portable | Global spatial mean + LayerNorm -> `Linear(1024, K)` | No BatchNorm (GRN + LayerNorm2d); **`FCMAE` handles rectangular `%32` masks**; `epoch_groups()` splits mixed buckets & drops tail `< effective` |
| ResNet-50 V1.5 (`src/models/resnet50.py`) | `resnet50` | **Rectangular OK** | Yes | `1` (`32` rec.) / `33x33` | Pure Conv2d/MaxPool2d (stride 32 cumulative); no positional tables | `AdaptiveAvgPool2d((1, 1))` -> `Linear(2048, K)` | **Uses `BatchNorm2d` throughout**: requires `side >= 33` (`>= 2x2` before pool) and avoids/protects `B=1` partial tail batches! |
| SigLIP 2 Base/16 (`src/models/siglip2.py`) | `siglip2_base_patch16_224` | Fixed `224x224` (`interpolate_pos_encoding=False`) | **No** (for pinned `224` weights) | `16` / `224x224` | Learned 14x14 `position_embedding` (`[196, 768]`, pretrained on `224x224`); MAP cross-attn head + text cosine logits | Multihead Attention Pooling -> unit L2 cosine logits | No BatchNorm; altering input distorts pinned `224x224` checkpoint unless switching to NaFlex |

Note: Acceptance of rectangular tensors by `DINOv3`, `ConvNeXt V2`, or `ResNet-50` does **not** imply equal empirical accuracy without separate validation. Full JSON & per-line upstream `timm`/`torchvision`/`transformers` audit references live in `D:/OSR-Datasets-v1.2-analysis/architecture_compatibility_matrix.{json,md}`.
