# Hiera-Base Two-Stage Sparse Masked Autoencoder (MAE)

Physical batch calibration remains pending verified dataset construction, NVMe relocation and GPU availability. See the [hardware profile](../HARDWARE_PROFILE.md) and [stage-by-stage calibration plan](../BATCH_SIZE_CALIBRATION.md) for the current recipe values and measurement gates.

Runbook for the **sole active** Hiera-Base (`hiera_base_224`) training pipeline: two-stage sparse MAE pretraining + end-to-end supervised fine-tuning (`HIERA-E1`–`HIERA-E5`, migrated from `HIERA-MAE-ORIGINAL`/`HIERA-MAE-FOREGROUND`). Standalone supervised-from-scratch Hiera (`HIERA-ORIGINAL`/`HIERA-FOREGROUND`, `configs/hiera.json`, `scripts/hiera.py`) was removed on `2026-12-23`. All five `E1`–`E5` runtime adapters (`hiera_rectangular_forward`, cached zero-param `Unroll`/`Reroll`, bicubic `pos_embed`/`decoder_pos_embed`, `DynamicHieraMAEDataset`, `--bucket-bank`, `--noise-atlas`, exact `224×224` parity) are implemented and CPU-verified; GPU verification, finalized dataset artifacts, and stage approvals remain pending. Use [`scripts/run_study.py`](../../scripts/run_study.py) and [`scripts/evaluate_study.py`](../../scripts/evaluate_study.py) for unified lifecycle orchestration. HQ-SAM 2 Hiera-Large extraction is completely separate and untouched.

Primary references:
- Ryali et al., *Hiera: A Hierarchical Vision Transformer without the Bells-and-Whistles*, ICML 2023 — https://arxiv.org/abs/2306.00989
- Official Hiera implementation (`facebookresearch/hiera`, Apache 2.0 code license; pretrained weights CC BY-NC 4.0, **not downloaded or used**) — pinned reference commit `b12b842542ee5c757fcfec8c41f6b56fcbe89b65`

## 1. Architecture and Correspondence with Official Hiera MAE

| Component | Official `facebookresearch/hiera` (`b12b8425...`) | This Implementation (`timm==1.0.31`) |
| --- | --- | --- |
| Backbone | Hiera-Base, RGB 224 × 224, random init | Exact `timm` `hiera_base_224` (`pretrained=False`) |
| Stages / dims / depths / heads | 4 stages: `96/192/384/768`, depths `2/3/16/3`, heads `1/2/4/8` | Identical |
| Patch stride & stem | Stride `4`, `Conv2d(3, 96, 7×7, stride=4, pad=3)` → `56²` | Identical |
| Mask unit | `32 × 32` px (`7 × 7 = 49` units), `mask_ratio = 0.60` → `19` kept / `30` masked | Identical (`len_keep = int(49 * (1 - 0.60)) = 19`) |
| `q_pool` & stage grids | `mae_hiera_base_224` uses `q_pool=2` (`pred_stride=16`, `768` scalars, skips stage 3) | **`q_pool=3`** matching `timm` `hiera_base_224` classifier (`56², 28², 14², 7²`; `8×8, 4×4, 2×2, 1×1` per unit; `pred_stride=32`, **`3,072` scalars/unit**) |
| Multi-scale fusion | `Conv2d(dim_s, 768, k=mu_s/mu_final, s=mu_s/mu_final)` + `Identity`, summed → `LayerNorm(768)` | Exact generalization to `q_pool=3` fusing all 4 stages (`8×8, 4×4, 2×2, 1×1` → `768`) + `LayerNorm(768)` |
| Decoder | Width `512`, depth `8` `HieraBlock`s, `16` heads, `mlp_ratio=4.0`, `decoder_pos_embed [1, 49, 512]` | Identical |
| Prediction head | `Linear(512, pred_dim)` | `Linear(512, 3072)` (`32 × 32 × 3` CHW-per-unit order matching `get_pixel_label_2d`) |
| Target normalization | Per-patch mean/var normalization, `eps=1e-6`, MSE on masked units | Identical, **plus approved padding-aware adaptation** (external letterbox padding excluded from stats & loss in FP32) |

### Explicit Adaptation Rationale (`q_pool=3` & Padding Awareness)
1. **Matching `timm==1.0.31` `hiera_base_224` (`q_pool=3`)**: Gives exact 1:1 parameter transfer from Stage 1 MAE into the repository's existing `HieraBase224Classifier` (`56² → 28² → 14² → 7²`, 768-D pooled output) with zero missing/unexpected encoder keys and zero pooling mismatch. (`q_pool=2` remains selectable in `HieraSparseMAE` for official-repo comparison.)
2. **Padding-aware reconstruction**: Unlike unpadded ImageNet crops, our aspect-preserving 224 × 224 letterbox introduces artificial external padding. A runtime Boolean `valid_mask` (derived strictly from geometry, never black RGB values) excludes external padding from target mean, target variance, and MSE loss.
3. **Standard MAE vs ConvNeXt V2 FG-FCMAE**: Hiera uses **standard MAE over all valid image content** (zero foreground loss weighting). Original-image Hiera reconstructs object + natural background; foreground-image Hiera reconstructs object + intentional black background within the stored image extent. Foreground masks are used **strictly for read-only diagnostics**.

## 2. Two-Stage Training Pipeline

- **Stage 1 (`src/hiera_mae/model.py`, `src/hiera_mae/masking.py`, `src/hiera_mae/engine.py`)**:
  - Restricted strictly to `known_train` (`HieraMAEDataset`); zero unknown-test images enter pretraining.
  - Per-instance, per-epoch SHA-256 mask-unit draws (`master_seed: 42`), independent of class label and foreground membership, matched across `HIERA-E1` and `HIERA-E4`.
  - Sparse hierarchical encoder discards masked mask units before transformer blocks (`forward_intermediates(..., mask=keep_mask, output_fmt='NHWC')`). Hidden RGB pixels are zeroed before `PatchEmbed.proj(x * mask)` matching official `facebookresearch/hiera`.
  - FP32 target statistics & MSE loss; records `overall_loss`, `fg_only_mse`, `bg_only_mse`, `masked_fg_fraction`, `bg_only_masked_units`, `zero_variance_units`, and `skipped_empty_padded_units`.
- **Stage 2 (End-to-End Fine-Tuning)**:
  - Verifies completed Stage 1 checkpoint SHA-256 and provenance.
  - Discards decoder, mask tokens, and multi-scale fusion heads.
  - Strictly transfers all encoder parameters (`patch_embed.*`, `pos_embed`, `blocks.*`, plus configurable `encoder_norm → head.norm`) into `HieraBase224Classifier(K)` where `K` comes from the approved known-class mapping.
  - **All encoder stages and classification head remain trainable** (`requires_grad=True`, unlike ViT-SupCon linear probing).
  - Selects best checkpoint by `known_validation` top-1 (ties → earliest epoch); binds `parent_stage1` identity inside every Stage 2 checkpoint.

## 3. Profiles, OSR Integration, and Evaluation

| Profile | Dataset | Training method |
| --- | --- | --- |
| `HIERA-E1` | `ImageNet-BBox` | Sparse MAE (`q_pool=3`, `mask_ratio=0.6`, `224×224` letterbox) + end-to-end CE fine-tuning (implemented & CPU-verified; GPU/data pending) |
| `HIERA-E2` | `ImageNet-BBox` | Stride-32 bucketed aspect-preserved sparse MAE + fine-tuning (implemented & CPU-verified via `--bucket-bank`; GPU/data pending) |
| `HIERA-E3` | `ImageNet-BBox` | Stride-32 tight-rect natural-bg sparse MAE + fine-tuning (implemented & CPU-verified via `--bucket-bank`; GPU/data pending) |
| `HIERA-E4` | `ImageNet-Instance-Foreground` | Stride-32 foreground-on-black sparse MAE + fine-tuning matched to `E3`/`E5` (implemented & CPU-verified via `--bucket-bank`; GPU/data pending) |
| `HIERA-E5` | `ImageNet-Instance-Foreground` | Stride-32 fixed WNID noise-atlas sparse MAE + fine-tuning (implemented & CPU-verified via `--bucket-bank`/`--noise-atlas`; GPU/data pending) |

- Native **768-D pooled classifier features** (`mean_pool_then_layer_norm`) and raw `[B, K]` logits integrate directly with unmodified `src/osr/` (`S01`–`S08`: MLS, Energy, Gaussian, Mahalanobis, GMM, COSTARR, Euclidean centroid, Cosine centroid).
- Four cross-evaluation cells (`orig→orig`, `orig→fg`, `fg→orig`, `fg→fg`) preserve identical held-out source-instance identities and training-matched known-validation threshold transfer.
- **Scientific caution**: Lower reconstruction loss on constant black-background foreground images may simply reflect easier reconstruction of constant pixels and must **not** be interpreted as improved semantic learning.

## 4. Checkpointing and Guarded Future Commands

Run namespace: `<run-root>/hiera_mae/scratch/trial-<NNN>/<profile>/{stage1,stage2}/`.
Separate atomic `epoch-XXXXXX.pt`, `progress.json`, `registry.json`, and `writer.lock` per stage.

```powershell
$py = '.\.venv\Scripts\python.exe'
$study = 'C:/OSR-Training/study'
$recipe = "$study/approved-hiera-mae-recipe.json"
$runRoot = "$study/runs"
$results = "$study/evaluations/hiera-mae"
$dataArgs = @('--data', "$study/dataset.json", '--receipt', "C:/OSR-Training/v1.3-c0/dataset-receipt.json")

& $py -B scripts/hiera_mae.py validate-config --recipe $recipe
& $py -B scripts/hiera_mae.py validate-data @dataArgs
& $py -B scripts/hiera_mae.py initialize @dataArgs --profile HIERA-E1 --trial 0 --run-root $runRoot --recipe $recipe
& $py -B scripts/hiera_mae.py check-readiness @dataArgs --profile HIERA-E1 --trial 0 --run-root $runRoot --recipe $recipe --resources "$study/resources.json" --approval "$study/approval.json" --approval-sha256 '<sha256>' --annotation-policy "$study/annotation-policy.md" --initial-stage1-sha256 '<s1_sha>'

# Production execution requires separate researcher --authorize-training
& $py -B scripts/hiera_mae.py train-stage1 ... --authorize-training
& $py -B scripts/hiera_mae.py resume-stage1 ... --authorize-training
& $py -B scripts/hiera_mae.py train-stage2 ... --authorize-training
& $py -B scripts/hiera_mae.py resume-stage2 ... --authorize-training
& $py -B scripts/hiera_mae.py features @dataArgs --profile HIERA-E1 --trial 0 --run-root $runRoot --condition original --partition known_train --classifier-parameters "$study/scoring/hiera-mae/classifier.zip" --output "$study/scoring/hiera-mae/original-known_train.parquet"
& $py -B scripts/hiera_mae.py cross-evaluate @dataArgs --trial 0 --run-root $runRoot --output $results --semantic --projection pca
& $py -B scripts/hiera_mae.py summarize --evaluations $results --trials 0 --output "$results/summary.json"
# After future authorized repeats 2 and 3 (reserved seeds 43, 44): --trials 0 1 2
```

## 5. Proposed Pilot Optimization Policy, Deferred Verification & Pending Approvals

- **Pilot candidate recipe (unverified — [`configs/recipes/hiera_mae_pilot.json`](../../configs/recipes/hiera_mae_pilot.json), registry [`configs/optimization_policies.json`](../../configs/optimization_policies.json))**:
  - **Stage 1 (Sparse MAE)**: Reference effective batch `128`, peak LR `7.5e-5` (bounded sweep `{3.75e-5, 7.5e-5, 1.5e-4}`), `min_lr = 1%` (`7.5e-7`), AdamW betas `(0.9, 0.95)`, WD `0.05`, ~5% linear warmup. Optional experimental `adamw_progressive_sqrt_v1` (`60/20/20` exposures, fixed `betas`/`eps`, LR-only `sqrt` heuristic — not theoretically equivalent to Malladi et al., NeurIPS 2022) supported via opt-in `batch_scheduler`.
  - **Stage 2 (End-to-end fine-tuning)**: Reference effective batch `128`, peak LR `2.5e-4` (bounded sweep `{1.25e-4, 2.5e-4, 5.0e-4}`), `min_lr = 1%` (`2.5e-6`), AdamW betas `(0.9, 0.999)`, WD `0.05`, ~5% linear warmup.
  - Null template [`configs/hiera_mae_recipe.template.json`](../../configs/hiera_mae_recipe.template.json) remains preserved fail-closed; sparse masking, `q_pool=3`, decoder (`512/8/16`), and padding-aware FP32 objective are unchanged.
- Full-decoder (`depth=8, dim=512, heads=16`) GPU forward/backward, VRAM profiling, throughput assessment, and real-data runs are deferred until production dataset construction frees the GPU.
- Final Stage 1/Stage 2 epochs, learning rates, weight decay, warmup, micro-batch size, accumulation, precision, and training authorization remain pending researcher approval.
- Do not claim exact reproduction of published ImageNet-1K accuracy (`84.5%` in Ryali et al., ICML 2023 uses ImageNet-1K full training, `q_pool=2`, and upstream schedules).
- **Universal single-seed policy (`2026-12-23`)**: `configs/hiera_mae.json` specifies `master_seed: 42`, **`initial_repeats: 1`**, `minimum_supported_paired_trials: 3`, and `reserved_additional_repeat_seeds: [43, 44]`. Only repeat 1 (trial `0`) runs initially; additional trials require separate researcher authorization.
