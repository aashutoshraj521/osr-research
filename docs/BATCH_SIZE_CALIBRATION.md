# Physical training batch-size calibration

2026-12-28 update, [RD-021](RESEARCH_DECISIONS.md). **Calibration infrastructure implemented (staged in Git-ignored `.cache/pending-patches/batch-calibration/` while Codex deep verification PIDs `58288`/`28384`/`42556` remain active) and bounded provisional real-data GPU diagnostic completed on verified `D:/OSR-Datasets-v1.3-c0`.** **Final NVMe calibration remains blocked** pending verified relocation receipt (`BUG-018`), approved `RD-016` class manifest, matched cohort (with XML check + `BUG-024` integration), frozen bucket bank, `E5` noise atlas, and remediation of newly discovered [`BUG-025`](BUG_TRACKER.md) (non-deterministic CUDA bicubic `pos_embed` backward affecting `E2`–`E5` on 4 stages).

> **PROVISIONAL STATUS**: All throughput, VRAM, DataLoader, and duration numbers below are **provisional** (`provisional: true`, `approved: false`, `measurement: "provisional_real_data_d_hdd_calibration"`). They used `128` real active `known_train` images (`32` classes × `4` distinct sources, `K=700` from unapproved `docs/cand_700k_100uv_200u.json`) read read-only from `D:/OSR-Datasets-v1.3-c0` (HDD), real packed `packbits_v1` masks, and verified offline pinned `google/siglip2-base-patch16-224` (`rev 75de2d55...`, text cache fingerprint `678c6bffc065...`). **Zero production configs, recipes, or 30-run registry entries were modified or approved.** See [actual hardware profile](HARDWARE_PROFILE.md).

## Current recipe audit and provisional real-data diagnostic (224×224, `K=700`, RTX 4000 Ada 20 GB)

`B = b × a` denotes effective optimizer batch size (`b` source-image exposures, `a` accumulated microbatches). Each candidate ran a fresh disposable model/optimizer/scaler/scheduler/RNG with `2` warmup + `3` timed complete accumulated optimizer updates (CUDA synchronized, `0` AMP overflows, finite loss & grads). All values remain retained pending final NVMe bucketed calibration and researcher approval.

| Architecture / stage | Retained `b×a=B` | Precision | Provisional `b×a` (heuristic) | Baseline img/s | Provisional img/s (Δ) | Peak alloc / res (MiB) | Total VRAM headroom | Opt state (MiB) | `256×384` probe | Review / approval status |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| `resnet50:train` | `32×8=256` (`512`/`1024`) | auto (BF16) | `32×8` (retain) | `456.86` | `456.86` (`+0.0%`) | `1,784 / 1,950` | `83.9%` | `95.1` | `b=32`: `236.60` img/s, `3,604 MiB` (`75.8%`) | Provisional; retain `32` (fastest of `16–128`, preserves BatchNorm & schedule) |
| `vit:supcon_stage1` | `32×4=128` (`8×4`) | BF16 | `16×8` raw (`32×4` rec.) | `118.28` | `116.16` (`-1.8%`) | `1,877 / 2,078` | `83.3%` | `659.8` | **ERROR [`BUG-025`](BUG_TRACKER.md)** (`bicubic_aa` bwd) | **Retain `32×4` (`8×4`)**: preserves `64×64` SupCon matrix (objective change needs approval) |
| `vit:linear_probe` | `128×1=128` | BF16 | `64×2` (`128×1` alt.) | `811.51` | `795.84` (`-1.9%`) | `772 / 882` | `89.1%` | `4.1` | `b=128`: `418.44` img/s, `2,266 MiB` (`82.3%`) | Provisional; `128×1` (`1,304 MiB`, `87.0%`) or `64×2` within 2% |
| `hiera:mae_pretrain` | `32×4=128` | BF16 | `128×1` | `153.65` | `256.02` (`+66.6%`) | `8,728 / 9,272` | `48.1%` | `657.9` | **ERROR [`BUG-025`](BUG_TRACKER.md)** (`bicubic` bwd) | Provisional; strong gain at `224²`, re-check max-area buckets post-`BUG-025` |
| `hiera:finetune` | `32×4=128` | BF16 | `64×2` | `166.36` | `179.26` (`+7.8%`) | `7,963 / 8,422` | `52.3%` | `391.3` | **ERROR [`BUG-025`](BUG_TRACKER.md)** (`bicubic` bwd) | Provisional; `b=128` dropped to `172.38` img/s (`15,664 MiB`, `16.9%` hr) |
| `dinov3:ssl` | `4×8=32` | FP32 | `16×2` | `11.87` | `22.83` (`+92.3%`) | `2,760 / 3,072` | `78.4%` | `701.6` | n/a (`2×224+4×96` RoPE) | Provisional; KoLeo depends on physical `b` — **requires researcher review** |
| `dinov3:gram` | `4×8=32` | FP32 | `16×2` | `8.02` | `11.65` (`+45.1%`) | `3,611 / 4,084` | `73.4%` | `701.6` | n/a (`+2×448` anchor) | Provisional; KoLeo depends on physical `b` — **requires researcher review** |
| `dinov3:linear_probe` | `16×1=16` | FP32 | `16×1` (locked) | `243.82` | `243.82` (`+0.0%`) | `520 / 634` | `90.3%` | `4.1` | `b=16`: `118.03` img/s, `864 MiB` (`89.1%`) | Provisional; no accumulation in current `dinov3/linear.py` loop |
| `convnextv2:fcmae_pretrain` | `32×4=128` | BF16 | `16×8` | `49.93` | `52.49` (`+5.1%`) | `5,863 / 6,236` | `62.9%` | `701.3` | `b=16`: `26.34` (`42.7%`); **`b=32`: `19,142 MiB` (`-0.1%`)** | Provisional; `b=16` beats `b=32` and prevents `256×384` WDDM spillover; `b=128` paged (`37,274 MiB`, `5.52` img/s) |
| `convnextv2:finetune` | `32×4=128` | BF16 | `16×8` | `63.45` | `68.96` (`+8.7%`) | `5,191 / 5,392` | `67.0%` | `674.5` | `b=16`: `33.09` (`50.6%`); `b=32`: `33.60` (`16.8%`) | Provisional; agrees with pretrain on `b=16` (shared `runtime` keys); `b=128` paged (`31,054 MiB`, `10.86` img/s) |
| `siglip2:finetune` | `8×4=32` | auto (BF16) | `32×1` | `61.48` | `145.49` (`+136.6%`) | `3,680 / 3,946` | `74.1%` | `708.7` | **ERROR [`BUG-025`](BUG_TRACKER.md)** (`bicubic` bwd) | Provisional; exact same `B=32`, no BN/SupCon/KoLeo — strongest risk-free speedup |

Sources: `configs/resnet50_adaptive.json`, `configs/recipes/{vit_supcon,hiera_mae,convnextv2}_pilot.json`, `configs/{dinov3,siglip2,optimization_policies,experiment_registry}.json`. ResNet epochs 1–48 use `B=256` including warmup, 49–62 `B=512`, 63–90 `B=1024`. Full bounded candidate sweep covered `[16,32,64,128]` for `resnet50`/`vit:supcon`/`hiera`/`convnextv2`, `[32,64,128]` for `vit:linear_probe`, `[2,4,8,16,32]` for `dinov3:ssl`/`gram`, `[16]` for `dinov3:linear_probe`, and `[4,8,16,32]` for `siglip2:finetune` (machine-readable report: `.cache/pending-patches/batch-calibration/provisional_batch_calibration_report.json`, SHA-256 `c198110457f633c79a2bb321df1e1b9947afdb9dca6a491f008a30c165c9f9d8`). Note `dinov3:ssl`/`gram` `b=32` were `23.10`/`11.75` img/s (`+1.2%`/`+0.9%` over `b=16`), so the 5%-tie smaller-batch rule selected `b=16`.

## Provisional DataLoader pipeline benchmark (Windows `spawn`, real `D:` JPEGs, `batch_size=32`)

| `num_workers` | `pin_memory` | `persistent_workers` | `prefetch_factor` | `non_blocking` | Steady img/s | Cold 1st-batch wait | Steady median wait | Median H2D |
| ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `0` | `False` | `False` | `None` | `False` | `120.6` | `0.349 s` | `215.21 ms` | `7.35 ms` |
| `0` | `True` | `False` | `None` | `False` | `110.4` | `0.435 s` | `244.47 ms` | `6.48 ms` |
| `0` | `True` | `False` | `None` | `True` | `114.5` | `0.306 s` | `255.64 ms` | `6.16 ms` |
| `2` | `True` | `False` | `2` | `True` | `5.6` | `21.120 s` | `41.18 ms` | `6.06 ms` |
| `2` | `True` | `True` | `2` | `True` | `148.1` | `21.787 s` | `14.00 ms` | `6.20 ms` |
| `2` | `True` | `True` | `4` | `True` | `148.1` | `21.152 s` | `0.28 ms` | `6.25 ms` |
| `4` | `True` | `False` | `2` | `True` | `2.9` | `42.957 s` | `0.22 ms` | `6.11 ms` |
| `4` | `True` | `True` | `2` | `True` | `319.5` | `40.778 s` | `0.12 ms` | `5.88 ms` |
| **`4`** | **`True`** | **`True`** | **`4`** | **`True`** | **`424.9`** | **`27.726 s`** | **`0.14 ms`** | **`0.83 ms`** |
| `4` | `False` | `True` | `2` | `False` | `270.0` | `28.801 s` | `6.71 ms` | `17.50 ms` |

**Key Windows finding ([`BUG-026`](BUG_TRACKER.md))**: Setting `num_workers > 0` **without** `persistent_workers=True` destroys throughput (`2.9–5.6 img/s` per epoch due to `21–43 s` Windows `spawn` startup). Current trainers do not pass `persistent_workers` or `prefetch_factor`. Recommended provisional DataLoader config (to re-sweep across `0, 2, 4, 8, 12, 16` workers on NVMe post-migration): `num_workers >= 4` with `persistent_workers=True`, `prefetch_factor=4`, `pin_memory=True`, `non_blocking=True` (`424.9 img/s`, `3.7×` faster than `nw=0` `114.5 img/s`).

## Provisional training duration estimates (compute-only, `known_train = 412,594` post-`BUG-024`)

Excludes validation, checkpoint I/O, OSR feature export, and HDD→NVMe variance. Step-based configs reflect current short pilot step budgets (not full 10-epoch ImageNet runs).

| Stage | Configured budget | Exposures (1 cond.) | Baseline 1c (h) | Selected 1c (h) | Selected 5c (h) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `resnet50:train` | `90` epochs | `37,133,460` | `22.58` | `22.58` | `112.89` | Full configured epoch count |
| `vit:supcon_stage1` | `10` epochs | `4,125,940` | `9.69` | `9.87`\* | `49.33`\* | \*`32×4` baseline (`9.69 h`, `48.45 h` 5c) recommended over heuristic `16×8` |
| `vit:linear_probe` | `10` epochs | `4,125,940` | `1.41` | `1.44` | `7.20` | Full configured epoch count (`128×1` gives `1.41 h` / `7.06 h`) |
| `hiera:mae_pretrain` | `10` epochs | `4,125,940` | `7.46` | `4.48` | `22.38` | Full configured epoch count |
| `hiera:finetune` | `10` epochs | `4,125,940` | `6.89` | `6.39` | `31.97` | Full configured epoch count |
| `dinov3:ssl` | `1,000` steps | `32,000` | `0.75` | `0.39` | `1.95` | Pilot steps (10 full epochs at `22.83` img/s ≈ **`50.21 h` / cond.**) |
| `dinov3:gram` | `250` steps | `8,000` | `0.28` | `0.19` | `0.95` | Pilot steps (10 full epochs at `11.65` img/s ≈ **`98.41 h` / cond.**) |
| `dinov3:linear_probe` | `10` epochs | `4,125,940` | `4.70` | `4.70` | `23.50` | Full configured epoch count |
| `convnextv2:fcmae_pretrain` | `10,000` steps | `1,280,000` | `7.12` | `6.77` | `33.87` | Pilot steps (10 full epochs at `52.49` img/s ≈ **`21.84 h` / cond.**) |
| `convnextv2:finetune` | `10,000` steps | `1,280,000` | `5.60` | `5.16` | `25.78` | Pilot steps (10 full epochs at `68.96` img/s ≈ **`16.62 h` / cond.**) |
| `siglip2:finetune` | `10` epochs | `4,125,940` | `18.64` | `7.88` | `39.39` | Full configured epoch count |
| **Total (30 primary runs, configured budgets)** | — | — | **`425.60 h`** (5c) | — | **`349.21 h`** | **`-76.38 h` (`-17.9%`)** compute-only savings (`-53.8 h` SigLIP 2, `-17.4 h` Hiera, `-4.0 h` ConvNeXt V2) |

## Items requiring researcher review before any recipe change

1. **`BUG-025` remediation policy** (blocks `E2`–`E5` training on `vit:supcon_stage1`, `hiera:mae_pretrain`, `hiera:finetune`, `siglip2:finetune`): choose between deterministic `bilinear` `pos_embed` interpolation, caching interpolated `pos_embed` / CPU fallback, or `torch.use_deterministic_algorithms(True, warn_only=True)` for upsample backward ops.
2. **Objective / statistical changes**: retain `vit:supcon_stage1` at `32×4` (`8×4`) unless changing `2b×2b` similarity matrix is approved; approve/reject `dinov3:ssl` and `dinov3:gram` `b=4 → b=16` (KoLeo nearest-neighbor distribution depends on physical `b`); confirm full-epoch vs pilot-step budgets for DINOv3 and ConvNeXt V2.
3. **Trainer DataLoader updates**: add `persistent_workers=(workers > 0)` and `prefetch_factor` (plus worker-count tuning post-NVMe) across trainers.
4. **ConvNeXt V2 & SigLIP 2 / Hiera updates**: `convnextv2` `b=16` resolves shared `runtime` cleanly while avoiding `256×384` WDDM spillover; `siglip2` `b=32` preserves exact `B=32`.

## Staged reusable infrastructure and post-NVMe execution procedure

Because Codex verification (`PIDs 58288/28384/42556`) remained active, the new calibration module, CLI, and unit tests are staged durably in Git-ignored `.cache/pending-patches/batch-calibration/` (`SHA256SUMS.json`, `10/10` CPU unit tests PASS in `0.112s`, zero shared `src/`/`scripts/`/`tests/` files modified):

- `calibration.py` (`80,822` B, target `src/experiments/calibration.py`) — 11-stage specs, divisibility/KoLeo/SupCon/linear-loop candidate planner, `select_candidate()` (15–20% headroom + 5%-tie smaller-batch rule), fail-closed `validate_final_gate()`, `validate_for_production_approval()` (rejects `provisional=True`), DataLoader benchmark, duration estimator, read-only `provisional-d` sample loader, and OOM/WDDM-aware measurement engine reusing all actual stage builders/losses/optimizers.
- `calibrate_batch_sizes.py` (`8,563` B, target `scripts/calibrate_batch_sizes.py`) — CLI supporting `--mode provisional-d` and fail-closed `--mode final`.
- `test_batch_calibration.py` (`9,435` B, target `tests/test_batch_calibration.py`) — 10 focused CPU unit tests.
- `provisional_batch_calibration_report.json` (`330,932` B) — complete machine-readable provisional evidence.

## Researcher-approved provisional calibration candidates (`2026-12-28`, non-final)

Approved strictly as **provisional calibration candidates** (not final production settings; final settings require post-NVMe bucketed calibration and `approved: true` sign-off; **`Q8` training budgets remain pending**):

| Stage | Physical batch candidate | Accumulation | Effective batch | Constraint / review note |
| --- | ---: | ---: | ---: | --- |
| `vit:supcon_stage1` | `32` | `4` | `128` | Preserve `8 classes × 4 samples` physical batch composition |
| `vit:linear_probe` | `64–128` | `2–1` | `128` | Choose smaller stable candidate within `5%` on NVMe |
| `hiera:mae_pretrain` | `128` | `1` | `128` | Re-verify max-area rectangular buckets post-`BUG-025` Option A |
| `hiera:finetune` | `64` | `2` | `128` | Re-verify max-area rectangular buckets post-`BUG-025` Option A |
| `dinov3:ssl` | `16` | `2` | `32` | **Explicitly compare `b=4` vs `b=16`** (KoLeo depends on physical `b`) |
| `dinov3:gram` | `16` | `2` | `32` | **Explicitly compare `b=4` vs `b=16`** (KoLeo depends on physical `b`) |
| `dinov3:linear_probe` | `16` | `1` | `16` | No gradient accumulation in current `dinov3/linear.py` loop |
| `convnextv2:fcmae_pretrain` | `16` | `8` | `128` | Avoids `256×384` WDDM spillover |
| `convnextv2:finetune` | `16` | `8` | `128` | Matches pretrain shared `runtime` keys |
| `siglip2:finetune` | `32` | `1` | `32` | Exact `B=32` preserved |
| `resnet50:train` | `32` | `8/16/32` | `256/512/1024` | Adaptive progressive SGD schedule preserved |

**Staged `BUG-025` Option A & `BUG-026` updates (`2026-12-28`, `.cache/pending-patches/q1-q13-staged/`)**:
- `BUG-025` Option A exact differentiable deterministic 1D separable bicubic operator (`src/models/pos_embed.py`) passed live CUDA 2-step optimizer verification (`256×384`, `torch.use_deterministic_algorithms(True)`) across all 4 affected stages (`vit:supcon_stage1`, `hiera:mae_pretrain`, `hiera:finetune`, `siglip2:finetune`), running `6.7× / 10.9× / 94.0× / 5.9×` faster than CPU fallback (`siglip2` parity `0.00e+00`).
- `BUG-026` `worker_loader_kwargs` + `SharedEpoch` (`src/experiments/dataloader.py`) staged across all 6 architectures and verified under Windows `spawn` + `persistent_workers=True`; NVMe worker re-sweep (`0, 2, 4, 8, 12, 16`) awaits migration verification.
- Updated `calibration.py` (`NVME_WORKER_SWEEP = (0, 2, 4, 8, 12, 16)`, `APPROVED_PROVISIONAL_CANDIDATES`, `dinov3` KoLeo `b=4 vs 16` review flag, `POST_EXCLUSION_PROVISIONAL_KNOWN_TRAIN_COUNT = 412,580`) passes `test_batch_calibration.py` `10/10` (`0.055s`).

**What remains blocked** before `--mode final` and recipe approval: (1) Codex verification + `relocation_receipt.json` (`BUG-018`) + `C:/OSR-Training/study/dataset.json`; (2) `BUG-024` patch integration + researcher-approved `RD-016` class manifest + `prepare_cohort.py` (with full XML check); (3) `known_train`-only frozen bucket bank + `E5` noise atlas; (4) `BUG-025` fix; (5) post-NVMe full `1..128` sweep across representative frequent + max-area rectangular buckets from the frozen bank, full `0, 2, 4, 8, 12, 16` worker sweep, and `approved: true` researcher sign-off (`scripts/run_study.py::_verify_resource_report` remains untouched).


## Final NVMe 11-stage × 4-bucket & `0..16`-worker calibration results (`2026-12-28`, `approved: false`)

Executed on verified NVMe storage (`C:/OSR-Training/study/dataset.json`, `relocation_receipt.json` `c254bb48...` tied to Codex `5424b79` `deep=True` snapshot `58539998...`, approved `RD-016` manifest `fc6b0160...`, `K=8` frozen bank `51d03205...`, `E5` noise atlas `415571e1...`, `128` real `known_train` images `32×4`, `K=700`, `2` warmup + `3` timed full accumulated updates). Machine-readable report: `C:/OSR-Training/study/final_nvme_batch_calibration_report.json` (`SHA-256: 1d60223f13e289b2b47233f83a52486266fbb4d8b662c4920a0d0a270de64ca2`, `provisional: false, approved: false`, `dataset-receipt.json` from `validate_training_data.py` remains pending before `run_study.py --execute`).

**Zero OOMs, zero AMP overflows, zero WDDM paging, and zero `BUG-025` failures across all 11 stages × 4 buckets (`224×224` baseline, `192×256` #1 frequent `111,099` samples, `160×320` max-area `51,200` px, `96×512` extreme `5.33:1`).**

| Stage | `224×224` (img/s, MiB, hr) | `192×256` (#1 freq.) | `160×320` (max area) | `96×512` (extreme AR) | Recommended `b×a=B` (pending approval) |
| --- | --- | --- | --- | --- | --- |
| `resnet50:train` | `b32`: `455.92`, `1,950`, `83.7%` | `b32`: `458.06`, `1,884`, `84.0%` | `b32`: `441.54`, `1,984`, `83.5%` | `b16`: `416.43` (`b32`: `395.54`) | **`32×8=256`** (`512/1024`) |
| `vit:supcon_stage1` | `b32`: `117.69`, `2,380`, `81.5%` | `b32`: `119.47` (`b16`: `115.61`) | `b32`: `114.78` (`b16`: `113.95`) | `b32`: `120.98` (`b16`: `117.20`) | **`32×4=128`** (`8×4` preserved) |
| `vit:linear_probe` | `b64`: `852.27` (`b128`: `887.74`) | `b64`: `876.70` (`b128`: `894.43`) | `b64`: `850.31` (`b128`: `884.48`) | `b64`: `891.91` (`b128`: `909.57`) | **`64×2=128`** (5%-tie rule) |
| `hiera:mae_pretrain` | `b64`: `291.85` (`b128`: `289.53`) | `b64`: `301.28` (`b128`: `288.79`) | `b128`: `283.45` (`b64`: `260.63`) | `b64`: `301.07` (`b128`: `292.90`) | **`64×2=128`** (`65.8–67.0%` hr vs `47.5%`) |
| `hiera:finetune` | `b64`: `171.23`, `8,422`, `51.9%` | `b64`: `174.73`, `8,162`, `53.2%` | `b64`: `165.87`, `8,266`, `52.7%` | `b64`: `179.87`, `8,162`, `53.2%` | **`64×2=128`** (`b128` drops to `15.3–18.8%` hr) |
| `dinov3:ssl` | `b16`: `23.67` (`b4`: `15.08`, `+56.9%`) | `b16`: `23.99` (`b4`: `15.66`) | `b16`: `22.99` (`b4`: `15.14`) | `b32`: `22.06` (`b16`: `20.41`) | **`16×2=32`\* (`b4 vs 16` KoLeo)** |
| `dinov3:gram` | `b16`: `11.22` (`b4`: `6.00`, `+87.0%`; `b32`: `11.89`) | `b16`: `11.24` (`b32`: `12.06`) | `b16`: `11.99` (`b32`: `11.80`) | `b16`: `12.39` (`b32`: `12.21`) | **`16×2=32`\* (`b4 vs 16` KoLeo)** |
| `dinov3:linear_probe` | `b16`: `237.61`, `646`, `89.9%` | `b16`: `251.52`, `646`, `89.9%` | `b16`: `237.23`, `648`, `89.9%` | `b16`: `248.56`, `646`, `89.9%` | **`16×1=16`** (locked) |
| `convnextv2:fcmae_pretrain` | `b16`: `54.79` (`b8`: `54.10`, `b32`: `48.44`) | `b32`: `51.59` (`b16`: `48.17`, `b8`: `29.56`) | `b16`: `54.10` (`b32`: `49.78`) | `b16`: `57.50` (`b32`: `52.69`) | **`16×8=128`** (shared w/ FT, `>62%` hr) |
| `convnextv2:finetune` | `b16`: `68.70` (`b32`: `69.59`) | `b16`: `77.53` (`b32`: `70.34`) | `b16`: `72.68` (`b32`: `67.22`) | `b16`: `76.83` (`b32`: `70.23`) | **`16×8=128`** (`66.6–67.8%` hr) |
| `siglip2:finetune` | `b16`: `173.80` (`b32`: `178.28`) | `b16`: `189.23` (`b32`: `196.82`) | `b32`: `186.78` (`b16`: `169.32`) | `b16`: `186.00` (`b32`: `179.56`) | **`16×2=32` or `32×1=32`** (`>73%` hr) |

### NVMe DataLoader sweep (`batch_size=32`, Windows `spawn`, `14` compact configs)

| `num_workers` | `pin_memory` | `persistent_workers` | `prefetch_factor` | Steady wait (ms) | Median H2D (ms) | Steady img/s (`32/(wait+H2D)`) | Total img/s (incl. one-time spawn) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `0` | `False` | `False` | `None` | `120.90` | `2.18` | `260.0` | `215.37` |
| `0` | `True` | `False` | `None` | `132.68` | `1.15` | `239.1` | `212.28` |
| `2` | `True` | `True` | `2` | `0.13` | `7.85` | `4,008.3` | `11.46` |
| **`4`** | **`True`** | **`True`** | **`2`** | **`0.12`** | **`7.10`** | **`4,431.3`** | `3.73` |
| `4` | `True` | `True` | `4` | `0.16` | `7.69` | `4,072.5` | `3.73` |
| `4` | `False` | `True` | `4` | `0.34` | `19.99` | `1,574.5` | `3.19` |
| `4` | `True` | `False` | `2` | `0.08` | `8.64` | `3,667.3` | `3.33` |
| `8` | `True` | `True` | `4` | `0.12` | `7.21` | `4,362.9` | `1.88` |
| `12` | `True` | `True` | `4` | `0.13` | `7.62` | `4,130.7` | `1.38` |
| `16` | `True` | `True` | `2` | `0.14` | `7.24` | `4,337.8` | `0.94` |

*(Note: `total_tps` includes the one-time Windows `spawn` startup inside `iter(loader)` across only 4 batches; with `persistent_workers=True`, workers spawn once per run, so steady-state throughput governs epochs. `nw=4, pin=True, persistent_workers=True, prefetch_factor=2, non_blocking=True` delivers peak `4,431.3 img/s` steady with minimal RAM/spawn overhead — `2.8×` faster H2D than `pin_memory=False` and `5×` faster than `vit:linear_probe`'s `894 img/s` peak.)*
