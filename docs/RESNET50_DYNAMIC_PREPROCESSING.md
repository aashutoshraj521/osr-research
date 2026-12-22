# Dynamic ResNet-50 preprocessing v2

The initial study has five training profiles, `RESNET-E1-v2` through `RESNET-E5-v2`. The historical eight-shape candidate below supports software verification. A real-data pilot requires the native extraction artifacts, approval of the OSR cohort, a frozen bank, published noise atlases, and a verified runtime budget. [Approved experiment](EXPERIMENT_PLAN.md) · [Native reader contract](DATASET_CARD.md)

## Execution

- [Dynamic renderer](../src/experiments/dynamic.py) uses the existing 256-to-224 E1 crop, uniform E2 fit, and one aligned foreground geometry for E3–E5. The mask-aware resize uses area or bilinear interpolation as appropriate, with exact copies at unchanged dimensions. If an extreme resize leaves every positive mask weight below the adaptive cutoff, it retains the maximum-coverage pixel using its actual foreground weight.
- [ResNet-50 dataset](../src/resnet50/data.py) reads the original plus the packed PNG/mask where required. It strips the legacy schema 1.2.0 border, verifies E3 source RGB against the stored foreground in the original rectangle, keeps original files shared across repeated exposures and routes buckets from dimensions.
- [Atlas implementation](../src/experiments/atlas.py) binds lossless centered binary RGB PNGs to the frozen bank hash, master seed and approved known-class set. File and RGB hashes, WNID seeds and full regeneration are checked before use. Existing exploratory top-left assets belong to the earlier generator configuration. Any production v2 atlas requires its own new directory.
- [Runner](models/RESNET50.md) keeps the standard V1.5 network, paired initialization, epoch checkpoints, adaptive pooling, and 2,048-dimensional native vectors. Determine fit, selection and calibration on the approved deterministic reference view. Evaluate both common views with identical calibration evidence. The foreground view uses annotation-guided localization. Dynamic background probes report separately. The legacy pair keeps its own profile identifiers and metrics.

Training draws derive from master seed 42, source and instance identity, paired repeat and epoch. The operation order and foreground contrast reference are shared. All seven real v1.2 smoke instances passed exact E3–E5 pixel and mask equality over eight epochs before and after normalization. Background fill and external padding checks passed. Synthetic software fixtures cover genuine black, single-pixel and thin-component cases. The real smoke sample contained zero components under the historical small/thin audit thresholds.

E4's raw black background normalizes to `-mean / std` per channel.

## Measured bucket analysis

The input area constraint was 50,176 pixels ±5% with sides aligned to 32 and bounded to 64–512. The grid has nine feasible shapes. Requested counts 16, 32 and 64 cap at nine, with a single measurement for that feasible maximum. The faster fitting procedure weights E2 and E3–E5 geometry equally. Each family divides its weight equally among WNIDs, then sources within WNIDs, then rows within each source. Routing uses dimensions only. The analysis used 523,115 historical original photographs and 592,214 XML boxes. The boxes are proxies for foreground geometry. The optimizer makes local improvements with full-population measurement.

| Actual shapes | Weighted mean pad | Original mean / aggregate pad | XML box mean / aggregate pad | XML box median / p90 / p95 / p99 | Fit time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 9.84% | 5.88% / 5.89% | 14.48% / 14.49% | 9.77% / 37.50% / 51.88% / 75.00% | 0.78 s |
| 8 | 7.14% | 5.55% / 5.55% | 8.91% / 8.90% | 8.20% / 16.15% / 17.71% / 39.84% | 0.99 s |
| 9 | 7.02% | 5.54% / 5.55% | 8.60% / 8.60% | 8.20% / 15.89% / 17.50% / 24.22% | 1.05 s |

Historical selection used an illustrative 98% utilization floor and chose the smallest bank within 0.25 percentage points of the best weighted mean. Eight meets that rule. Nine reduces XML-box tail padding materially, so p99 and the extreme-shape population deserve review on actual tight rectangles. At eight, mean original content occupancy was 94.45% and the observed box extremes had 93.75–96.88% padding. Scaling the pinned TorchVision 4.089-GFLOP reference by mean input area gives about 4.02 GFLOPs for originals and 4.06 GFLOPs for boxes. Seven actual smoke foregrounds occupied 53.23% of their bucket canvas on average. Per-bucket populations and all tail metrics are in the external report.

Historical repeat-per-instance plans at physical size 32 and 256 exposures per update used the same 592,214 exposures and 2,314 optimizer updates in each condition (2,313 × 256 plus 86). Original source weight ranged from one to 17 exposures. Full batches stay together and bucket tails go last. A tail batch can be divided at a shared optimizer boundary. For the historical eight-shape case, epoch 0 gave:

| Condition | Full physical batches | Partial physical batches | Singletons | Mean distinct classes per bucket-sampler batch |
| --- | ---: | ---: | ---: | ---: |
| E1 | 18,506 | 1 | 0 | 31.47 |
| E2 | 18,503 | 9 | 1 | 31.36 |
| E3–E5 each | 18,501 | 9 | 0 | 31.06 |

The physical BatchNorm count is separate from the accumulated exposure budget. Singleton forwards keep trainable affine parameters and use running BatchNorm statistics. All samples contribute to the summed loss, divided by the configured exposure budget even at the final short update. The eight-shape buckets contained 107–1,000 original WNIDs and 529–1,000 box WNIDs. Pre-grouping utilization was at least 99.97%.

## Resampling, noise and resource verification

The historical seven-instance mask-aware result reproduced foreground error MAE **9.3235** with zero measured background bleed. Routing those instances to the eight-shape candidate gave MAE **9.6484** and zero measured bleed. The aligned premultiplied resampling preserves explicit foreground membership and avoids treating black RGB as a mask. These measurements are limited to the smoke inputs.

All 1,000 canonical WNID patterns were generated twice in memory at 384 × 512 with zero seed or pixel-pattern collisions and identical manifests. Isolated PNG tests checked file corruption, stored-pixel integrity, exact odd/even center overlap and known-class activation. Center coordinates start at `-floor(n/2)` independently on both axes.

The read-only smoke run averaged 12.09 ms per original decode plus foreground/mask read and integrity checks. Median CPU render plus normalization was 4.93, 3.96, 10.79, 7.62 and 9.32 ms for E1–E5. On RTX 4000 Ada, 12 warmed FP32 forward measurements per shape at physical B=1 had medians 5.15–8.00 ms and 11.24–11.31 MB incremental allocated memory. At B=8, medians were 5.98–7.38 ms and incremental allocation 81.85–88.40 MB. Observed `layer4` grids included 3 × 16, 4 × 12, 5 × 10, 6 × 8 and their measured transposes, plus 7 × 7. This is consistent with stride 32. Sides of 64 or greater guarantee more than one normalization observation per channel even at the narrowest end of the grid. These are inference timings with repeated real smoke inputs, excluding training workspace and transfer time.

## Reproduction and launch boundary

```powershell
$py = '..\test research\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'src;tests'
$a = 'D:/OSR-Datasets-v1.2-analysis'
& $py -B scripts/analyze_resnet50_buckets.py explore --sources "$a/train_eligible_sources.parquet" --boxes "$a/train_eligible_boxes.parquet" --output "$a/resnet50_dynamic_v2_bucket_analysis.json"
& $py -B scripts/verify_resnet50_dynamic.py --smoke D:/OSR-Datasets-v1.2/smoke-v1.2 --analysis "$a/resnet50_dynamic_v2_bucket_analysis.json" --prior-resampling "$a/smoke_v1_2_resampling_audit.json" --devkit D:/OSR-Datasets/devkit/data/meta.mat --device cuda:0 --output "$a/resnet50_dynamic_v2_verification.json"
& $py -B -m unittest test_resnet50_dynamic test_resnet50 test_experiments_e1_e5 test_geometry_and_bucketing test_production_approval -v
& $py -B scripts/regression.py --config D:/osr_v12.yaml --read-only
```

The focused suite passed 41 tests in 32.192 s, exit 0. The baseline reproduced the existing ResNet-50 semantic export error. After the shared export provenance fix, the legacy evaluation and feature artifacts passed semantic comparison, and the new E5 profile exported a deterministic foreground reference with 2,048 features without opening a class atlas. Legacy and dynamic software fixtures verified exact checkpoint resume. Historical preprocessing regression passed seven instances and one diagnostic replay. Inputs preflight also passed with 544,546 training and 50,000 validation XMLs.

The local acquisition manifest records the completed training tar at 147,897,477,120 bytes, 70,524 pieces and SHA-256 `b08200a27a8e34218a0e58fde36b0fe8f73bc377f4acea2d91602057c3ca45bb`. The validation tar is 6,744,924,160 bytes, 3,217 pieces and SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`. The download writer lock was free and D had 831,666,524,160 bytes free at the runtime check. [Verified acquisition](DATASET_VERIFICATION_REPORT.md)

The cohort reader can consume a native rectangle projection in the dynamic dataset. The shared production receipt still verifies the exact published schema 1.2.0 because that is the only published writer schema. The separate construction task must wire its versioned native Arrow schema and integrity proof into that receipt and demonstrate parity on the produced real records. Production also needs the known/unknown split, matched distinct-instance cohort, actual foreground bucket fit and atlas publication, and the approved runtime and optimizer budget. [Stage approval](PRODUCTION_APPROVAL.md)

## Adaptive progressive batch-size schedule (`2026-12-22`, implemented & software-verified)

- **Approved policy**: [`configs/resnet50_adaptive.json`](../configs/resnet50_adaptive.json) (`adaptive_progressive_cosine_v1`, v1, checkpoint format `osr-resnet50-adaptive-v1`, `scale_lr: false`) scales effective batch size across inclusive epochs `1–5` (`b=32, A=8, B=256`), `6–48` (`b=32, A=8, B=256`), `49–62` (`b=32, A=16, B=512`), and `63–90` (`b=32, A=32, B=1024`) while preserving `configs/resnet50.json` (`osr-resnet50-v1`) unchanged. Based on Smith et al. (ICLR 2018, https://arxiv.org/abs/1711.00489) and Devarakonda et al. (AdaBatch 2017, https://arxiv.org/abs/1712.02029).
- **Exact cosine-calibrated LR**: `η_adaptive(t) = η_cos(s_ref) × (B_e / 256)` via epoch and sample-exposure progress `s_ref` in [`src/resnet50/schedule.py`](../src/resnet50/schedule.py), matching the fixed-batch schedule bit-for-bit when `B_e = 256`, reaching `0.10000000` at end of warmup (epoch 5), transitioning to `2×` (`0.09815130` vs ref `0.04907565`) at epoch 49 start and `4×` (`0.09787192` vs ref `0.02446798`) at epoch 63 start, and decaying to exact `0.0` at the final update of epoch 90.
- **Theoretical update reduction (historical `N = 592,214` proxy)**: Fixed `B=256` uses `90 × ceil(592,214 / 256) = 90 × 2,314 = 208,260` updates; adaptive uses `48 × 2,314 + 14 × 1,157 + 28 × 579 = 111,072 + 16,198 + 16,212 = 143,482` updates (`64,778` fewer updates = **`31.1044%` reduction**) with identical total exposures (`S_total = 90 × 592,214 = 53,299,260`). **Do not interpret this as a guaranteed 31% wall-clock speedup.**
- **BatchNorm & host-memory constraints**: Gradient accumulation operates sequentially over shape-homogeneous physical micro-batches (`b <= 32`) with singleton-tail `.eval()` protection and AMP overflow buffer restoration (not mathematically identical to a physically larger batch when BatchNorm statistics depend on batch size). Because `optimizer_update` retains group micro-batches for FP16 overflow replay, `B=1024` retains `~588.00 MiB` of float32 images + `49.00 MiB` of `valid` bool masks (`637.00 MiB` at `224×224`-equivalent area, before DataLoader prefetch/overhead) in host RAM.
- **Bank/atlas/approval binding**: Freezing an adaptive bucket bank (`scripts/analyze_resnet50_buckets.py freeze`) preserves geometry selection (`buckets`), records `adaptive_optimizer_plans` per phase and `adaptive_plan_summary`, and writes `training_budget_version` + `batch_schedule_sha256`. Because the bank SHA-256 changes, a newly generated noise atlas and recipe digest are mandatory; `load_bank()` and `validate_bank_training_budget()` fail closed on fixed/adaptive mismatches or tampered digests.
- **Software verification vs empirical validation**: Focused unit tests (`test_resnet50_adaptive`, `test_resnet50`, `test_resnet50_dynamic`, `test_production_approval`, and ConvNeXt V2 `optimizer_update`: **`21/21` PASS**) verify transitions, LR scaling without double scaling, warmup/cosine endpoints, unequal micro-batch & partial-tail gradients, momentum preservation, AMP overflow retry, epoch-boundary resume across transitions, cross-format checkpoint rejection, and bank/atlas/CLI binding. **Empirical benefits for ImageNet-1K and OSR remain unverified**; see the bounded real-data validation plan in [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md).
