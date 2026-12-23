# ResNet-50 V1.5 on Windows

Physical batch calibration remains pending verified dataset construction, NVMe relocation and GPU availability. See the [hardware profile](../HARDWARE_PROFILE.md) and [stage-by-stage calibration plan](../BATCH_SIZE_CALIBRATION.md) for the current recipe values and measurement gates.

## Canonical `RESNET-E1`–`RESNET-E5` (Sole Active Production Pipeline)

Use canonical IDs `RESNET-E1` through `RESNET-E5` (migrated from `RESNET-E1-v2`..`RESNET-E5-v2`; legacy `RESNET-ORIGINAL`/`RESNET-FOREGROUND` and standalone fixed-batch `configs/resnet50.json` were removed on `2026-12-23`). `configs/resnet50_adaptive.json` (`adaptive_progressive_cosine_v1`, `osr-resnet50-adaptive-v1`, `repeats: 1`, `master_seed: 42`) is the **sole active ResNet-50 recipe** — launch via [`scripts/run_study.py`](../../scripts/run_study.py) (`--architecture resnet50` or `--experiment RESNET-E1`). Add a `dynamic` object (`version: 2`, `bucket_bank_sha256`, `noise_atlas_sha256`) to a production copy of `configs/resnet50_adaptive.json`. Stage approvals use `train:RESNET-E1` through `train:RESNET-E5` (no sixth primary condition).

The `freeze` and `atlases` actions of `scripts/analyze_resnet50_buckets.py` require the canonical cohort receipt. For `freeze`, the separately approved JSON binds `schema: 1`, `operation: "resnet50_dynamic_bucket_fit"`, the `dataset` identity, `partition_approved: true` and a `selection` object containing `batch_size`, `minimum_gain` and `minimum_utilization`, plus either `accumulation` (legacy fixed-batch bank) or `batch_schedule` (adaptive bank, optional `accumulation` matching phase 1). Adaptive frozen banks also record `training_budget_version` and `batch_schedule_sha256`; any change to the training budget changes the bank SHA-256 and therefore requires a freshly bound noise atlas and recipe digest rather than reusing stale approvals. Training fails closed if a fixed recipe is paired with an adaptive bank or vice versa.

### Adaptive progressive batch-size recipe (`adaptive_progressive_cosine_v1`)

`configs/resnet50_adaptive.json` keeps ResNet-50 V1.5, SGD (`momentum: 0.9`, `weight_decay: 0.0001`, single optimizer preserving momentum buffers across transitions), `reference_lr: 0.1`, `reference_batch_size: 256`, `epochs: 90`, `warmup_epochs: 5`, and `scale_lr: false` (setting `scale_lr: true` with `batch_schedule` fails closed to prevent double scaling). Predetermined phases use physical micro-batch size `32`: epochs `1–5` (`A=8, B=256`), `6–48` (`A=8, B=256`), `49–62` (`A=16, B=512`), and `63–90` (`A=32, B=1024`). Learning rates follow `η_adaptive(t) = η_cos(s_ref) × (B_e / 256)` where `s_ref` derives from epoch and sample-exposure progress (`src/resnet50/schedule.py`).

- **BatchNorm & accumulation**: Sequential gradient accumulation divides summed cross-entropy losses by the epoch's target effective batch size `B_e` (including the final short dynamic group). BatchNorm continues operating per physical micro-batch with singleton-tail `.eval()` protection and AMP overflow buffer restoration; sequential accumulation is not mathematically identical to a physically larger batch when batch-dependent operations are present.
- **Checkpoints & resume**: Adaptive runs use `osr-resnet50-adaptive-v1` with epoch-boundary recovery only (no mid-epoch resume claimed). Checkpoints record `schedule_identity`, `accumulation_phase`, `next_accumulation_phase`, `target_effective_batch_size`, `cumulative_optimizer_updates`, `reference_step`, `reference_lr`, `current_lr`, `sample_exposures_total`, momentum buffers, deterministic `scheduler` state, scaler, RNG, `budget`, and `provenance`. Fixed (`osr-resnet50-v1`) and adaptive (`osr-resnet50-adaptive-v1`) checkpoints cannot be resumed interchangeably.
- **Host memory & telemetry**: Per-epoch logs report sample-weighted `train_loss`, validation loss/top-1, `effective_batch_size`, `physical_batch_counts`, `reference_lr_start/end`, `actual_lr_start/end`, `planned_optimizer_updates`, `actual_optimizer_updates`, `cumulative_optimizer_updates`, `final_group_size`, `partial_group_sizes`, `amp_overflow_retries`, `grad_norm_stats`, `images_per_second`, `train_seconds`, `epoch_seconds`, `peak_gpu_allocated_bytes`, `max_retained_group_bytes`, and `psutil` host RSS/available bytes when installed. Because `optimizer_update` retains the group's micro-batches for FP16 overflow replay, `B=1024` holds ~`588.00 MiB` of float32 images plus `49.00 MiB` of `valid` bool masks (`637.00 MiB` at `224×224`-equivalent area, before DataLoader prefetch/overhead) in host RAM; measure real host memory before production launch.

```powershell
$python = '..\test research\.venv\Scripts\python.exe'
& $python -B scripts/resnet50.py validate-config --config configs/resnet50_adaptive.json
# Note: the checked-in template omits `dynamic`; a production copy with `dynamic` reports RESNET-E1..RESNET-E5.

# After dataset verification, cohort receipt, and researcher approval JSONs are finalized:
& $python -B scripts/analyze_resnet50_buckets.py freeze --data $study --receipt $receipt `
    --approval $freezeApproval --approval-sha256 $freezeSha `
    --measurements 'D:/OSR-Datasets/studies/resnet50/bucket-measurements-adaptive.json' `
    --output 'D:/OSR-Datasets/studies/resnet50/bucket-bank-adaptive.json'
& $python -B scripts/analyze_resnet50_buckets.py atlases --data $study --receipt $receipt `
    --bank 'D:/OSR-Datasets/studies/resnet50/bucket-bank-adaptive.json' --bank-sha256 $bankSha `
    --output 'D:/OSR-Datasets/studies/resnet50/noise-atlas-adaptive'
& $python -B scripts/resnet50.py validate-config --config $adaptiveDynamicConfig
# Production train / resume (only once stage approvals and resource budget pass):
# & $python -B scripts/resnet50.py train --profile RESNET-E1 --repeat 1 --config $adaptiveDynamicConfig `
#     --data $study --bucket-bank $bank --noise-atlas $atlasManifest --run-dir $runs --device cuda:0 @stageEvidence --authorize-training
# & $python -B scripts/resnet50.py train --profile RESNET-E1 --repeat 1 --config $adaptiveDynamicConfig `
#     --data $study --bucket-bank $bank --noise-atlas $atlasManifest --run-dir $runs --device cuda:0 @stageEvidence --authorize-training --resume
```

Use `evaluate --condition original` or `--condition foreground` with a v2 checkpoint. Both use the study's common known-validation selection for calibration. Feature shards carry the versioned training profile, deterministic reference view and native pooled features. For optional `--dynamic-probes`, supply a JSON list of requests with `mode`, `instance_ids` and optional `options`. Each request has separate diagnostic output. The `EVAL_ORIGINAL` probe uses the aligned natural crop. The primary original view uses the complete photograph. The true-class oracle requires `allow_oracle: true`. [Measured verification and remaining launch gates](../RESNET50_DYNAMIC_PREPROCESSING.md)

## Superseded legacy fixed-batch recipe (removed 2026-12-23)

Historical `configs/resnet50.json` (`osr-resnet50-v1`) and legacy profiles `RESNET-ORIGINAL`/`RESNET-FOREGROUND` were removed from active execution on `2026-12-23` (`RD-017`). Use `RESNET-E1`–`RESNET-E5` with `configs/resnet50_adaptive.json` and [`scripts/run_study.py`](../../scripts/run_study.py) for all production planning, training, and resume operations.

For `evaluate` / `features` examples, substitute `--profile RESNET-E1`..`RESNET-E5` and `--config $adaptiveDynamicConfig` with `--bucket-bank $bank --noise-atlas $atlasManifest`. The model exposes `forward_with_features(images)`, `forward_intermediates(images, pooled=True)` and the last `layer4` bottleneck through `grad_cam_target`. Attribution code should use gradients in evaluation mode. Spatial maps are requested explicitly and omitted from routine feature caches. Evaluation can optionally take `--test-images` pointing to a CSV with `instance_id,image` for a source-matched diagnostic set, with image paths relative to the CSV. Use reviewed background-only or swapped images and retain the diagnostic image digest when reporting results.

## Post-training OSR

The global average-pooled vector feeds the TorchVision classifier. See the [shared scoring runbook](OSR_SCORING.md) for the export commands, `--classifier-parameters`, and production evidence.

## Unified optimization-policy registry note

The sole active ResNet-50 optimization policy (`configs/resnet50_adaptive.json` / `adaptive_progressive_cosine_v1`, `RD-011`/`RD-017`) is indexed read-only in [`configs/optimization_policies.json`](../../configs/optimization_policies.json).

## Universal single-seed policy & orchestration (2026-12-23)

- Active `configs/resnet50_adaptive.json` specifies `seed: 42`, **`repeats: 1`** (initial approved repeat only), `max_supported_repeats: 3`, and `reserved_additional_repeat_seeds: [43, 44]` (requiring explicit researcher authorization; never auto-launched).
- Initial ResNet-50 primary budget: `5` conditions (`RESNET-E1`–`RESNET-E5`) × `1` repeat = **`5` runs × `90` epochs = `450` model-epochs** (`10` primary train-by-test-view evaluation cells).
- Use `scripts/check_resnet50_readiness.py`, `scripts/run_study.py --architecture resnet50` (`--plan` / `--execute`, checkpoint root `{run_root}/resnet50/repeat-{repeat}/RESNET-E{n}`), and `scripts/evaluate_study.py --architecture resnet50` (or `scripts/evaluate_resnet50_study.py`) (`--plan` / `--execute-primary`). See [`docs/RESNET50_VALIDATION_AND_LAUNCH.md`](../RESNET50_VALIDATION_AND_LAUNCH.md).
