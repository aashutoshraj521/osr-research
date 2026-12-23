# Scratch DINOv3 on Windows

Physical batch calibration remains pending verified dataset construction, NVMe relocation and GPU availability. See the [hardware profile](../HARDWARE_PROFILE.md) and [stage-by-stage calibration plan](../BATCH_SIZE_CALIBRATION.md) for the current recipe values and measurement gates.

Production training requires the canonical receipt and the researcher’s stage-specific approval digest. Add `production_config` to the paired study JSON and set each named evidence array from the shared contract before using the training commands. [Production training evidence](../PRODUCTION_APPROVAL.md)

Canonical profiles are `DINOV3-E1` through `DINOV3-E5` (migrated from `DINOv3-E1`/`DINOv3-E2`; alternative backbone `dinov3_vits16` was removed on `2026-12-23`). Only scratch `dinov3_vitb16` is retained (authoritative record §09 and code agree on scratch initialization). All five `E1`–`E5` runtime adapters (`DynamicMultiCrop`, `DynamicSSLDataset`, `--bucket-bank`, `--noise-atlas`, `selection_condition` evaluation for `E5`, bucket-homogeneous SSL/Gram/linear loops) are implemented and CPU-verified; GPU verification, finalized dataset artifacts, and stage approvals remain pending. Use [`scripts/run_study.py`](../../scripts/run_study.py) and [`scripts/evaluate_study.py`](../../scripts/evaluate_study.py) for unified lifecycle orchestration. Progressive AdamW batch scheduling stays disabled.

Use the [reviewed matched-cohort specification](CONVNEXTV2.md). Both profiles must use the same config, class mapping and cohort. The command binds them in `dinov3-pair` under the run directories' common parent or under `--pair-root`. It checks all known-training object annotations, canonical active membership and image digests. The SSL and Gram stages also bind the shared scratch fingerprint. Keep the configured step counts provisional until the researcher approves a production budget and image/crop policy.

~~~powershell
$python = '..\test research\.venv\Scripts\python.exe'
$config = 'configs/dinov3.json'
$study = 'D:/OSR-Study'
$common = @('--device', 'cuda:0', '--config', $config, '--data', "$study/dataset-paired.json")
$original = $common + @('--profile', 'DINOV3-E1', '--run-dir', "$study/dinov3/original")
$foreground = $common + @('--profile', 'DINOV3-E4', '--run-dir', "$study/dinov3/foreground")
& $python -B scripts/dinov3.py validate-config --config $config

# Future execution requires approved data, scope and budget.
& $python -B scripts/dinov3.py ssl @original @sslEvidence --authorize-training
& $python -B scripts/dinov3.py ssl @foreground @sslEvidence --authorize-training
& $python -B scripts/dinov3.py gram @original @gramEvidence --authorize-training
& $python -B scripts/dinov3.py gram @foreground @gramEvidence --authorize-training
& $python -B scripts/dinov3.py linear @original --source-stage gram @gramEvidence --authorize-training
& $python -B scripts/dinov3.py linear @foreground --source-stage gram @gramEvidence --authorize-training
~~~

Add `--resume` to the matching stage command after interruption. Restart uses the latest published SSL/Gram update or probe epoch. New checkpoints bind the code revision and stable runtime fields and are checked before tensor reads. Earlier checkpoint files can still be evaluated and exported when the stage, cohort and recipe match. They lack the provenance required for resuming with this runner.

~~~powershell
foreach ($condition in @('original', 'foreground')) {
    & $python -B scripts/dinov3.py evaluate @original --source-stage gram --test-condition $condition `
        --output "$study/dinov3/original-on-$condition.json"
    & $python -B scripts/dinov3.py evaluate @foreground --source-stage gram --test-condition $condition `
        --output "$study/dinov3/foreground-on-$condition.json"
}
& $python -B scripts/dinov3.py features @original --source-stage gram --partition known_train `
    --output "$study/dinov3/original-known-train.parquet"
~~~

Calibration uses the checkpoint's training image condition in known validation. Repeat with `--score energy` or `--score msp` if needed. The Parquet export contains one feature and logit row per selected instance, with class and partition labels, source and box identities, and both the linear and teacher checkpoint digests. For training-derived fitting use `known_train` with the checkpoint's training image condition. The teacher's `forward_features` separately returns the dense patch grid for patch-level consumers.

Foreground crop diagnostics read explicit masks and count local crop rectangles with zero or near-zero foreground. They leave the crop draws unchanged. The measured diagnostic is sensitive to mask extent and placement. Crop acceptance, local-view weighting and exposure changes require review before adoption.

## Post-training OSR

Use the completed linear probe and its pinned EMA teacher. The exported final normalized CLS is the probe input. See the [shared scoring runbook](OSR_SCORING.md) for the export commands, `--classifier-parameters`, and production evidence.

## Optimization policy status

`configs/dinov3.json` is preserved untouched: SSL and Gram run at reference effective batch `32` (`micro_batch_size=4, accumulation=8`) with `sqrt_wrt_1024` scaling (`actual_scaled_lr = 0.001 × sqrt(32/1024) ≈ 1.77e-4`, exposed read-only via `dinov3.trainer.reference_lr_scaling_info()`), scheduled WD `0.04 → 0.4`, existing WD exclusions (`bias`, `norm`, `gamma`), `layer_decay=0.9`, `patch_lr_multiplier=0.2`, `warmup_steps=100/1000`, `min_lr=1e-6`, `freeze_last_steps=10`, EMA teacher momentum `0.992 → 1.0`, teacher-temperature warmup `0.04 → 0.07`, and `koleo_loss` (`micro_batch_size >= 2`). **Progressive batch transitions are NOT activated** pending stage-specific dependency review. Linear probing preserves `B=16`, `lr=1e-3`, `wd=0`, and `CosineAnnealingLR(T_max=epochs)`.

## Universal single-seed policy (2026-12-23)

Master seed `42`, **`1` initial repeat** (`configs/optimization_policies.json`); `2` additional repeats (`43`, `44`) remain reserved and require separate researcher authorization. DataLoader workers use picklable `WorkerInit`.
