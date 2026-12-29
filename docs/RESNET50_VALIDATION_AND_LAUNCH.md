# ResNet-50 Post-Dataset Validation, Readiness & Single-Seed Launch Runbook

- **Status**: Procedures and orchestration code ready; **do NOT execute while live `C0 + D_adapt` dataset extraction (`run_prod_c992530a1e9c`) is running**.
- **Date**: 2026-12-23
- **Initial approved training policy**:
  - Master seed: `42` (`seed_derivation_version: 1`)
  - Initial training repeats: `1` (reserved additional repeat seeds `43`, `44` require separate researcher authorization)
  - Primary ResNet-50 conditions: `5` (`RESNET-E1`, `RESNET-E2`, `RESNET-E3`, `RESNET-E4`, `RESNET-E5`; migrated from `RESNET-E1-v2`..`RESNET-E5-v2`)
  - Initial primary training runs: **`5`** (NOT `15`), `90` epochs each = **`450` model-epochs**
  - Common evaluation combinations: **`10`** (`5` checkpoints × `{original, foreground}`)
  - Deferred separate dependency: **NVMe SSD migration** (`BUG-018`, [`docs/storage/SSD_MIGRATION_AUDIT.md`](storage/SSD_MIGRATION_AUDIT.md)) — not modified or performed in this revision.

---

## 1. Prerequisites & Order of Operations (After Extraction Completes)

1. **Confirm C0 production build and full verification complete** on `C:/OSR-Training/v1.3-c0` (`construction_complete.json`, `REPRODUCIBILITY_MANIFEST.json`, `DATASET_INTEGRITY_REPORT.md`, supervisor idle, `writer.lock` released).
2. **(Separate deferred task)** Complete NVMe SSD migration and verified alternate-location support (`BUG-018`) before switching study roots to `C:/OSR-Training/v1.3-c0`.
3. **Approve known/unknown class partition** using [`docs/CLASS_PARTITION_RECOMMENDATION.md`](CLASS_PARTITION_RECOMMENDATION.md) (`approved: true` manifest).
4. **Construct matched cohort & canonical dataset receipt** (never using historical raw bounding-box counts):

The existing study already has a verified cohort, receipt, bank and atlas. Use the [production approval contract](PRODUCTION_APPROVAL.md) for the current queue. The preparation commands below apply to new studies in a separate directory.

```powershell
$py = '.\.venv\Scripts\python.exe'
$study = '<new-study-directory>'
$bbox = 'C:/OSR-Training/v1.3-c0/ImageNet-BBox'
$fg = 'C:/OSR-Training/v1.3-c0/ImageNet-Instance-Foreground'
$split = "$study/class_split.json"

& $py -B scripts/prepare_cohort.py `
    --bbox-root $bbox --foreground-root $fg --class-split $split `
    --cohort-version cohort_v1 --exposure-policy repeat_per_instance `
    --known-eval-source-policy split_official_val --known-val-fraction 0.5 `
    --output-cohort "$study/cohort.csv" --output-report "$study/cohort-report.json"

# Write dataset.json (with bbox_root, foreground_root, class_split, cohort,
# production_config, sampling: "matched_instance_exposures", selection_condition)
# then validate the cohort receipt:
& $py -B scripts/validate_training_data.py --data "$study/dataset.json" --receipt "$study/dataset-receipt.json"
```

---

## 2. Final Dimension-Bucket Fitting & Production Noise-Atlas Generation

> The verified study uses `K = 8`. The fitting and atlas commands below describe a fresh study only. Fit buckets solely on the approved `known_train` cohort and freeze the selected bank **before** generating the noise atlas.

```powershell
$data = "$study/dataset.json"
$receipt = "$study/dataset-receipt.json"
$bankDir = "$study/resnet50-assets"
New-Item -ItemType Directory -Force $bankDir | Out-Null

# Optional pre-freeze exploration with the adaptive schedule metadata:
# & $py -B scripts/analyze_resnet50_buckets.py explore --sources <src.parquet> --boxes <box.parquet> `
#     --batch-size 32 --batch-schedule-config configs/resnet50_adaptive.json --output "$bankDir/explore-adaptive.json"

# Freeze approved bank (compares K in {4, 8, 16, 32, 64}, reports padding waste,
# uniform fit / aspect_ratio_distortion_max=1.0, tail quantiles, utilization, class mixing,
# and binds batch_schedule_sha256 + training_budget_version):
& $py -B scripts/analyze_resnet50_buckets.py freeze `
    --data $data --receipt $receipt `
    --approval "$bankDir/bucket-freeze-approval.json" --approval-sha256 '<RESEARCHER_FREEZE_SHA256>' `
    --measurements "$bankDir/bucket-measurements-adaptive.json" `
    --output "$bankDir/bucket-bank-adaptive.json"

$bankSha = (Get-FileHash "$bankDir/bucket-bank-adaptive.json" -Algorithm SHA256).Hash.ToLower()

# Generate lossless centered-origin noise atlas (master_seed=42, noise_version="v2", all 1,000 WNIDs):
& $py -B scripts/analyze_resnet50_buckets.py atlases `
    --data $data --receipt $receipt `
    --bank "$bankDir/bucket-bank-adaptive.json" --bank-sha256 $bankSha `
    --output "$bankDir/noise-atlas-adaptive"

$atlasManifest = "$bankDir/noise-atlas-adaptive/manifest.json"
$atlasSha = (Get-FileHash $atlasManifest -Algorithm SHA256).Hash.ToLower()

# Independent read-only verification of all 1,000 PNGs, checksums, seeds, origin, and bank binding:
& $py -B scripts/analyze_resnet50_buckets.py verify-atlas `
    --data $data --receipt $receipt `
    --bank "$bankDir/bucket-bank-adaptive.json" --bank-sha256 $bankSha `
    --atlas $atlasManifest --atlas-sha256 $atlasSha `
    --output "$bankDir/noise-atlas-verify.json"
```

After freezing, copy `configs/resnet50_adaptive.json` to `$bankDir/resnet50_adaptive_dynamic.json` and add:

```json
"dynamic": {
  "version": 2,
  "bucket_bank_sha256": "<$bankSha>",
  "noise_atlas_sha256": "<$atlasSha>"
}
```

Verify the resolved config digest with:

```powershell
& $py -B scripts/resnet50.py validate-config --config "$bankDir/resnet50_adaptive_dynamic.json"
```

---

## 3. Bounded Resource-Validation & Fixed-vs-Adaptive Pilot Procedure

The adaptive schedule (`adaptive_progressive_cosine_v1`, `osr-resnet50-adaptive-v1`) passed synthetic software tests, **but its real-data behavior remains unverified**. Run this bounded validation strictly **outside** the five primary research experiments and **only after** extraction finishes and the researcher approves the validation budget.

### Required Measurements
1. Actual peak GPU VRAM allocated/reserved (`torch.cuda.max_memory_allocated` / `reserved`) on RTX 4000 Ada (20 GB).
2. Actual host RAM (`psutil` RSS, peak working set, available bytes, `max_retained_group_bytes` — critical at `B = 1024`, `~637 MiB` base tensor payload at `224×224`-equivalent area prior to DataLoader prefetch/overhead).
3. Physical micro-batch feasibility (`b = 32` across the largest bucket dimensions in the frozen bank; if OOM occurs, step down to `b = 16` and double accumulation to keep `B_e = 256/512/1024` identical!).
4. Data-loading throughput and total images/second + epoch wall-clock time.
5. Optimizer-update overhead and `amp_overflow_retries`.
6. Training loss, `known_validation` loss, and `known_validation` top-1 accuracy.
7. Gradient-norm variability (`min`, `mean`, `std`, `p50`, `p95`, `max`).
8. Fixed-batch reference (external pilot copy with `B=256`, not a primary recipe) vs adaptive (`B=256 → 512 → 1024`) optimization behavior — plus proxy-unknown `AUROC`/`AUOSCR` on `unknown_validation` (never `unknown_test`!).

### Critical Transition Coverage Rule
**A shorter run that stops before epoch 49 never reaches an accumulation transition and does NOT validate the full adaptive schedule.**

Proposed bounded validation protocol (separate pilot run directories; never mixed with primary runs):
- **Phase A — Memory & transition probe (compressed 4-epoch mirror schedule)**: Construct a disposable pilot schedule config (`epochs: 4, warmup_epochs: 1`) mirroring the exact physical micro-batch (`b = 32`) and effective batch sizes across phases (`epoch 1–2: B=256`, `epoch 3: B=512`, `epoch 4: B=1024`, with `scale_lr: false`) on the verified production cohort (`known_train` + `known_validation`, largest-area buckets included). Confirms zero OOM, actual `max_retained_group_bytes`, `B=1024` throughput, overflow replay, and checkpoint resume across transitions in `~4` epochs.
- **Phase B — Fixed vs adaptive trajectory pilot (approved full-transition horizon)**: Using the exact approved `unknown_validation` proxy split (never `unknown_test`), run one bounded comparison on a matched deterministic subset (or full `known_train`) covering both transitions (`48→49` and `62→63`, e.g., proportional 90-epoch schedule on a stratified `10%` known-training subset, OR full-epoch run through epoch `65` if budget authorizes).
- Record an approved resource report JSON containing `"approved": true`, `"recipe_sha256"`, `"gpu_peak_allocated_bytes"`, `"host_peak_rss_bytes"`, `"images_per_second"`, `"physical_micro_batch_size"`, `"max_effective_batch_size_tested": 1024`, and `"covers_accumulation_transitions": true`.

---

## 4. Consolidated Readiness Gate (Fail-Closed)

Checks all 11 mandatory requirements (separating `software_ready`, `production_data_ready`, and `launch_authorized`), and records NVMe migration (`BUG-018`) as a separate deferred dependency:

```powershell
$cfg = "$bankDir/resnet50_adaptive_dynamic.json"
$runs = 'C:/OSR-Training/runs/resnet50-v2'
$evals = 'C:/OSR-Training/analysis/resnet50-v2'
$resReport = "$bankDir/resource-validation-approved.json"
$apprMap = "$bankDir/approvals-map.json"

& $py -B scripts/check_resnet50_readiness.py `
    --config $cfg --data $data --receipt $receipt `
    --bucket-bank "$bankDir/bucket-bank-adaptive.json" --noise-atlas $atlasManifest `
    --resource-report $resReport --approval-map $apprMap `
    --repeat 1 --output "$bankDir/readiness-report.json"
```

---

## 5. Single-Seed Sequential Training Orchestration (5 Runs × 90 Epochs = 450 Model-Epochs)

```powershell
# 1. Read-only dry-run plan (lists 5 ResNet-50 runs via unified orchestrator; safe to inspect anytime)
& $py -B scripts/run_study.py --plan --architecture resnet50 --repeat 1 `
    --output-log "$runs/plan-repeat-1.json"

# 2. Future authorized sequential execution (DO NOT RUN NOW)
# & $py -B scripts/run_study.py --execute --architecture resnet50 `
#     --config $cfg --run-dir $runs --repeat 1 `
#     --data $data --receipt $receipt `
#     --bucket-bank "$bankDir/bucket-bank-adaptive.json" --noise-atlas $atlasManifest `
#     --resource-report $resReport --approval-map $apprMap `
#     --device cuda:0 --output-log "$runs/exec-repeat-1.json"
```

Future authorized additional repeats (`--repeat 2` / reserved label seed `43`, `--repeat 3` / reserved label seed `44`) require explicit `--allow-additional-repeat` and fresh stage approvals; already-completed repeat 1 is skipped automatically without restarting.

---

## 6. Common Evaluation & 8-Detector OSR Orchestration (10 Primary Cells)

```powershell
# 1. Read-only evaluation plan (10 primary train-by-test cells, 6 reusable feature slices per
#    checkpoint, 8 OSR detectors S01-S08 reusing the same checkpoints, semantic analysis,
#    and controlled background/shortcut diagnostics excluding oracle from primary metrics):
& $py -B scripts/evaluate_resnet50_study.py --plan `
    --config $cfg --run-dir $runs --output-dir $evals --repeat 1 `
    --data $data --receipt $receipt `
    --bucket-bank "$bankDir/bucket-bank-adaptive.json" --noise-atlas $atlasManifest `
    --output-log "$evals/eval-plan-repeat-1.json"

# 2. After all 5 repeat-1 checkpoints complete and verify:
# & $py -B scripts/evaluate_resnet50_study.py --execute-primary `
#     --config $cfg --run-dir $runs --output-dir $evals --repeat 1 `
#     --data $data --receipt $receipt `
#     --bucket-bank "$bankDir/bucket-bank-adaptive.json" --noise-atlas $atlasManifest `
#     --device cuda:0 --output-log "$evals/eval-exec-repeat-1.json"
```

**Explicit reference-view policy**: For all five primary profiles (including `RESNET-E5`), `known_train` feature fitting and `known_validation` threshold calibration use the study's shared label-independent `selection_condition` (`original` or `foreground`) — **never** class-conditioned `E5` training noise or true test WNIDs.

For the full 6-architecture, 30-checkpoint, 60-cell automatic OSR lifecycle (unconditional common `--bucket-bank`, `.provenance.json` verified artifact reuse, `final-model-registry.json` recipe binding, and main-only development policy), use [`scripts/evaluate_study.py`](../scripts/evaluate_study.py) (`--plan` / `--execute-all`). See [`docs/models/OSR_SCORING.md`](models/OSR_SCORING.md) and [`docs/storage/SSD_MIGRATION_AUDIT.md`](storage/SSD_MIGRATION_AUDIT.md) (`scripts/verify_relocation.py`, `BUG-018`).
