# ConvNeXt V2-Base on Windows

Physical batch calibration remains pending verified dataset construction, NVMe relocation and GPU availability. See the [hardware profile](../HARDWARE_PROFILE.md) and [stage-by-stage calibration plan](../BATCH_SIZE_CALIBRATION.md) for the current recipe values and measurement gates.

Production training requires the canonical receipt and the researcher’s stage-specific approval digest. Add `production_config` to the paired study JSON and set each named evidence array from the shared contract before using the training commands. [Production training evidence](../PRODUCTION_APPROVAL.md)

The run root binds both profiles to the same recipe and cohort and records a shared scratch tensor digest per stage before encoder transfer. Resume verifies that digest along with code revision, environment, stage and complete recipe. Older compatible files can still be evaluated. Checkpoints without the scratch digest lack the provenance required for resume.

Canonical profiles are `CONVNEXTV2-E1` through `CONVNEXTV2-E5` (migrated from `CNX-E01`/`CNX-E02`). **Only FG-FCMAE** (`reconstruction_loss="foreground_weighted"`, `background_weight=0.0`, `target_normalization="foreground"`, `norm_pix_loss=true`) followed by end-to-end supervised fine-tuning is active; `standard_fcmae` and `--supervised-only` were removed on `2026-12-23`. All five `E1`–`E5` runtime adapters (`SharedDynamicDataset` with aligned `valid`/`foreground_mask`/random masks, `--bucket-bank`, `--noise-atlas`, `selection_condition` calibration for `E5`) are implemented and CPU-verified; GPU verification, finalized dataset artifacts, and stage approvals remain pending. Use [`scripts/run_study.py`](../../scripts/run_study.py) and [`scripts/evaluate_study.py`](../../scripts/evaluate_study.py) for unified lifecycle orchestration.

## Prepare the inputs

Use the pinned Python environment from the repository root. Set `$python` to the environment's executable. Prepare an external JSON dataset specification with the shared fields below. Paths can be absolute or relative to the specification.

~~~json
{
  "bbox_root": "ImageNet-BBox",
  "foreground_root": "ImageNet-Instance-Foreground",
  "class_split": "approved-classes.json",
  "cohort": "approved-cohort.csv",
  "sampling": "matched_instance_exposures",
  "selection_condition": "original"
}
~~~

Supply the approved `selection_condition` (`original` or `foreground`) for validation reporting in both training profiles. MLS threshold calibration uses each model's training condition and the same known-validation identities. The class JSON uses `known_train`, `known_validation`, `known_test`, `unknown_test` and optionally `unknown_validation` and `unknown_difficulty` (an unknown-test WNID-to-difficulty mapping). Its known training order defines classifier indices. The cohort CSV has `instance_id,partition` columns. The foreground root must contain the canonical `annotations/metadata.parquet` and `splits/train.csv` and `splits/validation.csv`. Use assigned instance IDs with matching original images, stored foreground PNGs and XMLs. Training sources with any annotated non-known label cause a shared-cohort validation error. Resolve the source for both profiles in the reviewed exposure list.

Copy `configs/convnextv2.json` to an external recipe file, then fill the runtime micro-batch size, accumulation and each stage's steps, learning rate and warmup steps after profiling and approval. The reference configuration intentionally leaves these values unset. The fixed reference is 224 × 224. Explicit rectangular buckets must be multiples of 32 with each side at least 64. Use the same bucket list for both profiles. `configs/convnextv2.smoke.json` provides a synthetic verification recipe with two updates per stage. The tests additionally substitute smaller channels to exercise interruption and artifacts cheaply.

The authors' pretraining reference uses 800 epochs, 40 warmup epochs, a base learning rate of 0.00015 at effective batch 256, weight decay 0.05 and normalized targets. The project config takes an absolute learning rate. It reports matched optimizer updates, full and partial epochs, effective batch size, planned exposure counts, dropped tails, per-condition bucket counts and the canonical mask-scale summaries. Original images are repeated when the supplied exposure list contains multiple boxes for a source. The underlying unique original and foreground instance counts may differ even when exposures are matched. Inspect these differences before comparing trained models.

## Choose the reconstruction objective

Both checked-in recipes select `foreground_weighted`, `background_weight=0.0`, `norm_pix_loss=true` and `target_normalization="foreground"`. Every scored foreground pixel has weight one. Valid background and artificial letterbox padding have zero weight in this configuration. The random patch selection uses the same validity-aware procedure in both profiles. It is independent of segmentation.

Pretraining verifies the packed bytes, SHA-256, foreground count and both image coordinate frames for every selected known-training and known-validation instance. Each profile writes `mask-audit.json` in its run directory. Missing or invalid masks stop the run and list the associated instance and source IDs. Fix the canonical records or update the reviewed cohort for both profiles before retrying. A zero-weight micro-batch contributes zero to its effective batch. A zero-weight effective batch fails before AdamW or the scheduler advances and reports its instance list and mask coverage. Repeating the same recipe and checkpoint produces the same masks.

Use `target_normalization="valid"` for whole-valid-patch target statistics. With foreground normalization and a positive fractional background weight, valid background RGB elements use their own statistics within the patch. This also defines targets for background-only patches. Training and validation report the effective denominator and separate counts for samples, masked eligible patches, foreground/background pixels and artificial padding.

Historical `standard_fcmae` and `--supervised-only` execution paths were removed on `2026-12-23`; only FG-FCMAE (`foreground_weighted`, `background_weight=0.0`, `target_normalization="foreground"`, `norm_pix_loss=true`) followed by end-to-end supervised fine-tuning is active (`osr-convnextv2-v2`).

## Pretrain and fine-tune after approval

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$data = "C:/OSR-Training/study/dataset.json"
$recipe = "C:/OSR-Training/study/approval_package/recipes/convnextv2.resolved.json"
$runRoot = "C:/OSR-Training/runs/convnextv2"
$entry = "scripts/convnextv2.py"
$common = @("--data", $data, "--config", $recipe, "--run-dir", $runRoot, "--device", "cuda:0")
$original = $common + @("--profile", "CONVNEXTV2-E1")
$foreground = $common + @("--profile", "CONVNEXTV2-E4")

& $python -B $entry validate-config --config $recipe

& $python -B $entry pretrain @original @pretrainEvidence --authorize-training
& $python -B $entry pretrain @foreground @pretrainEvidence --authorize-training
# Resume an interrupted pretraining stage
& $python -B $entry pretrain @original @pretrainEvidence --authorize-training --resume
& $python -B $entry pretrain @foreground @pretrainEvidence --authorize-training --resume

& $python -B $entry finetune @original @finetuneEvidence --authorize-training
& $python -B $entry finetune @foreground @finetuneEvidence --authorize-training
# Resume an interrupted fine-tuning stage
& $python -B $entry finetune @original @finetuneEvidence --authorize-training --resume
& $python -B $entry finetune @foreground @finetuneEvidence --authorize-training --resume
~~~

For CPU verification set the device to `cpu` with FP32. Resume from the last saved optimizer update with the same resolved recipe, cohort, stage and device software. Work after that update is replayed. Keep the completed pretraining checkpoint while using the corresponding fine-tuned model. The supervised fine-tuning stage requires completed FG-FCMAE.

## Evaluate and export

Run after the respective training stage completes. These commands write new report paths under the run root. The four OSR calls calibrate on each trained model's known validation scores and score the same test identities under either image condition.

~~~powershell
foreach ($profile in @("CONVNEXTV2-E1", "CONVNEXTV2-E4")) {
    $profileArgs = $common + @("--profile", $profile)
    foreach ($testCondition in @("original", "foreground")) {
        $stem = "$runRoot/reports/$profile-$testCondition"
        & $python -B $entry evaluate @profileArgs --condition $testCondition --output "$stem.json" --artifacts "$stem.parquet"
    }
    foreach ($stage in @("pretrain", "finetune")) {
        & $python -B $entry features @profileArgs --stage $stage --partition known_validation --output "$runRoot/reports/$profile-$stage-features.parquet"
    }
    & $python -B $entry reconstruct @profileArgs --partition known_validation --output "$runRoot/reports/$profile-reconstruction.json" --grids 8 --grid-dir "$runRoot/reports/$profile-grids"
}
~~~

For evaluation-only matched crops, background swaps or background-only probes, supply an optional `--test-images` CSV with `instance_id,image` columns. Paths are relative to the CSV. Supply exactly one reviewed probe image per approved final test ID. Calibration still reads canonical known-validation images. The output records the probe image digest mapping. The tool accepts probe images prepared in the shared preprocessing workflow.

Feature artifacts are Parquet tables keyed by source and instance IDs, with a fixed-size feature vector and, after fine-tuning, raw logits, predicted known-class indices and MLS. Checkpoint SHA-256, class mapping, cohort hashes and image condition travel in the file metadata. Select another approved partition with `features --partition`. Reconstruction grids use fixed per-instance evaluation seeds and list image IDs in the report. When targets are normalized, RGB reconstruction and color error panels use the observed target patch statistics for diagnostic visualization. The target mask describes the selected instance. Diagnostics report the active objective and effective denominator, mask coverage and foreground MSE. The standard metric is available when the active targets use compatible valid-patch statistics. In the primary zero-background configuration the background metrics are unavailable and unsupported masked regions are blanked in decoder panels. The eight panels include the segmentation, foreground-only reconstruction, weight map and foreground error. The complement can include other objects. In standard mode, missing masks leave foreground-specific metrics unavailable.

These two profiles test the effect of training input preprocessing under the shared foreground-aware objective, subject to differences in framing, scale and padding. Estimating the effect of the new objective would require a separate controlled comparison with standard FCMAE. Reconstruction MSE measures pixel error. Semantic separability and open-set rejection require separate measurements on the trained encoders.

## Post-training OSR

Use the classifier-stage export. Its normalized pre-logit feature feeds the final linear head. See the [shared scoring runbook](OSR_SCORING.md) for the export commands, `--classifier-parameters`, and production evidence.

## Proposed pilot optimization policy (unverified)

[`configs/recipes/convnextv2_pilot.json`](../../configs/recipes/convnextv2_pilot.json) (preserving fail-closed [`configs/convnextv2.json`](../../configs/convnextv2.json) and FG-FCMAE `b=0` foreground-weighted normalized reconstruction) records the proposed pilot candidates in [`configs/optimization_policies.json`](../../configs/optimization_policies.json): FCMAE pretraining (`B=128`, peak LR `7.5e-5`, sweep `{3.75e-5, 7.5e-5, 1.5e-4}`, `min_lr = 1%`, WD `0.05`, AdamW betas `(0.9, 0.95)`, ~5% warmup) and fine-tuning (`B=128`, peak LR `2.5e-4`, sweep `{1.25e-4, 2.5e-4, 5.0e-4}`, `min_lr = 1%`, WD `0.05`, AdamW betas `(0.9, 0.999)`, ~5% warmup). Existing `timm` `param_groups_weight_decay` exclusions and strict encoder transfer are preserved. Pilot values are not empirically verified; recompute `steps` and `warmup_steps` after verified cohort construction and GPU profiling.

## Universal single-seed policy (2026-12-23)

Master seed `42`, **`1` initial repeat** (`configs/optimization_policies.json`); `2` additional repeats (`43`, `44`) remain reserved and require separate researcher authorization. DataLoader workers use picklable `WorkerInit`.
