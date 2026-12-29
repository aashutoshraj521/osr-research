# SigLIP 2 Base/16 on Windows

Physical batch calibration remains pending verified dataset construction, NVMe relocation and GPU availability. See the [hardware profile](../HARDWARE_PROFILE.md) and [stage-by-stage calibration plan](../BATCH_SIZE_CALIBRATION.md) for the current recipe values and measurement gates.

Production training requires the canonical receipt and the researcher’s stage-specific approval digest. Add `production_config` to the paired study JSON and set each named evidence array from the shared contract before using the training commands. [Production training evidence](../PRODUCTION_APPROVAL.md)

Canonical profiles are `SIGLIP2-E1` through `SIGLIP2-E5` (migrated from `SIGLIP2-E01`/`SIGLIP2-E02`). `SIGLIP2-PRETRAINED` is strictly **inference-only** (not a training experiment and excluded from the `60` primary evaluation cells). All five `E1`–`E5` runtime adapters (`allow_rectangular=True` via `interpolate_pos_encoding`, `SharedDynamicDataset`, `--bucket-bank`, `--noise-atlas`, `selection_condition` calibration/reference for `E5`, preserving pinned weights, frozen text cache, sigmoid loss, and learned scalars) are implemented and CPU-verified; GPU verification, finalized dataset artifacts, and stage approvals remain pending. Use [`scripts/run_study.py`](../../scripts/run_study.py) and [`scripts/evaluate_study.py`](../../scripts/evaluate_study.py) for unified lifecycle orchestration. See the [implementation record](../IMPLEMENTATION_RECORD.md#13--siglip-2-base16-recognition) for pinned weights, parameter counts, preprocessing, and sigmoid loss.

## Prepare the runtime and cache

In a project environment with [base requirements](../../requirements.txt), install the [SigLIP 2 dependencies](../../requirements-siglip2.txt). This is an optional extension to the existing five-family environment. Use one cache root for both training profiles and all reference evaluations.

```powershell
$python = '.\.venv\Scripts\python.exe'
$config = 'configs/siglip2.json'
$study = 'C:/OSR-Training/study/dataset.json'
$runs = 'C:/OSR-Training/runs/siglip2'
$results = 'C:/OSR-Training/analysis/siglip2'
$split = 'C:/OSR-Training/study/class_split.json'
$mapping = 'C:/OSR-Training/v1.3-c0/ImageNet-BBox/metadata/class_mapping.json'
$cache = 'C:/OSR-Training/study/siglip2_text_cache'
$runner = 'scripts/siglip2.py'
& $python -m pip install -r requirements-siglip2.txt
& $python -B $runner validate-config --config $config
& $python -B $runner prepare --config $config
& $python -B $runner cache-text --config $config --cache-dir $cache --class-split $split --class-mapping $mapping
```

`prepare` can fetch the official model into the Hugging Face cache. `prepare --local-only` verifies an existing copy. Training and scoring use local model files. Read the JSON from `cache-text` to audit the class index, WNID and prompt rows. The split JSON follows the common `ClassSplit` format and its `known_train` list defines the classifier indices. The canonical source and foreground class mappings must agree. Cache keys include the exact split digest and tokenizer backend, so use the same files for both profiles. Running `cache-text` ahead of the two jobs lets them reuse one checksummed safetensors artifact. Weights, caches, checkpoints and data live outside Git.

## Fine-tune the two profiles

Use a reviewed dataset JSON with the fields from the [shared paired cohort runbook](CONVNEXTV2.md). It supplies `bbox_root`, `foreground_root`, `class_split`, `cohort`, `sampling` and `selection_condition`. The reader enforces valid canonical membership, disjoint source groups and image digests across partitions, and reviews annotated unknown exposure and repeated original labels. The two profiles use the same listed instance exposures. For an original source with multiple selected instances, the original photograph is exposed once per instance. Reports include source multiplicity, train and validation class counts, physical batch sizes, processed exposures, dropped tails, epochs and optimizer steps.

After production data and the paired recipe are approved, use the following commands. The shared configurable reference recipe starts at learning rate `1e-5` to limit changes to pretrained visual representations during initial fine-tuning. It uses ten epochs, one warmup epoch, cosine decay to `1e-6`, weight decay 0.01, gradient clipping at 1.0, and an effective batch of 32. It applies weight decay to multidimensional weights and leaves biases and one-dimensional parameters outside decay. The effective batch is held constant for the pair and short epoch tails are dropped by the shared sampler. CPU uses FP32 by default, and CUDA automatic precision selects BF16 when available and FP16 with scaling otherwise. The run budget is fixed and the earliest best known-validation top-1 checkpoint is retained.

```powershell
$studyArgs = @('--config', $config, '--data', $study, '--cache-dir', $cache, '--device', 'cuda:0')
& $python -B $runner train @studyArgs --run-dir $runs --profile SIGLIP2-E1 --repeat 1 @stageEvidence --authorize-training
& $python -B $runner train @studyArgs --run-dir $runs --profile SIGLIP2-E4 --repeat 1 @stageEvidence --authorize-training

# Resume the interrupted original profile from its most recent complete epoch.
& $python -B $runner train @studyArgs --run-dir $runs --profile SIGLIP2-E1 --repeat 1 @stageEvidence --authorize-training --resume
```

Set `--device cpu` for lightweight checks. For other approved repeats, pass the same `--repeat` to both profiles. Resume uses the same runtime, implementation, recipe, cohort and cache and can replay an unfinished epoch.

## Evaluate, export features and predict

Use a common `--condition original` when comparing all three checkpoints on original held-out images. Run again with `--condition foreground` for their matched foreground views. Fine-tuned thresholds come from known validation in each profile's training condition. The pretrained reference uses the study's shared `selection_condition` to hold its calibration view fixed across both evaluations. Report calibrated operating points separately from the shared test-swept metrics.

```powershell
foreach ($condition in @('original', 'foreground')) {
    foreach ($profile in @('SIGLIP2-PRETRAINED', 'SIGLIP2-E1', 'SIGLIP2-E4')) {
        $stem = Join-Path $results "$profile-$condition"
        & $python -B $runner evaluate @studyArgs --run-dir $runs --repeat 1 --profile $profile `
            --condition $condition --output "$stem.json" --artifacts "$stem.parquet"
        if ($LASTEXITCODE) { throw "SigLIP 2 evaluation failed for $stem" }
    }
}

& $python -B $runner evaluate @studyArgs --run-dir $runs --profile SIGLIP2-E1 --repeat 1 `
    --condition original --scores mls msp energy max_image_text_cosine max_sigmoid mcm visual_centroid_cosine `
    --retrieval --output "$results/original-extra.json" --artifacts "$results/original-extra.parquet"

& $python -B $runner features @studyArgs --run-dir $runs --profile SIGLIP2-E1 --repeat 1 `
    --condition original --partition known_train --representation pooled --output "$results/known-train.parquet"

& $python -B $runner predict @studyArgs --run-dir $runs --profile SIGLIP2-E1 --repeat 1 `
    --image 'C:/OSR-Training/analysis/siglip2/example.jpg' --output "$results/prediction.json"
```

The default scores are MLS, MSP, negative energy, maximum image-text cosine, maximum sigmoid and MCM. Negative energy uses raw matching logits. MCM uses cosine and defaults to temperature 1.0 as in the published scoring convention. For one checkpoint, let c be maximum cosine, s the positive exponential scale and b the shared bias. MLS is s·c+b and maximum sigmoid is sigmoid(s·c+b). Both transforms are increasing, so all three give the same mathematical ranking and corresponding validation quantiles. Finite-precision ties, especially sigmoid saturation, can change numerical ranking metrics. The report labels the equivalent scores as one family of ranking evidence. Sigmoid values express concept compatibility. The evaluator reports known classification and confusion, test-swept AUROC, OSCR and FPR/TNR@95TPR, and stratified detection when the split labels the hard and easy unknowns.

The optional centroid scorer and retrieval comparison use normalized visual embeddings and known training images in the checkpoint's calibration input condition. Retrieval stores the known training gallery in host memory and reports source-disjoint class-identity hit rates. Gaussian, GMM, Mahalanobis, standalone kNN knownness and COSTARR have no existing shared detector implementation in this repository. The `pooled` Parquet representation preserves native unnormalized visual features and `alignment` exports their unit L2 form. Both formats retain source IDs and raw matching logits. The evaluation report includes per-known-image text alignment and semantic margin, and aggregate within-class compactness and between-class separation in the unit visual space.

## Run controlled diagnostics

The background diagnostic consumes the existing native-mask probe format. Supply a JSON with held-out `instance_ids` and, for background swaps, `swap_donors` mapping each target instance to a distinct held-out donor or a deterministic `swap_seed`. It reports the original, background-only, foreground-only at original geometry, matched natural crop and available background-swap views. The shared field names `cls_cosine` and `cls_l2` contain distances between unit-normalized native pooled SigLIP 2 embeddings. Pass `--attribution` to add absolute target-logit input-gradient mass within the foreground.

```powershell
$probes = 'C:/OSR-Training/analysis/siglip2/probes.json'
& $python -B $runner diagnostics @studyArgs --run-dir $runs --profile SIGLIP2-E1 --repeat 1 `
    --probes $probes --output "$results/background-probes.json"
```

The evaluate command also accepts `--test-images` with a verified diagnostic CSV containing `instance_id,image` for the exact held-out cohort. Diagnostic variants share the fixed input transform and retain the original known-validation thresholds. Variable rectangular buckets require a separate compatibility study, and NaFlex is outside the selected architecture.

## Interpretation and verification

- The official checkpoint learned from external image-text data. Its visual tower may retain background shortcuts and may have encountered unknown evaluation classes during pretraining. The frozen text tower also contributes external semantic knowledge.
- These runs are downstream adaptations of pretrained SigLIP 2. Attribute measured differences to foreground-centric fine-tuning within the controlled protocol. Cropping, apparent scale, multiplicity and class distribution remain relevant to this interpretation.
- ImageNet class-name prompts offer weaker supervision than rich image captions. The class-aware sigmoid objective matches each image to known-class concepts, while original SigLIP training matches independently paired image-text instances.
- The B×K mean BCE assigns one positive and K−1 negative terms per image. With equal per-pair losses, positive terms account for 1/K of the objective, and a shared constant-logit predictor has its minimum at sigmoid(logit)=1/K. Real positive and negative gradient masses also depend on their predicted probabilities, so pair counts alone do not predict whether optimization is dominated by negatives. Record positive and negative pair means, class count and any future imbalance analysis. The approved reduction and weights remain in force.
- Increased alignment or classification accuracy alone cannot establish semantic understanding. Report both alongside OSR scores and controlled background analyses.

Run the offline tests with `$env:PYTHONPATH = 'src'` and `& $python -B -m unittest discover -s tests -v`. The [project status](../PROJECT_STATUS.md) records the official checkpoint and fixture verification separately from the pending production runs.

## Post-training OSR

Use the pooled export for density detectors. The optional COSTARR sidecar binds the frozen text cache to the exact checkpoint scale and bias, and the feature rows retain the normalized classifier input. The pretrained profile uses its approved selection view. See the [shared scoring runbook](OSR_SCORING.md) for the export commands, `--classifier-parameters`, and production evidence.

## Universal single-seed policy (2026-12-23)

`configs/siglip2.json` now specifies `seed: 42`, **`repeats: 1`** (initial approved repeat only), `max_supported_repeats: 3`, and `reserved_additional_repeat_seeds: [43, 44]` (derived via SHA-256 seed derivation v1; additional repeats require separate researcher authorization).

## Optimization policy status

`configs/siglip2.json` is preserved untouched (`B=32`, `micro_batch_size=8, accumulation=4`, `lr=1e-5`, `min_lr=1e-6`, `weight_decay=0.01`, `epochs=10`, `warmup_epochs=1`, `clip_grad_norm=1.0`, existing `timm` `param_groups_weight_decay`). **Fixed-batch fine-tuning is retained as the recommended initial policy** (progressive batch transitions disabled in [`configs/optimization_policies.json`](../../configs/optimization_policies.json)).
