# ResNet-50 V1.5 on Windows

## Dynamic E1–E5 v2

Use `RESNET-E1-v2` through `RESNET-E5-v2` with the reviewed matched cohort. Dynamic v2 takes the fixed normalization from the base recipe and reads rectangular dimensions from the separate frozen bank. Add a `dynamic` object to a copy of `configs/resnet50.json` containing `version: 2`, `bucket_bank_sha256` and `noise_atlas_sha256`. Supply the two manifest paths with `--bucket-bank` and `--noise-atlas`. Only E5 training and atlas-based diagnostics require opening the atlas. Stage approvals use `train:RESNET-E1-v2` through `train:RESNET-E5-v2`.

The `freeze` and `atlases` actions of `scripts/analyze_resnet50_buckets.py` require the canonical cohort receipt. For `freeze`, the separately approved JSON binds `schema: 1`, `operation: "resnet50_dynamic_bucket_fit"`, the `dataset` identity, `partition_approved: true` and a `selection` object containing `batch_size`, `accumulation`, `minimum_gain` and `minimum_utilization`. Training uses the physical and effective budgets bound into the selected bank.

Use `evaluate --condition original` or `--condition foreground` with a v2 checkpoint. Both use the study's common known-validation selection for calibration. Feature shards carry the versioned training profile, deterministic reference view and native pooled features. For optional `--dynamic-probes`, supply a JSON list of requests with `mode`, `instance_ids` and optional `options`. Each request has separate diagnostic output. The `EVAL_ORIGINAL` probe uses the aligned natural crop. The primary original view uses the complete photograph. The true-class oracle requires `allow_oracle: true`. [Measured verification and remaining launch gates](../RESNET50_DYNAMIC_PREPROCESSING.md)

## Legacy paired profiles

Production training requires the canonical receipt and the researcher’s stage-specific approval digest. Add `production_config` to the paired study JSON and set each named evidence array from the shared contract before using the training commands. [Production training evidence](../PRODUCTION_APPROVAL.md)

`RESNET-ORIGINAL` and `RESNET-FOREGROUND` use one recipe and the same source-matched cohort. Each repeat trains two independent classifiers with identical initial parameters and BatchNorm buffers. Both runs use the same number of optimizer updates and exposures. The selected checkpoint is the earliest epoch with the best top-1 accuracy on the shared known-validation condition declared by the study.

Use a reviewed dataset JSON and the canonical manifests described in the [ConvNeXt V2 cohort runbook](CONVNEXTV2.md). It supplies `bbox_root`, `foreground_root`, `class_split`, `cohort`, `sampling: "matched_instance_exposures"` and `selection_condition`. Conflicting labels for the same original source require cohort review. Repeated instances with the same source label are counted as separate exposures. Use the existing pinned Python environment.

```powershell
$python = '..\test research\.venv\Scripts\python.exe'
$config = 'configs/resnet50.json'
$study = 'D:/OSR-Datasets/studies/resnet50/dataset.json'
$runs = 'D:/OSR-Datasets/runs/resnet50'
$results = 'D:/OSR-Datasets/results/resnet50'
& $python -B scripts/resnet50.py validate-config --config $config
```

Use the commands below after the production dataset, split, cohort and training budget are approved for the legacy pair. The base recipe uses 224 × 224, 32 physical images and eight accumulation batches per update as reference settings. BatchNorm statistics are calculated in each physical batch.

```powershell
foreach ($repeat in 1..3) {
    foreach ($profile in @('RESNET-ORIGINAL', 'RESNET-FOREGROUND')) {
        & $python -B scripts/resnet50.py train --profile $profile --repeat $repeat --config $config `
            --data $study --run-dir $runs --device cuda:0 @stageEvidence --authorize-training
        if ($LASTEXITCODE) { throw "Training failed for $profile, repeat $repeat" }
    }
}
```

Resume one interrupted run at its last published epoch with the same code, recipe, cohort and device. Use `--device cpu` with `auto` or `fp32` for lightweight local checks. The interruption can require replay of the unfinished epoch.

```powershell
& $python -B scripts/resnet50.py train --profile RESNET-ORIGINAL --repeat 1 --config $config `
    --data $study --run-dir $runs --device cuda:0 @stageEvidence --authorize-training --resume
```

Each completed classifier can evaluate both image conditions without retraining. `ResNet-E1` and `ResNet-E2` use the original checkpoint. `ResNet-E3` and `ResNet-E4` use the foreground checkpoint. Within each pair the test order is original, then foreground. Per-checkpoint thresholds are calibrated at 95% known acceptance on training-condition known validation. The JSON has separate calibrated operating-point and test-swept metrics, with higher scores favoring known classes for both MLS and negative energy. The Parquet artifact carries raw logits and pooled embeddings for rescoring.

```powershell
foreach ($repeat in 1..3) {
    foreach ($profile in @('RESNET-ORIGINAL', 'RESNET-FOREGROUND')) {
        foreach ($condition in @('original', 'foreground')) {
            $stem = Join-Path $results "repeat-$repeat-$profile-$condition"
            & $python -B scripts/resnet50.py evaluate --profile $profile --repeat $repeat `
                --condition $condition --config $config --data $study --run-dir $runs --device cuda:0 `
                --output "$stem.json" --artifacts "$stem.parquet"
            if ($LASTEXITCODE) { throw "Evaluation failed for $stem" }
        }
    }
}
```

Use `features` to export a partition by itself. For future density fitting or reference geometry analyses, export `known_train` using the classifier's training image condition. Keep the checkpoint, cohort, class mapping and preprocessing metadata paired with every artifact.

```powershell
& $python -B scripts/resnet50.py features --profile RESNET-ORIGINAL --repeat 1 --condition original `
    --partition known_train --config $config --data $study --run-dir $runs --device cuda:0 `
    --output (Join-Path $results 'repeat-1-original-known-train.parquet')
```

The model exposes `forward_with_features(images)`, `forward_intermediates(images, pooled=True)` and the last `layer4` bottleneck through `grad_cam_target`. Attribution code should use gradients in evaluation mode. Spatial maps are requested explicitly and omitted from routine feature caches. Evaluation can optionally take `--test-images` pointing to a CSV with `instance_id,image` for a source-matched diagnostic set, with image paths relative to the CSV. Use reviewed background-only or swapped images and retain the diagnostic image digest when reporting results.

## Post-training OSR

The global average-pooled vector feeds the TorchVision classifier. See the [shared scoring runbook](OSR_SCORING.md) for the export commands, `--classifier-parameters`, and production evidence.
