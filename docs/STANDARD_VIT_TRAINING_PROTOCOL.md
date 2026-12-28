# Standard ViT training and evaluation

The historical profiles were `VIT-E01` for original RGB and `VIT-E02` for matched foreground. Each trial shares one scratch initial state, the approved class mapping and cohort, and one recipe. Trial IDs 0, 1 and 2 are independent. The [experiment plan](EXPERIMENT_PLAN.md) governs scope and the [verification report](STANDARD_VIT_VERIFICATION_REPORT.md) records measured evidence.

## Current study

The earlier standard ViT reference used two profiles. Its results remain in the [verification report](STANDARD_VIT_VERIFICATION_REPORT.md). The approved study uses the [two-stage ViT SupCon pipeline](models/VIT_SUPCON.md) for `VIT-E1` through `VIT-E5`. The current [approval contract](PRODUCTION_APPROVAL.md) governs recipe selection and launch.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B scripts/run_study.py --validate
& $py -B scripts/run_study.py --plan --architecture vit
```

## Evaluation and diagnostics

Use the [common study evaluator](../scripts/evaluate_study.py) and [OSR scoring runbook](models/OSR_SCORING.md) for the approved matrix. The earlier fixed-grid reference used 768-dimensional CLS features and training-matched validation thresholds. Its two-condition commands and transfer alternatives are historical. The [experiment plan](EXPERIMENT_PLAN.md) governs current evaluation.
