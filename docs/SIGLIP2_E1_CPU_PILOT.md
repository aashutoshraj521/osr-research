# SigLIP 2 E1 CPU pilot plan

**Status** Prepared on 2026-12-30. Execution is pending. This pilot ends at known-validation calibration. Final held-out evaluation needs a separate authorization.

1. Use the isolated C-drive checkout and its project virtual environment. Confirm the Git revision, clean tree, exact evaluation approvals and the validated dataset receipt. Check the best checkpoint against the E1 final registry and the recorded digest `230805a3273e8690bb617c4183c77157e0d655703b1750335bbd0af3703130da`. Verify the E1 recipe, class split, bucket bank and ordered text cache against its training provenance. Use the actual recipe recorded by the completed run.
2. Prepare a fresh pilot directory under `C:/OSR-Training/analysis/`. Use a read-only snapshot of the completed E1 run as the source for a separate pilot copy, preserving its `siglip2/repeat-1/SIGLIP2-E1` layout. The runner acquires a writer lock in its run directory. Point it to the pilot copy and use a separate verified text cache copy. Keep all outputs outside the production tree.
3. Set `CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` in the pilot process. Use `--device cpu`. Verify CUDA remains uninitialized and record CPU time, peak memory and the exported row counts. Use the existing E1 original reference view with the study bucket bank.
4. Export only the known-training and independent known-validation partitions. Reuse existing verified exports with matching provenance where available. For each missing partition use the following template with the resolved paths. Keep one classifier parameter package across both exports.

```powershell
.\.venv\Scripts\python.exe -B scripts/siglip2.py features `
  --profile SIGLIP2-E1 --repeat 1 --device cpu --condition original `
  --data C:/OSR-Training/study/dataset.json --bucket-bank C:/OSR-Training/study/bucket_bank.json `
  --run-dir $pilotRunRoot --config $verifiedRecipe --cache-dir $pilotTextCache `
  --partition $partition --representation pooled --classifier-parameters $classifierPackage `
  --output $partitionExport
```

5. Use the approved scoring configuration and operation-specific approvals with `scripts/osr.py`. Run `inspect-artifacts` on both exports. Start with MLS and check the native concept columns. Fit once on known training. Calibrate once on known validation. Verify the sorted inclusive 95% cutoff, actual acceptance, ties and frozen calibration digest for each score. Check the classifier prediction against the raw-logit argmax. If the approved pilot includes COSTARR, run `verify-detector` on the exact fitted export before calibration. Record blocked fits separately.
6. Save the input and output hashes, approvals, validation evidence and resource measurements. Check synthetic tied scores, disjoint sources, missing tiers, duplicate rows and cross-view threshold mismatches using `tests/test_semantic_difficulty.py`. Stop before any test feature export, test scoring or unknown-class performance calculation. A later authorized run can reuse compatible frozen artifacts and evaluate both views.
