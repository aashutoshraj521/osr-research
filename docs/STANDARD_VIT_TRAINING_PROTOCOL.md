# Standard ViT training and evaluation

The two primary profiles are `VIT-E01` for original RGB and `VIT-E02` for matched foreground. Each trial shares one scratch initial state, the approved class mapping and cohort, and one recipe. Trial IDs 0, 1 and 2 are independent. The [experiment plan](EXPERIMENT_PLAN.md) governs scope and the [verification report](STANDARD_VIT_VERIFICATION_REPORT.md) records measured evidence.

## Data-free checks

Run from the integrated repository checkout. Use the Python 3.12 environment already provisioned for this repository.

```powershell
$py = '..\test research\.venv\Scripts\python.exe'
& $py -B -S scripts/standard_vit.py --help
& $py -B -S scripts/standard_vit.py validate-config
$checkRoot = Join-Path ([IO.Path]::GetTempPath()) ('osr-vit-check-' + [Guid]::NewGuid().ToString('N'))
& $py -B scripts/standard_vit.py smoke --device cuda:0 --output "$checkRoot/smoke"
& $py -B scripts/standard_vit.py assess-resources --recipe tests/fixtures/standard_vit_resource_recipe.json --device cuda:0 --classes 3 --micro-batches 1 2 4 --warmup 2 --timed 4 --output "$checkRoot/resources.json"
```

The resource recipe is a synthetic fixture. The assessor bounds the workload and times warmed-up synthetic steps, including gradient accumulation and AdamW. Forward and backward intervals are per micro-batch and the update interval is per effective batch. Measurements cover the selected GPU, precision, class count and recipe. Actual DataLoader performance, throughput and a full training budget remain dataset-dependent.

## Inputs for a future production run

- Write the dataset specification JSON outside Git. It has five path fields, `bbox_root`, `foreground_root`, `class_split`, `cohort` and `production_config`. Paths resolve relative to the specification file. Use the same effective production YAML used by the canonical build. Paths inside that YAML follow the build command's path conventions.
- The WNID JSON has arrays `known_train`, `known_validation`, `known_test`, `unknown_validation` (optional) and `unknown_test`, and an optional `unknown_difficulty` mapping for approved unknown test labels. The known training array gives the class index order. The matched cohort CSV maps `instance_id` to `partition`. One canonical manifest supplies target identity, source identity and digests for both conditions. The receipt records repeated photograph exposures, multi-label annotations, conflicting labels and known training images with annotated unknowns.
- Copy [the recipe template](../configs/standard_vit_recipe.template.json) to an external file and fill every placeholder with reviewed values. The template is intentionally invalid until populated. The recipe controls optimization, precision, accumulation, augmentation, normalization, resize resampling, shared checkpoint-selection condition and known validation acceptance. Use a positive `gradient_clip` or null. Supply RGB triplets for `mean` and `std`, two AdamW `betas`, `fp32`, `bf16` or `fp16` precision, `bilinear` or `bicubic` resampling, and `original` or `foreground` as the shared checkpoint-selection condition. Selection is by known validation top-1, with ties going to the earliest epoch.
- Validate the approved cohort and review the receipt. If conflicts or annotated unknown exposure are present, record their disposition and revise the cohort only according to the approved policy. Apply the same approved cohorts and exclusions to both conditions. Provide the reviewed annotation disposition document even when the audit has no unresolved cases.
- Assess the completed recipe with the exact class count and device, including its actual micro-batch size. An approval document must bind the resource report, the annotation policy document and the validated dataset receipt. Obtain its exact SHA-256 from the researcher who approved the contents. The tool does not establish a researcher's identity from a name or Boolean in the file.

The approval JSON fields are shown below. Get `dataset` verbatim from the validated receipt. Use file SHA-256 for the receipt, annotation policy and resource report and the canonical JSON recipe digest from the resource report. `repository_commit` is the full approved Git SHA. Use `scratch` as `initialization` for both primary runs.

| Field | Required value |
| --- | --- |
| `schema` | `1` |
| `model` | `vit_base_patch16_224` for ViT and `hiera_base_224` for Hiera |
| `sampling` | Researcher-approved `matched_instance_exposures` |
| `dataset` | Receipt's complete `dataset` object |
| `dataset_receipt_sha256` | SHA-256 of the exact receipt bytes |
| `recipe_sha256` | Resource report's recipe digest |
| `initialization` | `scratch` |
| `repository_commit` | Clean verified checkout SHA |
| `resource_evidence_sha256` | SHA-256 of the resource JSON |
| `annotation_policy_sha256` | SHA-256 of the reviewed annotation policy |
| `input_policy` | Object with `layout: "letterbox"`, `size: 224`, and the recipe's `resampling`, `mean` and `std` |
| `calibration_policy` | Object with `cohort: "known_validation"`, `transfer: "training_matched"` and the recipe's `known_acceptance` |

Readiness and training recheck current archive bytes against the canonical MD5 and finalized inventory SHA-256. They also recheck source and foreground digests, annotation exposure, approved evidence and the seeded initial tensor state. The archive checks stream the full verified inputs and can take time. Keep artifacts immutable during execution. The researcher's separate authorization for the training launch is represented by `--authorize-training` on both train and resume commands.

## Future commands

Supply external paths and values for the approved study. The commands below are for use after the data and approvals are available. PowerShell arrays use argument splatting.

```powershell
$study = 'D:/OSR-Study'
$recipe = "$study/approved-recipe.json"
$results = "$study/evaluations"
$runRoot = "$study/runs"
$dataArgs = @('--data', "$study/dataset.json", '--receipt', "$study/dataset-receipt.json")
$trialArgs = $dataArgs + @('--run-root', $runRoot, '--trial', '0')
$deviceArgs = @('--device', 'cuda:0')

& $py -B -S scripts/standard_vit.py validate-config --recipe $recipe
& $py -B scripts/standard_vit.py validate-data @dataArgs
$knownClasses = (Get-Content -Raw "$study/class-split.json" | ConvertFrom-Json).known_train.Count
& $py -B scripts/standard_vit.py assess-resources --recipe $recipe @deviceArgs --classes $knownClasses --output "$study/resources.json"
$initial = & $py -B scripts/standard_vit.py initialize @trialArgs --profile VIT-E01 | ConvertFrom-Json
& $py -B scripts/standard_vit.py verify-initialization --initial $initial.initial --sha256 $initial.sha256
$approvalSha = '<researcher-provided approval SHA-256>'
$launchArgs = $trialArgs + $deviceArgs + @('--recipe', $recipe, '--resources', "$study/resources.json",
    '--approval', "$study/approval.json", '--approval-sha256', $approvalSha,
    '--annotation-policy', "$study/annotation-policy.md", '--initial-sha256', $initial.sha256)
& $py -B scripts/standard_vit.py check-readiness @launchArgs --profile VIT-E01
& $py -B scripts/standard_vit.py check-readiness @launchArgs --profile VIT-E02

# Run only under separate production training authorization.
& $py -B scripts/standard_vit.py train @launchArgs --profile VIT-E01 --authorize-training
& $py -B scripts/standard_vit.py train @launchArgs --profile VIT-E02 --authorize-training
& $py -B scripts/standard_vit.py resume @launchArgs --profile VIT-E01 --authorize-training

& $py -B scripts/standard_vit.py evaluate @trialArgs @deviceArgs --profile VIT-E01 --test-condition original --output $results
& $py -B scripts/standard_vit.py cross-evaluate @trialArgs @deviceArgs --output $results
& $py -B scripts/standard_vit.py evaluate @trialArgs @deviceArgs --profile VIT-E02 --output $results --semantic --projection pca
& $py -B scripts/standard_vit.py evaluate @trialArgs @deviceArgs --profile VIT-E02 --output $results --probes "$study/probes.json" --input-gradient
& $py -B scripts/standard_vit.py summarize --run-root $runRoot --evaluations $results --trials 0 1 2 --output "$study/summary.json"
```

Generate the initial state once per trial and supply its file digest to both profiles. The registry stores the tensor and file digests, approval and input digests, Git SHA, environment, epoch history, checkpoint identities and evaluation records. Resume restores the last complete epoch and its RNG and sampler state. Successful evaluation under both input conditions is recorded separately from training completion. The summary writes JSON and Markdown and marks missing measurements as pending.

## Evaluation and diagnostics

Use the [shared semantic reader](SEMANTIC_ANALYSIS.md) to compare current ViT and Hiera feature bundles under a common interface with the four Parquet classifiers.

- The four cross-evaluation cells use two checkpoints and identical final test identities. Fit each MLS, MSP and negative-energy threshold on that checkpoint's training-matched known validation inputs. Transfer it unchanged to both test input conditions. The JSON preserves calibration identities, target, threshold, orientation, test logits and predictions, and both input and training conditions. ROC-derived TNR/FPR at 95% TPR are separate fields from the held-out TNR/FPR at the validation-calibrated threshold. Target-side recalibration would require a separate approved protocol.
- `--semantic` exports pre-head CLS embeddings, which are 768-dimensional for ViT-B/16, with instance, source, class, partition, condition and checkpoint metadata in `cls.pt`. Diagnostics L2-normalize those vectors. Within-class compactness is mean squared distance to the class centroid on labeled known test members. Separation uses mean Euclidean distances between those centroids. Class-identity retrieval uses known training as the gallery and held-out known test as queries, with self and source exclusion. Unknown proximity uses nearest cosine similarity to known-training centroids, with difficulty only from the approved split. Using both input conditions computes within-checkpoint cosine and L2 stability on matched identities. Optional PCA fits two components on known training and projects test inputs. The coordinates are exploratory.
- Probe JSON contains known-test `instance_ids`, optional explicit `swap_donors` mapping target to donor IDs and optional integer `swap_seed` for reproducible uniform source assignment among eligible distinct known-test sources. The evaluator reconstructs native Boolean mask membership from canonical packed metadata, evaluates native background-only, foreground-only and swapped RGB, and also evaluates the geometry-matched natural crop. Donor foreground pixels are zeroed before background resizing. Saved results include both sources, the seed, predictions, accuracy, changes in MLS, and CLS similarity. `--input-gradient` computes absolute target-logit input-gradient mass inside the mask. It runs during diagnostics and leaves the model and attention behavior intact. Attribution and probe effects are descriptive evidence with possible crop, edge and donor-hole artifacts.

## Fixed-resolution reference and dimension buckets

The trained model stays on a fixed 224 × 224 input. `InputTransform` uses the existing aspect-preserving, centered `ablation.letterbox`, then RGB normalization and the paired training flip where enabled. Native adaptive dilation and storage geometry remain part of the finalized preprocessing pipeline. The existing [adaptive resize and bucket prototype evidence](PRE_DATASET_READINESS.md) describes the separate archived work without activating it.

The input adapter accepts a patch-aligned target size for future engineering. `patch_grid(height, width)` reports the row/column grid and rejects dimensions indivisible by 16. A future approved variable-resolution implementation still needs production dimension statistics from approved fitting partitions, a frozen bucket definition, matched sampling and batch scheduling, and a model path that verifies row-major patch grids and interpolates learned spatial positions from the base grid while preserving the CLS position. It must retain fixed-resolution parity and be tested separately before use.

## Conditional transfer

`VIT-F01` and `VIT-F02` retain the inactive local safetensors interface for `vit_base_patch16_224.augreg_in1k`. The loader pins the artifact digest, retains a newly initialized K-way head and supports full-backbone updates. Activating either profile requires separate dataset, recipe and transfer approval and an explicit fallback flag. Actual checkpoint compatibility remains pending an authorized local file. Any fallback decision should use known-class validation and scratch feasibility. [Pinned candidate](https://huggingface.co/timm/vit_base_patch16_224.augreg_in1k/blob/458542882691a06a8b667c6fb5fe5c9573093a81/model.safetensors)

## Post-training OSR

Use `scripts/standard_vit.py features` to export the final pre-logit CLS from a completed run in each required partition. See the [shared scoring runbook](models/OSR_SCORING.md) for the optional classifier parameter sidecar, held-out transfer and approval evidence.

## Proposed pilot optimization policy (unverified)

[`configs/recipes/standard_vit_pilot.json`](../configs/recipes/standard_vit_pilot.json) records the proposed pilot candidate for the preserved supervised ViT-B/16 baseline (`VIT-E01` / `VIT-E02`, keeping [`configs/standard_vit_recipe.template.json`](../configs/standard_vit_recipe.template.json) fail-closed): reference batch `128`, peak LR `2.5e-4` (bounded sweep `{1.25e-4, 2.5e-4, 5.0e-4}`), `min_lr = 1%` (`2.5e-6`), WD `0.05`, AdamW betas `(0.9, 0.999)`, ~5% linear warmup. Pilot values are not empirically verified; recompute `epochs` and `warmup_updates` from finalized `N` before pilot execution. Primary ViT-B/16 study is two-stage SupCon ([`docs/models/VIT_SUPCON.md`](models/VIT_SUPCON.md)).
