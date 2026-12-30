# Post-training open-set scoring

Use one frozen classifier per trained checkpoint to test whether foreground training improves rejection of semantically adjacent unknowns. Fit each scorer on the checkpoint’s approved known-training view, calibrate it on independent known validation in that view, and reuse the same detector and calibration file on both held-out views. The official SigLIP 2 pretrained reference uses the approved selection view for fit and calibration. Its external pretraining may have exposed it to downstream unknowns.

The primary endpoint is AUOSCR, the area under the OSCR curve. Compare foreground-trained minus original-trained performance within the same test view, architecture, method and seed. Retain all four train/test combinations and report the pretrained reference separately. The approved geometry-matched E3/E4 comparison remains the narrower background-removal experiment. Treat the other endpoints and distribution diagnostics as exploratory. Evidence of a performance difference should be interpreted with the matched representation and background-intervention measurements. See the [experiment plan](../EXPERIMENT_PLAN.md) and [semantic diagnostics](../SEMANTIC_ANALYSIS.md).

## Semantic difficulty reports

Use [evaluate_study.py](../../scripts/evaluate_study.py) with the approved study, frozen bucket bank and operation-specific approvals. Use a fresh output directory for this protocol. The full lifecycle reads classifier exports once per requested partition and view. It scores each detector once per view and reuses those scores for the primary summaries. MLS also carries SigLIP 2 maximum cosine, maximum native sigmoid and MCM from the same feature pass. Each native score gets its own known-validation cutoff. kNN sensitivities reuse the existing search and per-k calibration. The separately approved OvR route reports its own predictions and the original predictions. These secondary scores have no effect on the primary detector count.

The per-view JSON retains pooled fields in `metrics`. The `difficulty.easy` and `difficulty.hard` entries use the same fields. All three share detector and calibration SHA-256, the inclusive frozen threshold and the identical known test cohort. `easy_minus_hard` subtracts the Hard value from Easy for AUROC, AUOSCR and unknown rejection. The `semantic_protocol` object binds the manifest and held-out cohort. Unknown rows require the exact recorded tier and WNID. Duplicate instances and sources crossing groups fail validation.

- AUROC integrates known acceptance against unknown false acceptance. AUOSCR integrates correctly classified and accepted known instances divided by all known instances against the same false acceptance axis. PR-AUC is trapezoidal with known positives and an initial precision of one at zero recall. Equal scores enter the sweep as a block.
- FPR@95TPR uses the first test sweep point reaching at least 95% known acceptance. TNR@95TPR is its complement. Report the actual TPR at that point. Operational acceptance and rejection use only the independent known-validation cutoff. Unknown false acceptance equals one minus rejection.
- Closed-set Top-1, balanced accuracy and macro-F1 use all known test predictions before thresholding. Balanced accuracy averages recall across present classes. Report the rate and count of correct accepted known instances. Count distinct source image IDs separately from instances and classes.
- The class-balanced rejection rate averages per-WNID rejection. Each class includes counts, rejection, false acceptance, nearest taxonomic neighbour, similarity and up to ten most frequent accepted predictions. Break frequency ties by classifier index. [Semantic analysis](../SEMANTIC_ANALYSIS.md) defines the exploratory rank correlation.
- Paired comparisons use right minus left. Each bootstrap draw resamples sources with replacement within known, Easy and Hard. Retain all boxes of each source and use identical multiplicities for both checkpoints, both test views and all scores of the same comparison. Recompute the gap on each draw. Use the 2.5th and 97.5th percentiles. Macro averages use represented classes within each draw. The study CLI defaults to 1,000 draws. Set `--bootstrap 0` to omit intervals.

The study report links the architecture reports, paired JSON and hash-indexed bundles under `semantic-difficulty`. Each architecture and detector bundle contains `metrics.csv`, `classes.csv`, `paired.csv` when pairs exist, and PNGs showing ROC, OSCR and class similarity versus rejection. Per-view JSON retains full curves and confusion counts. The index binds the source report digests, comparison digest and output hashes. Resume verifies the files and reuses matching comparison results. Historic schema-1 pooled reports remain readable. Keep historical and extended reports in separate summaries.

For the unfine-tuned reference use the separate `SIGLIP2-PRETRAINED` profile, the fixed foreground reference and both common views. Record its possible external unknown-class exposure. Exclude it from the 30 runs and E1–E5 contrasts. See the [CPU-only E1 pilot plan](../SIGLIP2_E1_CPU_PILOT.md) for the pre-test checks.

## Detectors

Higher scores always indicate greater known-class compatibility. All primary metrics use the original classifier prediction, including the correct-classification part of OSCR. The fitted class from a statistical scorer (or native OpenMax `K+1` decision) is reported separately as a diagnostic. Use density scores within compatible feature spaces and dimensionalities.

| ID | CLI method | Fit and knownness |
| --- | --- | --- |
| S01 | `mls` | Maximum raw logit. |
| S02 | `energy` | Negative energy, `T logsumexp(logits/T)`, with finite positive `T` and stable max subtraction. |
| S03 | `gaussian` | Per-class mean and diagonal maximum-likelihood variance, `M2_k/N_k`. The score is the largest `-0.5 [D log(2π) + sum(log(v_k)) + sum((z-μ_k)^2/v_k)]` using the floored variances. |
| S04 | `mahalanobis` | Fit Ledoit–Wolf to all class-centered residuals with `assume_centered=True`, empirical normalization `1/N` and `store_precision=False`. Factor the shrunk covariance once and return negative minimum squared distance in the whitened space. |
| S05 | `gmm` | Per-class diagonal GaussianMixture fitted by scikit-learn EM. Return maximum class-conditional log-density using log-sum-exp over weighted components. Select a component count per class via training BIC. |
| S06 | `costarr` | Multiply the predicted class’s global min–max normalized raw logit by the shifted cosine between the concatenated classifier features and the predicted class prototype. |
| S07 | `euclidean` | Negative minimum squared Euclidean distance to the native-feature class means. Uses equal dimension weights. |
| S08 | `cosine` | L2-normalize training rows, average by class and renormalize each mean. Return the maximum dot product with the L2-normalized query. Positive scaling of an individual vector leaves its direction unchanged. |
| S09 | `msp` | Maximum Softmax Probability from raw classifier logits with numerically stable max-subtraction. Reuses raw logit exports across all six architectures without modifying any training objective. |
| S10 | `openmax` | Bendale & Boult (CVPR 2016, `arXiv:1511.06233`). Uses original pre-Softmax class activation vectors, per-class MAVs from correctly classified `known_train` rows, `eucos` distance (`eu/200 + cos_dist`), Weibull upper-tail fits (`tail_size=20`, `alpha=10` provisional), rank-weighted attenuation, and unknown pseudo-activation mass redistribution. Returns `K+1` probability vector (`P_0` unknown) and knownness `1 - P_0`. Native OpenMax class decisions reported separately; primary metrics preserve original classifier predictions. |
| S11 | `knn` | Sun et al. (ICML 2022, `arXiv:2204.06507`). Exhaustive chunked exact kNN over L2-normalized native pooled `known_train` embeddings (`k=20` provisional; sensitivity `k ∈ {5, 10, 50, 100}` non-selected diagnostics only). Knownness `-d_k = -sqrt(max(0, 2 - 2 cos_k))` with strict source-image exclusion via SHA-256 digests and pickle-free storage. |

### OpenMax (`S10`) EVT Backend Note

Original Bendale & Boult code uses C++ `libMR` (`MetaRecognition::FitHigh`). Because `libmr` is not installed in the active environment (and packages must not be modified while an active pilot uses `.venv`), [`src/osr/openmax.py`](../../src/osr/openmax.py) fits the 2-parameter Weibull MLE with `scipy.stats.weibull_min.fit(tail, floc=0)`. Detector diagnostics explicitly record `libmr_exact_reproduction: false` and `evt_backend: "scipy.stats.weibull_min(floc=0)"`. Following Algorithm 1 verbatim, negative pre-softmax logits reduce `v_hat_0`; this known property is documented transparently. Insufficient correctly classified support (`< tail_size`), zero-spread tails, or non-finite parameters block fitting explicitly (`FitBlocked`).

### kNN (`S11`) Resource & Exactness Guarantees

- **Exact search only**: chunked query × gallery blocks (`query_chunk_rows=256`, `gallery_chunk_rows=4096`, `gallery_dtype="float32"` default) using `np.argpartition` — never allocates a dense `[N_query, N_gallery]` matrix and never substitutes approximate search or subsampling.
- **Storage & memory**: `412,580 × 768` float32 ≈ `1.27 GB` gallery (`~3.38 GB` for 2048-D ResNet-50) plus `~13.2 MB` SHA-256 source digests (`uint8 [N, 32]`) and `~3.3 MB` labels. Package reader `max_bytes` scales from `config["resources"]["memory_mib"]` when loading `knn` packages (default `512 MiB` preserved for all other detectors). Reports `fit_seconds`, `elapsed_seconds`, `chunk_matrix_peak_bytes`, `estimated_peak_bytes`, and `gallery_storage_bytes`.

### Secondary Frozen-Feature One-vs-Rest Evaluator (`src/osr/ovr.py`)

Strictly a **secondary diagnostic evaluator** (not counted in the `11` primary detectors or `660` primary detector evaluation combinations, and never modifying backbone weights):
- Fits `K` independent binary logistic classifiers (vectorized linear + sigmoid head) on frozen native pooled `known_train` embeddings using weighted binary cross-entropy (`class_balanced`: `pos_weight_k = (N - n_k) / n_k`, also supports `uniform_k_minus_1` and `none`).
- Deterministic SHA-256-derived initialization (`master_seed: 42`), epoch selection exclusively on independent `known_validation` (never `unknown_test`), and threshold calibration on `max_k sigmoid(z_k)` at `95%` known-validation acceptance.
- Reports unknown rejection (both with OvR predictions and with preserved primary classifier predictions), OvR class predictions, and classification accuracy separately.
- For **SigLIP 2**, native image-text sigmoid scores remain distinct from the independently fitted frozen-feature OvR head.
- Known geometric caveat: linear OvR trained on simplex-like known classes can assign positive scores in the negative orthant opposite known class centroids; interpret jointly with kNN/distance detectors.

The Gaussian absolute/relative floor is `max(absolute_floor, relative_floor × sum_k sum_d M2[k,d]/(N × D))`. Per-class diagnostics include count, independent sources, constant dimensions and floored dimensions. A shared covariance Gaussian with equal class treatment would yield the same ranking as S04, since all classes share the log determinant. S03 uses class-specific diagonal covariance. Class sizes do not enter scores as priors. Log-density is an uncalibrated compatibility score.

Ledoit–Wolf shrinks toward `trace(empirical_covariance)/D × I`. A singular empirical covariance can be usable after shrinkage. Nonfinite residuals, insufficient support, nonpositive trace and unsuccessful Cholesky factorization block publication. The default extra jitter is zero. A positive approved jitter would be added to the covariance diagonal after shrinkage.

GMM tries `1, 2, 4, 8` components in ascending order. The library computes `BIC = -2 log L + ((M-1) + 2MD) log N_k`. The smaller model wins when BIC differs by at most `bic_atol`. Extra candidates need the configured independent-source count and effective membership. Nonconvergence, nonfinite fit, covariance at or below zero, and degenerate weights disqualify a candidate. A class with no valid candidate blocks the fit. The fit record retains candidate reasons, BIC, seed, iterations and membership. Selected covariance vectors, means and weights are stored in the numerical package.

Published work establishes the scoring references and the statistical motivation. This implementation uses final pooled features with no Mahalanobis input perturbations or multi-layer fusion, post-training Gaussian fitting with no joint Gaussian objective, and the existing raw-logit and energy rules with this study’s data and training. [Vaze et al., MLS](https://arxiv.org/abs/2110.06207) · [Liu et al., energy](https://arxiv.org/abs/2010.03759) · [Sun et al., Gaussian learning](https://arxiv.org/abs/2003.08823) · [Lee et al., Mahalanobis](https://arxiv.org/abs/1807.03888) · [LedoitWolf](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html) · [GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html)

## COSTARR

For correctly classified known-training rows, take the minimum and maximum over every raw class logit. Let `F` be the actual classifier input, `W_k` its class weight and `C_k = [F; F ⊙ W_k]`. Fit `prototype_k = mean(C_k)` within correctly classified rows of class `k`. At inference take `m = argmax(raw_logits)` and `λ = clip((l_m-min)/(max-min),0,1)`. Score `λ(1+cos(C_m,prototype_m))/2`. The raw argmax resolves clipping-induced ties. Bias remains in the raw logits and reconstruction, and the Hadamard vector uses the weights alone. The two concatenated halves retain their original scale. A missing prototype, zero cosine norm or invalid logit range blocks the relevant operation. [Rabinowitz et al., `3.3](https://arxiv.org/html/2508.01087v1#S3.SS3)

The official repository was inspected at `0676e762ef02475c6cbe8a56338accf344f8d11b`. Its driver filters correctly classified training rows and its scoring code uses raw argmax, clipped global extrema and shifted cosine. At that revision the setup code references undefined `std` and `hstd`, and the scoring code tries to unpack two entries from the stored four-field tuple. The intended class model contains the two means. The reference initializes the output matrix to zeros and iterates fitted classes only. Our implementation explicitly rejects missing class models, and rejects zero-norm inputs where the reference cosine uses a denominator floor. The repository listed no license file at the inspected revision. The implementation derives independently from the paper and uses this study’s known-validation threshold. [Pinned official code](https://github.com/Vastlab/COSTARR/tree/0676e762ef02475c6cbe8a56338accf344f8d11b)

| Architecture | Native pooled export | COSTARR input and effective logit layer |
| --- | --- | --- |
| ViT-B/16 | 768, timm pre-logit CLS | Final normalized pre-logit CLS, `head` |
| Hiera-Base | 768, upstream pooled pre-logit vector | Pooled output from `forward_head(pre_logits=True)`, `backbone.head.fc` |
| DINOv3 ViT-B/16 | 768, EMA teacher normalized CLS | Final CLS, no concatenation, trained `head`. Export records the teacher SHA-256. |
| ConvNeXt V2-Base | 1024, classifier pre-logits | Pooled classifier feature after the head normalization, `head.fc`. Use the classifier-stage checkpoint. |
| ResNet-50 V1.5 | 2048, native global average pooling | Flattened pooled feature, `backbone.fc` |
| SigLIP 2 Base/16 | 768, native attention pool | Unit-normalized visual vector, `W_k = exp(logit_scale) × text_unit_k` and shared learned bias broadcast to `K`. |

The SigLIP 2 adaptation preserves the checkpoint’s learned scale exactly once and binds the ordered text cache. The raw matching logits remain the input to MLS and energy. Density and centroid methods use the native pooled embedding. COSTARR uses the unit-normalized visual classifier input. Reconstruct logits as `F @ W.T + b` during the full training scan and every COSTARR score pass. The evaluation command also requires a separately approved passing real-feature verification report. Logit parity is pending on all six architectures.

## Artifact and split contract

Use current Parquet feature exports with the canonical source image ID, instance ID, box index, source split, WNID, partition, condition, difficulty, label, raw logits, original prediction and native pooled vector. Native dimensions and normalization conventions are validated against the architecture table. Export metadata binds model variant, checkpoint, experiment, training and reference condition, run/seed, dataset/cohort, resolved recipe and feature-transform digests, class mapping, clean export revision and software versions. Array widths come from the fixed-size Arrow schema. COSTARR exports add `classifier_input` and bind one numerical classifier package per checkpoint. Keep the file paths outside Git.

Rows are joined by instance ID to the canonical approved cohort, then checked against source and other row identities. Artifact order is preserved in outputs and is irrelevant to matching paired results. Missing and duplicate instances, schema mismatch, incompatible checkpoints, stale fingerprints, invalid score inputs and label inconsistencies stop the operation. The canonical receipt checks cross-partition source and exact duplicate separation. The approved cohort and its repeated-source policy determine the training rows. Independent-source minima measure support without adding weighting rules.

Fit accepts `known_train` in the checkpoint reference view. Calibration accepts `known_validation` in that view. Evaluation requires both `known_test` and `unknown_test` in a single held-out view. Features must cover the entire approved cohort slice for the selected operation. If the researcher approves a smaller first verification run, use a canonical, separately approved real-image cohort and matching checkpoint/receipt evidence. Export and analyze controlled background perturbations through the existing diagnostic path. Keep them out of detector fits, calibration and final canonical comparisons.

Calibration selects the `ceil(0.95 × N_val)`-th largest score and accepts `score ≥ threshold`, including all tied scores. Record the achieved acceptance, score quantiles, tie count, artifacts and threshold. Test-swept FPR/TNR at 95% TPR comes from the test ROC’s first inclusive point that reaches the target. Operational known acceptance, correctly classified and accepted proportion, unknown rejection and false acceptance use the frozen validation threshold. Held-out acceptance can differ from 95%. Report known top-1, AUROC, OSCR curves/AUOSCR, and hard/easy results when the canonical difficulty groups exist.

## Configuration and resource estimates

[Reference JSON](../../configs/osr.json) starts with `production_enabled: false`, seed 42, float64 fitting and native pooled inputs. Optional PCA accepts an explicitly approved dimension of 64, 128 or 256. It fits full SVD on known training, rejects dimensions above numerical rank, persists means/components/explained variance and reuses the basis across views. MLS, energy and COSTARR use their prescribed logit or classifier feature paths without PCA. Every PCA run is tied to its own checkpoint and configuration.

Provisional settings are energy `T=1`, Gaussian floors `1e-8` and `1e-6`, two independent sources per Gaussian/Mahalanobis class, Ledoit–Wolf block size 256 with zero extra jitter, and GMM minimum 10 independent sources per candidate component, effective membership 5, weight floor `1e-12`, BIC absolute tolerance `1e-8`, 3 initializations, 200 iterations, `tol=1e-3`, `reg_covar=1e-6` and `kmeans` initialization. COSTARR reconstruction uses FP32-compatible provisional absolute and relative tolerances of `1e-5`. The method implementation must remain immutable across paired runs. Review support, conditioning, documented tolerances and computational budgets using known-training and validation evidence before production. Unknown test results must never drive those choices.

Default CPU controls are 4 threads, 512 rows per batch, 32 classes per scoring block and a provisional **49152 MiB** (`48 GiB`, raised from `8192 MiB` on `2026-12-29` against `127.65 GiB` system RAM / `101.25 GiB` available) fitting/storage budget. For `N_train = 412,580`, `K = 700`, `N_max = 1,276`, and `float64` precision, exact estimator guards are: `Mahalanobis` `12,147.3 MiB` (`768-D`) / `16,212.4 MiB` (`1024-D`) / `32,552.8 MiB` (`2048-D`), optional full-SVD `PCA` `16,970.2` / `22,643.0` / `45,413.9 MiB`, `GMM` `281.8` / `375.3` / `749.6 MiB`, `OpenMax` `6,619.5 MiB`, and exact `kNN` (`float32` gallery) `1,236.5` / `1,643.4` / `3,271.0 MiB` (`float64`: `2,445.2` / `3,255.0` / `6,494.3 MiB`). All fail-closed checks, full dimensionality, and exact fitting remain preserved. Let `N` be training rows, `Nmax` the largest class, `K` known classes, `D` fitted width and `Mmax` the largest allowed mixture. The estimators use the following approximate resource scaling. Guard estimates account for multiple arrays but depend on the library version and are not RSS predictions.

| Operation | Principal time and memory terms |
| --- | --- |
| Gaussian and centroids | Fit scans `O(ND)`, plus class separation diagnostics `O(K²D)`. Parameters `O(KD)`. Gaussian and centroid scoring compares `K` classes in bounded row/class blocks. |
| Mahalanobis | Exact residual storage `8ND` bytes, with fit guard approximately `8(5ND+8D²)` plus read workspace. Shrinkage/covariance work scales with `ND²` and factorization with `D³`. Persist `8(D²+KD)` bytes of arrays. |
| GMM | Fits one class at a time with row-group pruning when Parquet statistics permit it. Exact EM time scales with candidate count, initializations, iterations, rows, width and components. Guard includes roughly `8Nmax(8D+12Mmax)` and output/workspace arrays. Padded arrays use about `8K Mmax(2D+1)` bytes. |
| COSTARR | `O(NKD)` reconstruction during fit and score-time parity checks. Prototypes/effective weights require about `8(3KD+K)` bytes. |
| Optional PCA | Exact full SVD. Guard accounts for seven full dense matrix equivalents plus covariance and read workspace. |

Exact Mahalanobis and PCA stop at the memory gate if they exceed the configured RAM budget. The implementation uses an in-RAM matrix for these fits. It does not imply a disk mapping would bound the library’s copies. GMM recovery stores small per-class numerical files under the compatible input/configuration fingerprint. Reserve disk for feature Parquet shards, per-class checkpoints in the optional GMM workspace, the completed detector and per-row test reports. The CLI records elapsed time, file bytes and process peak working set. Measure actual usage on approved real features. No automatic subsampling or approximate EM is used.

The numerical package is a single atomic ZIP with JSON and hashed NPY members, loaded without pickle. A failed mixture fit can retain usable class checkpoints and a blocked report, without publishing a fitted detector. Keep all evidence plus the classifier, run and feature fingerprints. GMM and bootstrap seeds derive from the repository’s SHA-256 scheme with master seed 42. The paired bootstrap samples source groups within known/unknown strata and uses the same draw for both checkpoints. The summary also reports seed-level dispersion and cross-view rejection consistency. Use the existing semantic diagnostics for native feature geometry, adjacent-unknown distance and background interventions. Detector diagnostics record within-class dispersion, nearest-centroid separation, covariance conditioning and effective rank where applicable.

## Windows execution after authorization

The commands below use the repository root. Substitute the approved external paths, profile, exact evaluated checkpoint, stage, repeat, signed-off config and researcher-provided digest. The existing environment was inspected without upgrading it. Provide the dependencies from [requirements-osr.txt](../../requirements-osr.txt) in an appropriately managed environment before fitting.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
$study = 'C:/OSR-Training/study/dataset.json'
$receipt = 'C:/OSR-Training/v1.3-c0/dataset-receipt.json'
$run = 'C:/OSR-Training/study/recognition'
$out = 'C:/OSR-Training/study/scoring/selected-checkpoint'
$cfg = 'C:/OSR-Training/study/approved-osr.json'
$weights = "$out/classifier.zip"
$vitProfile = 'VIT-E1'
$hieraProfile = 'HIERA-E1'
$view = 'original'
$partition = 'known_train'
$parquet = "$out/$view-$partition.parquet"
& $python -B scripts/osr.py --config $cfg validate-config
~~~

Use the ViT/Hiera dataset specification and its receipt for those two CLIs, and the paired-options specification for the four other CLIs. Run the applicable exporter for each of the six slices (training and validation in the reference view, known and unknown test for both views). Use the same `$weights` for one checkpoint and a separate output directory for each checkpoint. These are command forms for six different models. Substitute the selected profile and stage for the checkpoint being exported.

~~~powershell
& $python -B scripts/vit_supcon.py features --data $study --receipt $receipt --run-root $run --trial 0 --profile $vitProfile --condition $view --partition $partition --classifier-parameters $weights --output $parquet
& $python -B scripts/hiera_mae.py features --data $study --receipt $receipt --run-root $run --trial 0 --profile $hieraProfile --condition $view --partition $partition --classifier-parameters $weights --output $parquet
& $python -B scripts/dinov3.py features --data $study --run-dir $run --profile DINOV3-E1 --source-stage ssl --test-condition $view --partition $partition --classifier-parameters $weights --output $parquet
& $python -B scripts/convnextv2.py features --data $study --run-dir $run --profile CONVNEXTV2-E1 --stage finetune --condition $view --partition $partition --classifier-parameters $weights --output $parquet
& $python -B scripts/resnet50.py features --data $study --run-dir $run --profile RESNET-E1 --repeat 1 --condition $view --partition $partition --classifier-parameters $weights --output $parquet
& $python -B scripts/siglip2.py features --data $study --run-dir $run --profile SIGLIP2-E1 --repeat 1 --condition $view --partition $partition --representation pooled --classifier-parameters $weights --output $parquet
~~~

For the pretrained SigLIP 2 comparator use `--profile SIGLIP2-PRETRAINED`, the locally pinned `model.safetensors` and the approved selection view for fitting and calibration. The downstream recognition approval argument is omitted for that comparator.

Each OSR operation approval augments the [canonical production receipt](../PRODUCTION_APPROVAL.md). It grants only the operation and inputs specified by the researcher. The CLI recomputes the checkout, canonical study, receipt and archive evidence before numerical work. Obtain the SHA-256 of the exact operation approval bytes through the researcher’s trusted channel.

| Approval JSON field | Required value |
| --- | --- |
| `schema` | `1` |
| `operation`, `method`, `view` | Exact CLI operation, method ID (null for inspection) and image view |
| `partitions`, `refit` | Sorted logical partition list and boolean reflecting `--refit` |
| `repository_commit`, `scoring_config_sha256` | Full clean checkout commit and canonical config digest from `validate-config` |
| `dataset`, `dataset_receipt_sha256` | Exact dataset object in the approved receipt and receipt file digest |
| `recognition` | Object with `model`, `recipe_sha256`, `source` (`trained` or `pretrained_reference`), `run` (export’s `seed_identity`), `profile` (export’s `experiment`) and `training_condition` (null for pretrained) |
| `inputs` | Object with `checkpoint_sha256`, ordered `features_sha256` list, `detector_sha256`, `calibration_sha256`, `classifier_parameters_sha256`, `verification_sha256` and `recognition_approval_sha256`. Use null for inputs absent from the invocation. |

The recognition stage receipt must separately match the model, classifier-stage recipe and dataset. For example, use `linear:ssl` or `linear:gram` for DINOv3, `finetune` for the main ConvNeXt classifier and `train` for ResNet-50 or trained SigLIP 2. Record new operation approval files outside Git. The following sequence shows COSTARR, with another approval for each operation and each view. For other methods set `--method` accordingly and omit the classifier parameter and verification arguments. For GMM the fit command may include `--workspace "$out/gmm-work"`.

~~~powershell
$common = @('--data', $study, '--receipt', $receipt, '--checkpoint', $checkpoint,
            '--recognition-approval', $recognitionApproval)
$fit = @('--features', "$out/$view-known_train.parquet", '--view', $view)
$val = @('--features', "$out/$view-known_validation.parquet", '--view', $view)
& $python -B scripts/osr.py --config $cfg inspect-artifacts @common @fit --partition known_train --approval "$out/inspect-approved.json" --approval-sha256 $inspectSha
& $python -B scripts/osr.py --config $cfg fit @common @fit --method costarr --classifier-parameters $weights --output "$out/costarr.zip" --approval "$out/fit-approved.json" --approval-sha256 $fitSha
& $python -B scripts/osr.py --config $cfg verify-detector @common @fit --method costarr --detector "$out/costarr.zip" --classifier-parameters $weights --class-limit 3 --output "$out/costarr-verified.json" --approval "$out/verify-approved.json" --approval-sha256 $verifySha
& $python -B scripts/osr.py --config $cfg calibrate @common @val --method costarr --detector "$out/costarr.zip" --output "$out/costarr-calibration.json" --approval "$out/calibration-approved.json" --approval-sha256 $calibrationSha
foreach ($testView in 'original','foreground') {
    & $python -B scripts/osr.py --config $cfg evaluate @common --view $testView --features "$out/$testView-known_test.parquet" "$out/$testView-unknown_test.parquet" --method costarr --detector "$out/costarr.zip" --calibration "$out/costarr-calibration.json" --verification "$out/costarr-verified.json" --output "$out/costarr-$testView.json" --approval "$out/$testView-approved.json" --approval-sha256 $testApprovalHashes[$testView]
    if ($LASTEXITCODE -ne 0) { throw "OSR evaluation failed for $testView" }
}
$results = @(Get-ChildItem 'C:/OSR-Training/study/scoring' -Recurse -File -Include 'costarr-original.json','costarr-foreground.json' | ForEach-Object FullName)
& $python -B scripts/osr.py summarize --results $results --bootstrap 2000 --output 'C:/OSR-Training/study/scoring/costarr-summary.json'
~~~

For pretrained SigLIP 2, remove the `--recognition-approval` pair from `$common`. The summary bootstrap count is optional. Obtain approval for the independently selected repeated-seed and inferential analysis choices before reporting scientific conclusions.

## Deferred real-feature verification

- Check exact cohort coverage, stable raw classifier prediction and source separation using `inspect-artifacts` and the canonical receipt. Inspect exact duplicate disposition. Exercise expected failures with deliberately mismatched evidence for approved real files and confirm no detector is published.
- Run `verify-detector` on the fitted real training features. Compare Gaussian population moments and diagonal SciPy log-density, observed regularization and natural constant dimensions. Compare class-centered Ledoit–Wolf covariance and Cholesky scoring to a reference shrinkage fit and direct solve.
- Review GMM candidate diagnostics for all classes. Verify selected BIC with the explicit free-parameter count, compare selected likelihoods against scikit-learn and examine component weights, records for low support and failed convergence.
- Check COSTARR prototype means, global extrema over all class logits and the scalar reference formula. Reconstruct the logits on all fitted rows. For SigLIP 2, verify normalized visual input, cache ordering, one learned scale and broadcast bias directly against the checkpoint.
- Verify numerical roundtrip, score finiteness, batch-size invariance and sample order. Use an explicitly approved `--refit` to compare repeated parameters and a larger `--class-limit` to extend direct comparisons to more classes. Review PCA rank and load the fitted basis on each view if the approved diagnostic enables PCA.
- Independently sort the known-validation scores from the frozen detector and confirm the requested order statistic, inclusive ties and repeated threshold. Compare test rankings against shared metrics and compare both test reports for identical detector and calibration fingerprints, original classifier predictions and fixed held-out identities.
- Inspect peak memory, elapsed time, partial GMM recovery and reported gaps before running the full factorial comparison. Record numerical results, deviations and resource evidence when those checks run.

## Universal single-seed policy & 60-cell / 660-combination common evaluation orchestration (2026-12-29)

Initial detector fitting, calibration, and evaluation run on the **`1` initial repeat** (`master_seed: 42`) per checkpoint. [`scripts/evaluate_study.py`](../../scripts/evaluate_study.py) (`schema: 2`, `osr_common_evaluation_v3`) plans and executes (`--execute-all`) all **`6 × 5 × 2 = 60` primary model-by-view combinations** (`10` per architecture, `180` reusable feature exports, **`11` primary detectors `S01`–`S11` → `660` primary detector evaluation combinations** plus `verify-detector`, SigLIP 2 VLM scores, separate secondary frozen-feature OvR evaluator, comprehensive semantic analysis, controlled diagnostics, gated `DIAGNOSTIC_ORACLE_KNOWN_NOISE` excluded, `SIGLIP2-PRETRAINED` listed separately and excluded from the `60`), reusing the single final checkpoint per experiment without retraining backbones. Paired cross-condition comparison (`summarize_e1_e5_comparisons` in [`src/osr/summary.py`](../../src/osr/summary.py)) prioritizes geometry-matched `E3 vs E4` and covers all six approved comparisons comparing **scalar metrics only** across unaligned latent spaces. All five checkpoints (`E1`–`E5`) of an architecture receive the identical common `--bucket-bank` unconditionally so test-view preprocessing never varies with training condition; `vit`/`hiera` `--output` points to the evaluation directory and resolves `evaluation.json`; every exported/fitted/calibrated/evaluated artifact writes a sibling `.provenance.json` sidecar with SHA-256 verification so resume fails closed on missing or tampered outputs; and resolved recipes are loaded from `final-model-registry.json` (`schema: 2`) rather than falling back to historical pilot templates. [`scripts/evaluate_resnet50_study.py`](../../scripts/evaluate_resnet50_study.py) remains available for the `10`-cell ResNet-50 subset. GMM and source-cluster bootstrap seeds derive deterministically from master seed `42`. For all `E1`–`E5` profiles (especially `E5`), detector fitting (`known_train`) and calibration (`known_validation`) strictly use a label-independent reference view (`selection_condition` for `E5`, never E5 training noise or true test WNIDs).

### Shared background diagnostics

Supply `--probes <known-test-probes.json>` to `evaluate_study.py --execute-all` alongside the existing approved inputs. The probe file contains `instance_ids`, optional `swap_seed` or `swap_donors`; use precisely the same file for all 30 checkpoints. With no probe file, report `deferred_no_probes`. The six runners use their existing final recognition checkpoint and a common 224 × 224 native-mask intervention protocol, with original, black background, independent and unseen noise, background only, swapped class noise, occlusion, silhouette and padding-only views. Original and foreground primary evaluation retains its common bucket bank. The probe results are separate from the 60 primary cells. For oracle diagnostics, explicit `allow_oracle: true` in the probe JSON and `--allow-oracle-diagnostic` are both required by the orchestrator; oracle results are recorded separately. No training is performed.
