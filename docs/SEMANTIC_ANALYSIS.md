# Shared semantic representation analysis

The classifier exports retain native pooled feature vectors and raw logits with model, experiment, seed, checkpoint, recipe and dataset identities. Rows include condition, partition, source and instance IDs, and WNID and class index. SigLIP 2's optional alignment export names its unit L2 representation explicitly. In the default pooled export it keeps the native attention-pooled vector. ConvNeXt V2's reconstruction-only encoder marks its spatial average and non-affine normalization and has no classifier logits.

## Taxonomic proximity and operational rejection

The [approved manifest](cand_700k_100uv_200u.json) provides the nearest known WNID and maximum DAG-safe WordNet Wu–Palmer similarity for every unknown test class. The [semantic join](../src/osr/semantic.py) uses the recorded `semantically_adjacent` and `semantically_distant` values for Hard and Easy. It verifies the partition and similarity evidence before scoring. Predictions, embeddings and visual distances play no role in assigning tiers.

Each class contributes one point to the plot of Wu–Palmer similarity against rejection at the frozen threshold. The corresponding exploratory Spearman coefficient relates similarity to **false acceptance**, with equal weight per represented unknown class and average ranks for ties. It is null if either variable is constant. A positive coefficient indicates more false acceptances at greater taxonomic proximity. The coefficient describes association within this partition. It gives no causal estimate or measure of visual resemblance.

Feature analysis reports centroid and neighbour distances separately. These measures depend on the learned representation. A named historical `unlabeled` category remains available for older representation diagnostics. Approved study scoring rejects missing or incompatible annotations. The [scoring runbook](models/OSR_SCORING.md) describes the plots, source pairing and operational threshold.

## Analyze matched held-out views

Run from the repository with the pinned environment. Use the same checkpoint, feature representation and cohort in every input. Use its training image condition for the known-training reference. For SigLIP 2's unfine-tuned reference, use the fixed reference view declared by the study.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B scripts/semantic_analysis.py --reference 'C:/OSR-Training/study/known-train.parquet' `
    --original 'C:/OSR-Training/study/original-test.parquet' --foreground 'C:/OSR-Training/study/foreground-test.parquet' `
    --projection pca --output 'C:/OSR-Training/study/semantic.json'
~~~

| Family | Reference features | Test features |
| --- | --- | --- |
| ViT | Training-condition evaluation's `cls.pt` from --semantic | `cls.pt` from each held-out view |
| Hiera | Training-condition evaluation's `pooled.pt` from --semantic | `pooled.pt` from each held-out view |
| DINOv3 | features --partition `known_train` from the chosen frozen-probe stage | features --partition `final_test` for each --test-condition |
| ConvNeXt V2 | features --stage finetune --partition `known_train` | evaluate --artifacts from each view |
| ResNet-50 | features --partition `known_train` | evaluate --artifacts from each view |
| SigLIP 2 | features --partition `known_train` --representation pooled | evaluate --artifacts from each view |

For the ViT/Hiera tensor bundles, pass the applicable `cls.pt` or `pooled.pt` paths to the same command. The reader selects the training reference or held-out tensors internally. Earlier exports lack the current contract and can be regenerated from their compatible checkpoints. Export and analysis retain identity even when bucket batching reorders the rows.

The analysis converts features to unit L2 for angular distances and similarity while leaving native stored vectors intact (native unnormalized pooled vectors are used for norm distributions, per-dimension variance, effective rank, and detectors requiring native features). [`src/standard_vit/representation.py`](../src/standard_vit/representation.py) extends [`src/standard_vit/semantic.py`](../src/standard_vit/semantic.py) with:

- **Class-identity retrieval** (`retrieval_metrics`): exact chunked cosine retrieval excluding same-source exposures, reporting `Hit@1/5/10`, `Precision@1/5/10`, macro-averaged class retrieval metrics, and majority-vote kNN accuracy & balanced accuracy (`k=20`, deterministic tie-breaking) with explicit metric definitions distinguishing all three.
- **Feature geometry** (`extended_feature_geometry`): aggregate and per-class intra-class compactness, dispersion, inter-class centroid separation (mean/min Euclidean & cosine), nearest competing-class distance, inter/intra separation ratio, off-diagonal centroid cosine similarity, class centroid margin, and cosine silhouette coefficient (exact when `N <= 4096`, otherwise an explicitly labeled deterministic class-balanced diagnostic subset — never silent subsampling).
- **Dimensionality & diversity** (`dimensionality_and_diversity`): covariance and singular-value effective rank, explained variance spectrum (`50/90/95/99%`), covariance conditioning, native norm distributions, per-dimension variance, near-constant dimensions (`<= 1e-6`), and collapse warning indicators.
- **Semantically adjacent unknown separability** (`unknown_separability`): distance to nearest `known_train` centroid, max cosine similarity, exact chunked source-disjoint nearest-neighbour distances (`k=1` and `k=20`), known-vs-unknown distributions and separation AUROCs, nearest competing known class per unknown (plus histogram), and explicit stratification by difficulty (reporting hard/adjacent unknowns separately).
- **Feature projections** (`--projection pca|umap|both`, optional `--plot-dir`): fits PCA and UMAP **exclusively** on `known_train`, transforms held-out `known_test` and `unknown_test` deterministically (`master_seed: 42`), records explained variance (PCA), parameters, coverage, sample IDs, and class identities, and treats plots strictly as supporting evidence. Pinned `umap-learn==0.5.12` is installed and verified in the project `.venv` (deterministic smoke `max_diff=0.0`); if absent in another environment, UMAP reports an explicit `unavailable` status rather than substituting another projection.

## Controlled native-mask inference & attribution

All 11 canonical probes map to the existing native-mask inference protocol (`diagnostic_report`): (1) `EVAL_ORIGINAL`, (2) `foreground` (`EVAL_BLACK_BG`), (3) `natural_crop`, (4) `background` (`EVAL_BACKGROUND_ONLY`), (5) `EVAL_INDEPENDENT_NOISE`, (6) `EVAL_UNSEEN_NOISE`, (7) `swapped` (natural donor), (8) `EVAL_SWAPPED_NOISE`, (9) `EVAL_OCCLUDED`, (10) `EVAL_PADDING_SILHOUETTE`, and (11) `EVAL_PADDING_ONLY`. `DIAGNOSTIC_ORACLE_KNOWN_NOISE` remains strictly gated (`allow_oracle: true`) and excluded from primary metrics, fitting, and calibration. For every eligible paired intervention, reports cosine similarity, normalized L2 displacement, accuracy delta, prediction consistency, MLS delta, per-class stability, and (when a calibrated `osr_threshold` is supplied) OSR acceptance/rejection changes.

Gradient-based attribution (`attribution_metrics`) reports foreground, valid background, and exterior padding mass fractions, foreground-to-background ratio, foreground area fraction, and area-adjusted foreground concentration (`fg_mass / fg_area_fraction`). `render_attribution_overlay` saves representative 3-panel overlays; attribution evidence is explicitly distinguished from causal background interventions. Architecture-specific attention rollout or Grad-CAM, where rendered, serve only as supporting visualizations and are not treated as directly equivalent to common input-gradient mass.
