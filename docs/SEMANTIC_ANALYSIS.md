# Shared semantic representation analysis

The classifier exports retain native pooled feature vectors and raw logits with model, experiment, seed, checkpoint, recipe and dataset identities. Rows include condition, partition, source and instance IDs, and WNID and class index. SigLIP 2's optional alignment export names its unit L2 representation explicitly. In the default pooled export it keeps the native attention-pooled vector. ConvNeXt V2's reconstruction-only encoder marks its spatial average and non-affine normalization and has no classifier logits.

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

The analysis converts features to unit L2 for distances and similarity, leaving stored vectors intact. It reports within-class compactness and between-class distance descriptively on known test features, and also reports distance to class centroids fit only on known training. Unknown proximity to the training centroids is stratified by supplied difficulty. Nearest-neighbor retrieval excludes identical source identities, and paired stability joins exact instance/source/WNID/split identities before comparing views of one checkpoint. PCA is optional and fits only the known-training reference. The current implementation holds the selected galleries in memory and uses exact, chunked comparisons. Measure memory on the reviewed cohort before executing a full gallery.

## Controlled native-mask inference

ViT and Hiera use evaluate --probes and --input-gradient. SigLIP 2 uses diagnostics --probes and --attribution. DINOv3, ConvNeXt V2 and ResNet-50 use evaluate --probes and --attribution. Each dispatches the same reference 224 × 224 native-mask diagnostic code. The ConvNeXt or ResNet recipe must use the single reference square bucket for this diagnostic.

A probe file lists known test instance_ids and optionally maps target IDs to held-out swap_donors or supplies a deterministic swap_seed. The shared loader uses the original source bytes and explicit stored masks. It measures the original, background-only, foreground-only at original geometry, matched natural crop, and an available background swap. A swap keeps the target foreground and uses a donor from a different source and source digest. Attribution measures absolute target-logit input-gradient fractions on the aligned foreground, valid background and exterior letterbox padding separately. Fractions share one denominator, and zero total mass is reported as unavailable. DINOv3 retains the input gradient through its frozen teacher features. These are inference-only perturbations.

Silhouette-only and padding-geometry-only definitions remain proposed. A silhouette probe would use value 255 on the reconstructed native binary foreground and 0 elsewhere in each RGB channel, in the original source frame, followed by the same square transform. A padding-only probe would instead use uniform value 255 throughout the pre-letterbox image rectangle and 0 in the added padding, independent of the object mask. Compare against corresponding unperturbed inputs by matched identities. Choose the source versus foreground frame, pixel constants and interpolation control before authorizing either probe. Neither probe adds a training condition or a permanent dataset.
