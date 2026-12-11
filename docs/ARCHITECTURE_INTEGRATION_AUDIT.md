# Architecture integration and pre-training audit

## Starting Git state and integration

On 11 December 2026, the existing checkout was clean on main. Fetch confirmed HEAD and origin/main at a02454bd33b66aa2265de60cbc21641f059ad44f. The clean Standard ViT worktree matched origin/codex/standard-vit-osr at 185e6ed6c3e1102e3c5ebb1c92f255e2d38ffebf. The common ancestor was 4f130c6e7a0ca13ba2602cca9bf36b56cd9ceeea. Main was eight commits ahead and six behind the source branch. There was no pending merge, untracked source or divergent local commit in either worktree.

The integration branch started at fetched main using the existing checkout. In the six merge conflicts, shared data and scoring kept the newer known-only annotation checks, feature streaming and simultaneous scores consumed by the other architectures. README and the three historical documents retained both branches' entries. The previously approved ViT decision is recorded in §12, with no change to preprocessing v1.2 or Arrow schema 1.2.0. The source branch remains available. The integration merge is **5588ab7b95f1717385cb0d00167af649509eba67**, verified and pushed to origin/codex/architecture-integration. The download scripts and tracked acquisition configuration had no merge changes.

The paired comparison asks whether suppressing natural background shortcuts improves semantic representations and rejection of semantically adjacent unknowns. Original-to-foreground differences also include framing, scale and padding. The geometry-matched E3/E4 experiment would address a narrower causal contrast under its recorded controls. No new ablation condition or recognition weights were introduced. [Experiment plan](EXPERIMENT_PLAN.md) · [Frozen preprocessing and recognition record](IMPLEMENTATION_RECORD.md)

## Architecture inventory and shared interface

| Family | Primary classifier | Pooled dimension | Objective and trainability |
| --- | --- | ---: | --- |
| Standard ViT | timm 1.0.31 ViT-B/16 | 768 | Scratch hard-label cross-entropy. All backbone and head tensors are trainable. |
| Hiera | timm 1.0.31 Hiera-Base 224 | 768 | Scratch hard-label cross-entropy with shared supervised engine. All layers are trainable. |
| DINOv3 | Scratch-derived ViT-B/16 plus linear probe | 768 | Student DINO, iBOT and KoLeo, optional subsequent Gram anchor. EMA teacher and Gram anchor are frozen. Linear probe updates only the head. |
| ConvNeXt V2 | timm 1.0.31 ConvNeXt V2-Base | 1,024 | Foreground-weighted dense FCMAE followed by full-backbone cross-entropy fine-tuning. Strict transfer retains the separately initialized classifier norm and head. |
| ResNet-50 | TorchVision 0.25.0 V1.5 | 2,048 | Scratch cross-entropy, SGD momentum, warmup and cosine. All layers are trainable. BatchNorm updates physical-batch statistics. |

Explicit [model imports](../src/models/__init__.py) include a [classifier factory and joint logits/feature adapter](../src/models/classification.py). Direct invocation returns raw [B,K] logits. The shared adapter returns those logits with a [B,D] pooled tensor in batch order. The historical Hiera wildcard exports and each native dense interface retain their contracts. Hiera exposes final 7 × 7 tokens, DINOv3 reports row-major patch tokens with explicit grid, and the CNNs expose spatial feature maps. ViT exposes the CLS and patch sequence. DINOv3 SSL and FCMAE retain their native optimizers and training entry points. Parquet exports retain row identities because bucketing can change traversal order.

## Requirements traceability

| Requirement ID | Authority | Expected behavior | Implementation file and symbol | Test evidence | Status | Required correction or gate |
| --- | --- | --- | --- | --- | --- | --- |
| GIT-01 | Request A/T | Integrate live refs and preserve branches | Integration merge, code, audit commits | Fetch, merge preview, zero-divergence check | Verified | — |
| VIT-01 | Record §12, request C | Fixed 224 ViT-B/16, standard positions, scratch | standard_vit.model.build_model, initial_model | Full model probe, test_standard_vit | Independently verified | Transfer remains disabled pending separate approval. |
| VIT-02 | ViT protocol | Guarded and hash-bound training, resume and paired eval | standard_vit.study.production_gate, train, cross_evaluate | Paired approved-shape synthetic fixture and archive tamper tests | Independently verified | Real canonical evidence pending. |
| HIE-01 | Hiera runbook, request D | Standard mask-unit backbone and dynamic head | models.hiera.HieraBase224Classifier | test_hiera and second-update stem gradient | Independently verified | Rectangular model adaptation requires separate approval. |
| HIE-02 | Request D | Shared supervised CLI, paired init and resumable training | scripts/hiera.py, standard_vit.study, engine.fit | Guarded CLI fixture, full Hiera CUDA paired training and tensor equality | Independently verified | Production recipe absent by design. |
| DIN-01 | Record §09 | Axial RoPE, dense tokens, CLS and scratch B/16 | models.dinov3.DinoVisionTransformer | test_dinov3 variant/backend and rectangle checks | Independently verified | Production representation quality pending. |
| DIN-02 | Record §09 | DINO, iBOT, KoLeo, EMA and Gram | dinov3.ssl.DinoSSL, dinov3.trainer.fit_ssl | Analytical and small SSL/Gram runs, full-scale synthetic GPU probes | Independently verified | Full-scale Gram and linear restart equivalence remains unverified. |
| DIN-03 | Request E/K | Matched training, frozen-head probe, feature export | dinov3.cli, dinov3.linear.export_features | Paired runs, digest and Parquet checks | Independently verified for synthetic data | Crop quality and exact production budgets await review. |
| CNX-01 | Record §10 | Base encoder and dense FCMAE under Windows | models.convnextv2, convnextv2.fcmae.FCMAE | test_convnextv2 plus full CUDA probes | Independently verified | Sparse MinkowskiEngine parity remains unverified. |
| CNX-02 | Record §10.1 | Same weighted loss for both image conditions, aligned masks | weighted_reconstruction_terms, PackedMaskIndex, trainer.optimizer_update | Direct gradients, masks, weighted accumulation, strict transfer and resume | Independently verified | Real-mask coverage and throughput blocked by dataset availability. |
| RES-01 | Record §11 | Standard V1.5 stride, projections, pooled features, dynamic K | models.resnet50.ResNet50Classifier | TorchVision parity, Grad-CAM target and shapes | Independently verified | Trained attribution remains dataset-dependent. |
| RES-02 | Record §11 | SGD, BatchNorm, matched exposures and checkpoint state | resnet50.trainer.fit, convnextv2.trainer.optimizer_update | Paired Windows subprocess, batch state recovery and older FP16 forced overflow | Independently verified with synthetic data | Larger rectangular schedules still need review. |
| API-01 | Request H | Stable factories, raw logits and pooled embeddings | models.classification | Native feature-path parity, paired tests and warmed probes | Independently verified | Dense output layout remains family-specific. |
| DATA-01 | Record §06, plan §4 | Class/source/exact-digest separation and paired provenance | standard_vit.data.paired_samples, annotation_audit | Wrong WNID, changed digest, unknown XML, crossing source and missing records | Independently verified on fixtures | Review real quarantines and repeated exposures. |
| DATA-02 | Request K | Canonical production proof and authorization | standard_vit.evidence, dinov3.data.read_study, family CLIs | Incomplete inventory and missing explicit launch authorization | Partially implemented | DINOv3, ConvNeXt and ResNet use narrower cohort and authorization gates than Hiera and ViT. Real preflight pending. |
| GEOM-01 | Plan §8, request J | Aspect-preserving square, aligned masks and gated bucket design | ablation.letterbox, InputTransform, BucketDataset | Seven stored views read-only, shapes and experimental bucket tests | Independently verified in square/engineering paths | Approved production bucket fit unavailable. |
| OSR-01 | Request L | Higher knownness, tie-aware ROC and independent calibration | standard_vit.metrics | SciPy rank AUROC, hand-calculated OSCR/TNR, missing and nonfinite cohorts | Independently verified | Calibrated operation on real validation pending. |
| GEN-01 | Request L | Gaussian, Mahalanobis, GMM and COSTARR | Feature artifact interfaces | Repository search and export checks | Missing, blocked by approval | Specify covariance, mixture, projection and fitting protocol before implementing. |
| SEM-01 | Request M | Geometry, retrieval, train-fit PCA and native probes | standard_vit.semantic | Synthetic arithmetic, source exclusion, Hiera artifact and mask geometry | Partially implemented across frameworks | Silhouette/padding-only diagnostics need a reviewed specification. Other family runbooks export pooled inputs without a full semantic runner. |
| CKPT-01 | Request N, record §06B | Verify bytes, stages, progress, runtime and RNG | Engines, DINO checkpoints and shared SHA-256 RNG | Exact synthetic repeat where reported below | Independently verified for tested restart paths | See stage-specific gaps and legacy compatibility. |
| WIN-01 | Request O | Pinned native dependencies and spawn | requirements.txt, guarded Windows entry points | pip check, CUDA FP16/BF16 and worker fixtures | Independently verified | Other hosts and OS installations remain unverified. |
| SCI-01 | Plan §§4/7 | Approved repeated-exposure, E5 noise and evaluation rules | Cohort readers and experiment plan gates | No production experiment executed | Blocked by researcher approval | Approve sampling, split, budget, conditions and analysis. |
| PROD-01 | Request P/Q | Full paired real-data preflight and throughput | Per-family runbooks | Acquisition manifest snapshot | Blocked by dataset availability | Complete archive, inventory, preprocessing and real-cohort audit. |

## Architecture fidelity and verification

- **ViT.** The pinned factory projects 16 × 16 patches to a row-major 14 × 14 grid. Learned positions add once to the 196 patches and CLS. The 12 pre-norm blocks use QKV width 2,304, 12 heads of width 64, scale 1/8, softmax and attention/MLP residuals. The GELU MLP is 768→3,072→768. The normalized final CLS drives the K-way head. The five-family regression exercised the guarded optimizer, checkpoint and semantic paths. The full known-class resource run updated the reference model. Conditional safetensors profiles require separate activation and an approved local hash. [Pinned timm source](https://github.com/huggingface/pytorch-image-models/blob/v1.0.31/timm/models/vision_transformer.py) · [Historical instrumentation](STANDARD_VIT_VERIFICATION_REPORT.md)
- **Hiera.** The 7 × 7 stride-4 stem yields 56 × 56. Stage depths are (2,3,16,3), widths (96,192,384,768) and heads (1,2,4,8). Mask-unit ordering and reroll are upstream. Three stage transitions pool queries and shrink the grid to 28, 14 and 7 pixels per side. Local mask-unit attention transitions to global attention. The upstream final mean and LayerNorm feed raw logits. At K=1,000, 51,524,968 parameters are trainable. The zero head produced a zero stem gradient on the first pass. The next backward pass produced a finite, nonzero stem gradient and the optimizer changed the stem. Hiera's new runner uses its own profile and checkpoint namespace with hash-bound Hiera approval and resource receipts. [Paper](https://proceedings.mlr.press/v202/ryali23a.html) · [Runbook](models/HIERA.md)
- **DINOv3.** The patch projection, optional register tokens, patch-only height/width-normalized RoPE, LayerScale, pre-norm attention and MLP, and fixed-count stochastic residual subset follow the recorded design. Tests compare standard attention to SDPA and inspect square and rectangular output grids. DINO cross-entropy uses student log-softmax at the student temperature and teacher probabilities from detached FP32 Sinkhorn. iBOT pairs corresponding masked rows, weights each selected patch by its crop's masked count and divides by all global crops. KoLeo penalizes log distances to distinct physical-view neighbors. Student gradients and the post-update EMA are tested. Gram compares signed cosine Gram matrices of aligned dense patches, starts from the completed SSL teacher and copies the same run's EMA teacher on the configured successful-step schedule. Current defaults refresh once at step 100 during 250 Gram steps. The full Gram resource probe used a scratch anchor to measure the computational workload. The synthetic lifecycle test exercised transfer from SSL and refresh. Exact SSL restart matched both student and teacher tensors on CPU. A reduced-model paired follow-up reproduced 133 Gram student/teacher/anchor tensors and all four current and best linear head tensors per profile. Each Gram run refreshed its anchor once.
- **DINOv3 upstream differences.** The pinned fast-training recipe is a ViT-L example with eight local crops. The local Base recipe uses four local crops, smaller heads, FP32 RoPE arithmetic, one device and short step schedules. The upstream Gram recipe uses a larger model, four storage tokens, SwiGLU, higher input resolutions and a different augmentation/refresh schedule. Local Gram uses the same Base MLP backbone, 224 student / 448 anchor and aligned higher-resolution global views. The reference paper's long-run dense feature behavior and pretrained results require their own conditions. In 128 deterministic local crops of each synthetic mask, a centered 4-pixel-wide strip gave 33 empty crops and 34 at or below 1% coverage. A 96-pixel-wide strip gave zero in both categories. Running with and without diagnostics produced identical crop tensors in the paired check. KoLeo scored identical embeddings 17.416 and orthogonal embeddings −0.347. Neither fixture sets a production collapse threshold or crop policy. [DINOv3 paper, §4](https://arxiv.org/html/2508.10104v1#S4) · [Pinned fast-training configuration](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/configs/train/vitl_im1k_lin834.yaml) · [Pinned Gram configuration](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/configs/train/dinov3_vit7b16_gram_anchor.yaml)
- **ConvNeXt V2.** The stride-4 stem and three stride-2 transitions produce grids 56, 28, 14 and 7 at 224. The four stages have (3,3,27,3) blocks at (128,256,512,1024) channels. Depthwise, LayerNorm, pointwise expansion, GELU, GRN, projection and residual paths follow timm. The dense mask blocks clear hidden activations at every scale and exclude them from GRN statistics. The decoder predicts 3,072 values per stride-32 patch. Hidden input perturbations are tested. Dense PyTorch uses the full grid and no official sparse-engine equivalence was established. [Paper](https://arxiv.org/html/2301.00808) · [Runbook](models/CONVNEXTV2.md)
- **FCMAE loss.** Per-pixel error is the mean over RGB. The loss weights hidden valid foreground by 1, valid background by the configured background factor, and padding by zero. The primary profiles both use foreground_weighted, background weight 0 and foreground patch statistics. Valid black foreground is selected by explicit packed-mask membership. Tests check exact zero direct gradient outside the scored selection, finite encoder/decoder/mask-token gradients, normalization and fractional/empty accumulation against a single effective-batch denominator. Empty effective groups fail before optimizer and scheduler updates. The input retains visible context in the original profile, so background can influence foreground prediction indirectly through the encoder. EXIF projection, interpolation, horizontal flip and letterbox offsets are covered synthetically. Legacy standard FCMAE remains an independently configured objective. The full recipe is bound to checkpoint identity. [Implementation record §10.1](IMPLEMENTATION_RECORD.md#101--architecture-audit-and-foreground-aware-reconstruction)
- **ResNet-50.** V1.5 places stage downsampling in the 3 × 3 bottleneck convolution and the projection branch. The (3,4,6,3) stages propagate (256,512,1024,2048) channels. BatchNorm/ReLU, adaptive spatial mean and a 2,048-dimensional feature feed the raw K-way classifier at 25,557,032 parameters for K=1,000. The synthetic suite checks TorchVision parity, rectangular inputs, partial batches, Grad-CAM target, SGD and BatchNorm state recovery. The shared update path retries AMP overflow while restoring buffers so a failed attempt does not increment BatchNorm twice. [TorchVision 0.25 specification](https://docs.pytorch.org/vision/0.25/models/generated/torchvision.models.resnet50.html) · [Runbook](models/RESNET50.md)

## Experiment identity and cohort audit

| Architecture | Original training profile | Foreground training profile | Effective transform and plan mapping | Seed/run identity and comparison key |
| --- | --- | --- | --- | --- |
| ViT | VIT-E01 | VIT-E02 | Full original with square letterbox is E2-like. Stored black foreground is E4-like; direct matched natural-crop E3 remains gated. | Master 42, scratch trial ID 0–2 in reference plan, profile and evaluation input. |
| Hiera | HIERA-ORIGINAL | HIERA-FOREGROUND | Same full-photo square reference versus stored black foreground. | Master 42, Hiera initialization domain, scratch trial ID, profile and evaluation input. |
| DINOv3 | DINOv3-E1 | DINOv3-E2 | Historical nominal original/E1 and foreground/E4 view IDs. SSL uses crops of each respective view; the linear probe uses square letterboxing. | Master 42 in the checked recipe, paired config/cohort root, teacher stage, profile and evaluation input. |
| ConvNeXt V2 | CNX-E01 | CNX-E02 | E2-like original square and E4-like foreground, with one common FG-FCMAE objective. | Master 42, paired recipe and dataset, stage and profile, checkpoint and evaluation input. |
| ResNet-50 | RESNET-ORIGINAL | RESNET-FOREGROUND | E2-like original square and E4-like foreground. | Master 42, repeat 1–3, profile and the four ResNet-E1–ResNet-E4 cells. |

The table describes the effective transforms. Formal adoption of global condition IDs, including conventional full-image E1 transforms, still uses the experiment plan review. Each family produces original→original, original→foreground, foreground→original and foreground→foreground evaluations from two trained checkpoints. ResNet-E1 through ResNet-E4 follow that order. Each checkpoint chooses its known-validation top-1 according to the shared selection recipe and calibrates using known validation in its training view. Test identities are paired across conditions.

The cohort reader projects the canonical Parquet onto one source/instance identity per exposure and checks active membership and class sets against WNIDs. It rejects duplicate box IDs, unknown training targets, training from official validation, source identity/digest partition crossings and ambiguous original labels. Exclusion of confirmed duplicates relies on the audited canonical active lists. Exact byte hashes bind originals, PNGs and XML. The SSL loader rechecks bytes when reading each image. Other loaders validate images at preflight and assume immutable audited files during execution. Annotated non-known object labels are excluded from known training. XML does not enumerate every visible object. Pretrained HQ-SAM 2 and DINOv2 are used for dataset construction and can contribute semantic selection priors. Recognition backbones in the primary runs start from scratch.

Repeated instances from one source can repeat the original photograph. Matched row counts establish equal exposures across each pair, while per-source weighting, source diversity and training gradients can differ when foreground crops reveal distinct instances. A decision between matched instance repetition and source-balanced rotation, plus exact duplicate dispositions, remains required for causal interpretation. Foreground crop extent, background color, padding, scale, segmentation errors and DINOv3 empty crops can all alter outcomes independent of semantic learning. Test unknowns stay out of supervised/SSL/FCMAE training and training-derived fitting. Validation alone sets operating thresholds and checkpoint selection.

## Dimensions, interpolation and bucketing

| Architecture | Square reference | Rectangular engineering path | Constraint and minimum | Variable-shape batches and fallback |
| --- | --- | --- | --- | --- |
| ViT | 224 × 224 | Input adapter computes aligned patch grids; model is fixed | 16-pixel patch divisibility with fixed learned positions at 224 | Uniform 224 square. Interpolate only spatial positions and preserve CLS if separately approved. |
| Hiera | 224 × 224 | Wrapper rejects rectangular tensors | Fixed positional table, 8 × 8 mask units, three pooled transitions | Uniform 224 square. Rectangular layout would need verified unroll/reroll and mask-unit mapping. |
| DINOv3 | 224 global, 96 local, 448 anchor reference | Backbone accepts rectangles with separate-axis RoPE | Each side ≥16 and divisible by 16 | Crops stack at a common shape per group. Linear loader uses square; rectangular SSL policy requires review. |
| ConvNeXt V2 | 224 × 224 | Dense and training input paths handle rectangles | Both sides ≥32, divisible by 32 in FCMAE. A one-patch image can have no useful visible context. | Deterministic homogeneous buckets and square fallback. Review valid/foreground mask coverage. |
| ResNet-50 | 224 × 224 | Pooled classifier and homogeneous rectangle loader | No divisor required. Recipe requires both sides ≥33 for singleton physical batches with BatchNorm. | Geometry buckets preserve effective size, but physical batches and BatchNorm behavior can differ. Square remains authoritative. |

Letterboxing uses rounded aspect fit, deterministic floor offsets for top and left, configured bilinear/bicubic RGB interpolation and fixed per-channel statistics. Explicit Boolean masks use nearest-neighbor and the same flip/geometry; valid-region masks represent added padding. Training batches may mix known classes. Inference assignment uses visible dimensions without a label. ResNet and ConvNeXt runtime assignment minimizes distance to fixed aspect ratios. The experimental K-means fits one-dimensional log ratios with deterministic quantile starts, stable ties and up to 100 iterations, then snaps shapes to an aligned area grid. Lloyd assignment costs O(iterations × N × k). Its snapped solution need not minimize actual padding. Direct grid search enumerates admissible subsets, minimizing per-image rounded pad fraction and breaking ties by count and dimensions. It has combinatorial cost in grid size and maximum bucket count. Both passed the two existing synthetic prototype checks. Partition tags are assertions from the caller, so any future fit must independently verify known-training provenance. Real optimization and adoption await evidence and approval. [Prototype and historical measurements](PRE_DATASET_READINESS.md#experimental-software-only)

## OSR scores and semantics

MLS is max raw logit. MSP is max class softmax. Energy knownness is T log-sum-exp(logits/T), the negative of energy. Higher is known for all three. Tied thresholds are evaluated as one group. Known incorrect classifications reduce the OSCR correct-classification rate but still count as known for AUROC. OSCR integrates CCR over unknown FPR. The benchmark TNR@95TPR is the first attainable test threshold meeting 95% TPR. The operational threshold is the highest validation score cutoff meeting the target known acceptance and is transferred to both test views. Calibrated unknown rejection and false acceptance use this fixed threshold. Missing cohorts report criteria as unavailable, and invalid labels, nonfinite logits or scores are rejected. Top-5 is omitted when it is uninformative. The two-class hand example had AUROC 0.5, OSCR 0.5, benchmark TNR 0 and calibrated TNR 1. Independent SciPy Mann–Whitney checks produced AUROC 0.667 for 2 known / 3 unknown rows with a tie and 0.5 for 4 known / 1 unknown with degenerate scores. Their OSCR values were 0.333 and 0.25, respectively. Per-difficulty results require researcher-supplied unknown test class groups.

Class-conditional Gaussian, Mahalanobis, GMM and COSTARR implementations were absent in the tracked recognition code. Feature exports supply vectors, class, source/instance, split and checkpoint identity. Future densities require a known-training-only fit, explicit feature normalization and projection, covariance form and regularization, held-out validation protocol, candidate mixture counts and selection rule, and a pinned COSTARR algorithm and hyperparameter definition. Held-out unknown test rows remain read-only scoring targets.

ViT and Hiera reuse compactness/separation, known-training centroids, source-excluded retrieval, PCA fitted on training, unknown difficulty and paired input stability. Native-mask probes compute foreground-only, background-only, geometry-matched natural crop and swapped backgrounds. Input-gradient attribution uses the target logit. Dedicated silhouette-only and padding-geometry response measures remain absent. CNN and DINO artifacts expose sufficient pooled data and provenance to use shared semantic arithmetic, with family-specific output layout and diagnostics integration work pending. No learned representation claim follows from these fixtures.

## Checkpoint and Windows audit

- **ViT and Hiera.** Atomic epoch files plus a hash-bound progress pointer hold full model, AdamW, LR scheduler, AMP scaler, CPU/CUDA/Python/NumPy and sampler RNG. The run record binds dataset, recipe, initialization, software and code. ViT's guarded fixture tested corruption, changed cohort/class/recipe and paired lifecycle. Full Hiera BF16 on this host reproduced all **301 / 301** model tensors at zero tolerance after an epoch-boundary restart. The two image conditions shared an initialization digest. Hiera's final synthetic files were 609,480,096 and 609,480,352 bytes for uninterrupted and resumed runs, respectively. Timing and runtime counters can differ without changing tensors.
- **DINOv3.** SSL and Gram store student/teacher, optional anchor, optimizer/scaler, RNG, position in deterministic sampling and successful update counts. Schedules are reconstructed from recipe and progress. The linear stage saves optimizer, scheduler, head, best selection and RNG, and binds the parent teacher digest. New checkpoints bind code and runtime for resume and verify ZIP integrity before tensor reads. Older compatible files remain evaluable but lack resume provenance. Exact SSL restart is verified with reduced CPU fixture. The reduced CPU Gram and linear fixtures also matched after restart for both profiles. Full production-scale restart remains unverified.
- **ConvNeXt V2 and ResNet-50.** Restore rotating atomic checkpoints and check digests and stage/data/recipe identity. ConvNeXt binds the transfer checkpoint and the same profile-independent scratch initialization before transfer. Both conditions still fine-tune their own encoder. The pretrain/fine-tune fixtures and ResNet's epoch restart reproduce the CPU tensors. Real-loader behavior with artifact sizes and different workers is pending. Earlier ConvNeXt records without the scratch fingerprint lack resume provenance. Compatible older evaluation artifacts remain readable.
- **Windows.** Python 3.12.10 on Windows 11 build 26200. PyTorch 2.10.0+cu128, TorchVision 0.25.0+cu128, timm 1.0.31, NumPy 1.26.4, SciPy 1.13.1, PyArrow 17.0.0 and Pillow 13.0.0. CUDA 12.8 on NVIDIA RTX 4000 Ada Generation, 20,474 MiB as reported by torch. Native BF16 available and FP16 matrix multiplication completed. pip check reported no broken requirements. The code uses guarded script entry points, worker-local/closed Parquet handles and closed temporary files before atomic replacement. Import order loads torch before Arrow in recognition entry points. The dense FCMAE path has no MinkowskiEngine dependency. No package changes were needed.

## Resource measurements

One synthetic workload ran at a time. All rows use 224 × 224 main inputs and two physical images, two warmup and four measured updates. ViT/Hiera accumulate two micro-batches (effective 4). The other rows use effective 2. DINO SSL/Gram additionally process four 96 × 96 local crops per image and two 224 global views. Gram adds two aligned 448 × 448 teacher views. These probes use synthetic in-memory tensors, different optimizer settings where necessary and no production loader or scheduling assumptions.

| Workload | Precision | Total / trainable parameters | Allocated / reserved GB | Fwd / bwd / update ms | Images/s | Optimizer MB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ViT-B/16 | BF16 | 85,800,963 / 85,800,963 | 1.802 / 2.030 | 11.89 / 17.10 / 31.10 | 44.90 | 686.41 |
| Hiera-Base | BF16 | 50,758,275 / 50,758,275 | 1.249 / 1.273 | 25.64 / 35.30 / 24.77 | 27.28 | 406.07 |
| ResNet-50 | BF16 | 23,514,179 / 23,514,179 | 0.456 / 0.493 | 17.74 / 27.19 / 6.26 | 39.07 | 94.06 |
| ConvNeXt FG-FCMAE | BF16 | 91,922,432 / 91,922,432 | 1.970 / 2.070 | 74.29 / 94.98 / 29.06 | 10.08 | 735.38 |
| ConvNeXt fine-tune | BF16 | 87,695,875 / 87,695,875 | 1.838 / 2.007 | 42.14 / 67.50 / 28.53 | 14.48 | 701.57 |
| DINOv3 SSL | FP32 | 183,925,248 / 91,962,624 | 1.997 / 2.225 | 223.44 / 283.28 / 63.12 | 3.51 | 735.70 |
| DINOv3 Gram | FP32 | 269,591,808 / 91,962,624 | 2.349 / 2.640 | 219.86 / 261.27 / 39.94 | 3.84 | 735.70 |
| DINOv3 linear probe | FP32 | 85,668,867 / 2,307 | 0.431 / 0.470 | 23.09 / 0.74 / 0.78 | 81.24 | 0.02 |

~~~powershell
$py = '..\test research\.venv\Scripts\python.exe'
$tmp = Join-Path ([IO.Path]::GetTempPath()) ('osr-architecture-measure-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $tmp | Out-Null
foreach ($name in @('hiera','standard_vit')) {
    & $py -B "scripts/$name.py" assess-resources --recipe tests/fixtures/standard_vit_resource_recipe.json `
        --device cuda:0 --classes 3 --micro-batches 2 --warmup 2 --timed 4 --output "$tmp/$name.json"
}
foreach ($stage in @('resnet50','convnext-fcmae','convnext-finetune','dinov3-ssl','dinov3-gram','dinov3-linear')) {
    & $py -B scripts/audit_architecture_resources.py $stage
}
~~~

Measurements exclude real JPEG/PNG reads, per-instance validation, production mask distribution, asynchronous I/O and actual selection/evaluation overhead. Payload sizes show model and optimizer storage only, except Hiera's full engine checkpoint noted above. The machine-readable evidence stores actual bytes, timing and the model/head parameter counts. Historical mask-loading timings and worker tests describe very small fixtures. A zero-worker CPU probe with six passes over eight generated samples per loader measured 3.84 ms/image for the shared ViT/Hiera square loader, 35.56 ms/image for DINOv3 multi-crop, 4.11 ms/image for FCMAE with packed masks and 2.29 ms/image for ConvNeXt/ResNet RGB. The Windows process peak working set was 745,209,856 bytes across this probe, including imports and fixture creation. A production CPU memory and data-loader profile remains pending. Config parsing, hash/manifest review, cohort validation and feature-based analyses can run separately from GPU training, subject to availability of their own inputs.

## Regression and evidence

All verification commands used the sibling Windows environment. The final run was at the clean code checkpoint 5d0f705d0f660a40ee35f97b1dbb909cc1e81027.

~~~powershell
$py = '..\test research\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'src'
& $py -B -m unittest discover -s tests -v
git diff --check
git diff --cached --check
~~~

| Check | Started (IST, 11 Dec 2026) | Passed | Failed | Skipped | Runtime | Exit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Merge regression at 5588ab7 tree | 10:49:20 | 99 | 0 | 0 | 179.490 s | 0 |
| Integrated candidate before final provenance changes | 10:58:44 | 100 | 0 | 0 | 212.503 s | 0 |
| Hiera, ViT and DINOv3 focused | 11:01:44 | 30 | 0 | 0 | 36.602 s | 0 |
| ConvNeXt, ResNet and DINOv3 revised provenance focus | 11:04:11 | 21 | 0 | 0 | 82.998 s | 0 |
| Full clean code checkpoint 5d0f705 | 11:08:03 | 100 | 0 | 0 | 246.108 s | 0 |

The two focused commands used PYTHONPATH=src;tests with python -B -m unittest test_hiera test_standard_vit test_dinov3 -v and python -B -m unittest test_convnextv2 test_resnet50 test_dinov3 -v. The additional DINOv3 paired Gram and linear restart check used the reduced test fixtures and exited 0 in 16.214 s. The first standalone Hiera probe lacked tests on PYTHONPATH and exited without running. A second invocation compared checkpoint byte lengths as part of its assertion. The direct per-tensor comparison established zero differences, with the resumed artifact carrying different run measurements.

Each actual CLI ran --help, each discovered subcommand's --help and validate-config; ConvNeXt also validated configs/convnextv2.smoke.json. All 49 checks exited 0. The five live data-free gate probes returned exit 2 for missing final inventory (ViT/Hiera) or missing --authorize-training (DINOv3/ConvNeXt/ResNet), with no training artifacts. pip check exited 0. The read-only scripts/check_ablation.py D:/OSR-Datasets/smoke-v1.2 replay verified seven instances from five sources. The experimental bucket prototype suite ran two checks in 0.293 s, exit 0. Model-based preprocessing replay and full archive rehashing were outside this checkpoint's boundary.

Use [machine-readable audit](architecture-integration-audit.json) for aggregate evidence. Historical independent verification remains recorded in the individual runbooks and prior status entries.

## Remaining production and methodological gates

1. Finish acquisition in the existing downloader, verify the completed training tar, and finalize inventory under the approved acquisition plan.
2. Move to Phase B only with researcher authorization. Use an external production configuration, canonical manifests, unchanged v1.2 preprocessing and a fresh destination. Review full source, box, PNG, mask and duplicate/quarantine audits before training-cohort validation.
3. Review WNID partitions, multiple-instance weighting, repeated exposures, selection transforms, rejection calibration, the square input reference and any alternate bucket plan. Confirm the effective comparison labels and planned budgets separately for each architecture. Review crop coverage and FCMAE zero-weight group rates under real data.
4. Create the architecture-specific recipe and production resource proof with the actual class count. Run canonical preflight and resolve all gate failures before any separate training authorization. Select the E1–E5 noise/distribution, alignment and matching policies only through their existing review process.

~~~powershell
$py = '..\test research\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'src'
& $py -B scripts/download_torrent.py status
& $py -B -m unittest discover -s tests -v
# After the training archive is complete and independently verified.
& $py -B scripts/inventory_inputs.py --config 'D:/osr.yaml' --finalize
~~~

See [acquisition](DOWNLOADS.md), [ViT](STANDARD_VIT_TRAINING_PROTOCOL.md), [Hiera](models/HIERA.md), [DINOv3](models/DINOV3.md), [ConvNeXt V2](models/CONVNEXTV2.md) and [ResNet-50](models/RESNET50.md) for exact approval and stage commands.

## Final Git and acquisition observation

At 11:12:37 IST on 11 December, main fast-forwarded to the tested implementation 5d0f705d0f660a40ee35f97b1dbb909cc1e81027. A fresh fetch confirmed both origin/main and origin/codex/architecture-integration at that SHA and zero divergence. The original Standard ViT branch remained at 185e6ed6c3e1102e3c5ebb1c92f255e2d38ffebf. The audit publication is a documentation-only descendant. Verify the publication tip with git fetch origin and git rev-list --left-right --count HEAD...origin/main.

At 11:13:47 IST the read-only ImageNet manifest reported validation complete at 6,744,924,160 bytes, 3,217/3,217 verified pieces and SHA-256 c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0. Training was downloading at 17,704,157,184 of 147,897,477,120 verified bytes, 8,442/70,524 pieces, 11.97%. The partial's logical length was 17,718,837,248 bytes and D: had 962,039,742,464 free bytes. The final training SHA-256 was pending. The standalone writer and its child (PIDs 24964 and 36900) and writer.lock were present. Only read-only acquisition observations were made, and both processes continued under the same PIDs. The stop point is software verification before production preprocessing or training.

## Acceptance matrix

Each PASS points to its current test, shape, runtime or regression evidence. Production-data validation remains a later milestone. Scientific validation requires trained-model experiments and their controlled comparisons.

| Criterion | ViT | Hiera | DINOv3 | ConvNeXt V2 | ResNet-50 |
| --- | --- | --- | --- | --- | --- |
| Architecture fidelity | [PASS](#architecture-fidelity-and-verification) | [PASS](#architecture-fidelity-and-verification) | [PASS](#architecture-fidelity-and-verification) | [PASS](#architecture-fidelity-and-verification) | [PASS](#architecture-fidelity-and-verification) |
| Scratch initialization | [PASS](#checkpoint-and-windows-audit) | [PASS](#checkpoint-and-windows-audit) | [PASS](#architecture-fidelity-and-verification) | [PASS](#checkpoint-and-windows-audit) | [PASS](#checkpoint-and-windows-audit) |
| Complete training pipeline | [PASS](#regression-and-evidence) | [PASS](#regression-and-evidence) | [PASS](#regression-and-evidence) | [PASS](#regression-and-evidence) | [PASS](#regression-and-evidence) |
| Paired dataset compatibility | [PASS](#experiment-identity-and-cohort-audit) | [PASS](#experiment-identity-and-cohort-audit) | [PASS](#experiment-identity-and-cohort-audit) | [PASS](#experiment-identity-and-cohort-audit) | [PASS](#experiment-identity-and-cohort-audit) |
| Square input compatibility | [PASS](#dimensions-interpolation-and-bucketing) | [PASS](#dimensions-interpolation-and-bucketing) | [PASS](#dimensions-interpolation-and-bucketing) | [PASS](#dimensions-interpolation-and-bucketing) | [PASS](#dimensions-interpolation-and-bucketing) |
| Rectangular input compatibility | BLOCKED | BLOCKED | [PASS](#dimensions-interpolation-and-bucketing) | [PASS](#dimensions-interpolation-and-bucketing) | [PASS](#dimensions-interpolation-and-bucketing) |
| Loss correctness | [PASS](#architecture-fidelity-and-verification) | [PASS](#architecture-fidelity-and-verification) | [PASS](#architecture-fidelity-and-verification) | [PASS](#architecture-fidelity-and-verification) | [PASS](#architecture-fidelity-and-verification) |
| Gradient propagation | [PASS](#resource-measurements) | [PASS](#architecture-fidelity-and-verification) | [PASS](#resource-measurements) | [PASS](#architecture-fidelity-and-verification) | [PASS](#architecture-fidelity-and-verification) |
| Checkpoint resume | [PASS](#checkpoint-and-windows-audit) | [PASS](#checkpoint-and-windows-audit) | [PASS](#checkpoint-and-windows-audit) | [PASS](#checkpoint-and-windows-audit) | [PASS](#checkpoint-and-windows-audit) |
| OSR scoring | [PASS](#osr-scores-and-semantics) | [PASS](#osr-scores-and-semantics) | [PASS](#osr-scores-and-semantics) | [PASS](#osr-scores-and-semantics) | [PASS](#osr-scores-and-semantics) |
| Feature export | [PASS](#osr-scores-and-semantics) | [PASS](#osr-scores-and-semantics) | [PASS](#requirements-traceability) | [PASS](#requirements-traceability) | [PASS](#requirements-traceability) |
| Semantic analysis interface | [PASS](#osr-scores-and-semantics) | [PASS](#osr-scores-and-semantics) | PARTIAL | PARTIAL | PARTIAL |
| Windows compatibility | [PASS](#checkpoint-and-windows-audit) | [PASS](#checkpoint-and-windows-audit) | [PASS](#checkpoint-and-windows-audit) | [PASS](#checkpoint-and-windows-audit) | [PASS](#checkpoint-and-windows-audit) |
| Synthetic integration verification | [PASS](#regression-and-evidence) | [PASS](#regression-and-evidence) | [PASS](#regression-and-evidence) | [PASS](#regression-and-evidence) | [PASS](#regression-and-evidence) |
| Production-data verification | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED |
| GitHub synchronization | [PASS](#final-git-and-acquisition-observation) | [PASS](#final-git-and-acquisition-observation) | [PASS](#final-git-and-acquisition-observation) | [PASS](#final-git-and-acquisition-observation) | [PASS](#final-git-and-acquisition-observation) |
