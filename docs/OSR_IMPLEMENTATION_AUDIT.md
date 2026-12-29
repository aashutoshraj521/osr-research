# OSR implementation audit

## Scope and Git

Work started on a clean `main` at `73048ce3a2db1c0770d5c9affb3234bc14cb9b25`. Fetch succeeded and the divergence was `0 0`. The six-family readiness checkpoint already included shared feature/semantic support (`458e456`) and canonical approval gates (`1314731`). The other local worktree and historical architecture integration branch were preserved.

| Synchronized checkpoint | Scope |
| --- | --- |
| `9c083241ef6c8161a644e85a6b0a31a3a7b4a39c` | Eight scorers, Parquet artifact contract, six-family exports and optional OSR dependency pins |
| `f461022612ea1d5d9b49103a70287385cde00f04` | Guarded lifecycle, evaluation, result aggregation, verified-input preparation and real-feature reference checks |
| Commit containing this audit | Runbook, approved-method record, final static refinements and verification evidence |

## Implementation and review

Reused raw MLS and stable negative energy, the inclusive known-validation order statistic, tie-aware ROC/OSCR calculations, canonical source/instance matching and receipt validation, archive evidence, seed derivation, atomic writes, and the shared classifier inference path. The existing semantic utilities cover geometry and background perturbation diagnostics. Statistical fitting, feature-to-class matching, COSTARR, safe numerical parameter packages and exact independent-effect reporting are implemented in `src/osr`. Code review traced each architecture’s actual pre-logit path. The scoring runbook records equations, pinned references, numerical defaults, resource estimates and exact PowerShell commands. [Scoring runbook](models/OSR_SCORING.md)

The repository changes are `src/osr/*.py`, `scripts/osr.py`, `configs/osr.json`, `requirements-osr.txt`, the feature/export modules under `src/{standard_vit,dinov3,convnextv2,resnet50,siglip2}/`, this audit and its JSON counterpart, README, six recognition runbooks, the status and changelog, the generative readiness note, and the adopted decision record. Hiera shares the two standard-ViT feature paths. The exporter adds classifier input only when requested. Training objectives, feature extractor architectures and historical tests remain as before.

The original COSTARR driver and paper agree on the correctly classified training subset and all-class logit extrema. The upstream implementation at `0676e762ef02475c6cbe8a56338accf344f8d11b` contains undefined statistics and a mismatched prototype tuple. The project implements the published score with the requested raw-argmax behavior at clipping ties, explicit invalid-fit and zero-norm checks and one checkpoint-keyed parameter package. The independently implemented SigLIP 2 adaptation uses normalized visual features, the scaled text weights in classifier order and the learned shared bias. Upstream code was inspected as a reference. [Paper `3.3](https://arxiv.org/html/2508.01087v1#S3.SS3) · [Official revision](https://github.com/Vastlab/COSTARR/tree/0676e762ef02475c6cbe8a56338accf344f8d11b)

## Static checks

| Check | Execution and result |
| --- | --- |
| Runtime | Python 3.12.10, PyTorch 2.10.0+cu128, TorchVision 0.25.0+cu128, timm 1.0.31, NumPy 1.26.4, SciPy 1.13.1, PyArrow 17.0.0. RTX 4000 Ada, 20,475 MiB. Windows reported 133,848,376 KiB physical RAM with 113,998,592 KiB free during static checks. |
| Dependency metadata | `python -B -m pip check` returned exit 0 with no broken requirements. The Windows wheel-only resolver accepted scikit-learn 1.6.1, threadpoolctl 3.6.0 and joblib 1.5.1. An isolated temporary wheel install imported all three alongside the existing NumPy and SciPy and exposed the expected estimator APIs. The shared environment was preserved. |
| Syntax and imports | In-memory `compile(path.read_bytes(), str(path), 'exec')` passed for all 23 changed Python files. Direct import checks covered scorer, export, authorization, evaluation, summary and verification modules. The checks did not fit estimators or initialize recognition models. |
| Configuration | `python -B scripts/osr.py validate-config` returned exit 0 and digest `27aa2911b454a8328bf41568d932b24e3bec67aa66c14939603e97d2f85270b4`. The reference config has production disabled. |
| Command interfaces | Both top-level help and all seven subcommand help pages returned exit 0. Feature help was checked on all six recognition entry points. |
| Git hygiene | `git diff --check` and `git diff --cached --check` returned exit 0. Only source, configuration and documentation were staged. |

## Method acceptance

The mathematical review column describes comparison of the implemented equations and code paths with references. No numerical detector verification has been executed.

| Method | Implementation | Mathematical review | Static checks | Real-data verification | Production evaluation |
| --- | --- | --- | --- | --- | --- |
| MLS | IMPLEMENTED | PREVIOUSLY VERIFIED rule reused | STATICALLY VERIFIED | PENDING REAL DATA | BLOCKED |
| Energy | IMPLEMENTED | PREVIOUSLY VERIFIED rule reused | STATICALLY VERIFIED | PENDING REAL DATA | BLOCKED |
| Diagonal Gaussian | IMPLEMENTED | Equation reviewed | STATICALLY VERIFIED | PENDING REAL DATA | BLOCKED |
| Mahalanobis | IMPLEMENTED | Equation reviewed | STATICALLY VERIFIED | PENDING REAL DATA | BLOCKED |
| GMM | IMPLEMENTED | Equation reviewed | STATICALLY VERIFIED | PENDING REAL DATA | BLOCKED |
| COSTARR | IMPLEMENTED | Equation reviewed | STATICALLY VERIFIED | PENDING REAL DATA | BLOCKED |
| Euclidean | IMPLEMENTED | Equation reviewed | STATICALLY VERIFIED | PENDING REAL DATA | BLOCKED |
| Cosine | IMPLEMENTED | Equation reviewed | STATICALLY VERIFIED | PENDING REAL DATA | BLOCKED |

## Architecture compatibility

“Implemented” means the export/scorer path exists and was inspected statically. Every architecture requires both approved production evidence and real-feature parity. SigLIP 2 includes the official pretrained reference.

| Architecture | Native pooled export | Class mapping | Gaussian | Mahalanobis | GMM | COSTARR adapter | Logit parity | Centroids | Serialization | Production gate |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ViT-B/16 | 768 | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | PENDING REAL DATA | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED, execution blocked |
| Hiera-Base | 768 | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | PENDING REAL DATA | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED, execution blocked |
| DINOv3 ViT-B/16 | 768 | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | PENDING REAL DATA | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED, execution blocked |
| ConvNeXt V2-Base | 1024 | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | PENDING REAL DATA | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED, execution blocked |
| ResNet-50 V1.5 | 2048 | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | PENDING REAL DATA | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED, execution blocked |
| SigLIP 2 Base/16 | 768 | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED | PENDING REAL DATA | IMPLEMENTED | IMPLEMENTED | IMPLEMENTED, execution blocked |

## Deferred work and production blockers

Canonical archive completion and verification, production dataset construction, reviewed split and source cohort, recognition approvals and checkpoints, real exports, approved scoring configuration and stage-specific OSR approvals remain required. For COSTARR, a passing reconstruction report is required for held-out evaluation. The first real-feature checks should establish available class/source support, numerical floors, covariance conditioning and resource requirements. For later scientific reporting, confirm the repeated-source policy, paired repeat plan, inferential comparisons and any PCA sensitivity analysis.

No synthetic fixtures, random image experiments, production recognition training, detector fitting, threshold calibration, real feature inspection, real-feature verification, or held-out evaluation were executed. Existing historical results remain historical. Exact Mahalanobis and optional PCA fits require enough RAM for dense work arrays. GMM class scans use Parquet statistics when available and can rescan row groups on poorly grouped shards. Direct per-class checks in the verification command default to three classes and can be extended with `--class-limit`. Actual memory, runtime and all performance claims remain pending.

## Read-only acquisition snapshot

| Resource | Observed state |
| --- | --- |
| Validation JPEG archive | Manifest complete, 6,744,924,160 bytes, MD5 `29b22e2961454d5413ddabcf34fc5622`. This session read the manifest and performed no new archive digest or decode. |
| Training JPEG archive | Active download. Torrent state recorded 11,850 of 70,524 pieces verified and 24,851,251,200 of 147,897,477,120 bytes. The partial file exposed 24,851,251,200 bytes. No final digest is available. |
| Downloader and disk | Two related Python launch processes were observed. The zero-byte writer lock file was present and was not acquired. HDD had 954,891,575,296 bytes free in the snapshot. |

No process, lock, manifest, archive or partial download was modified during this task.
