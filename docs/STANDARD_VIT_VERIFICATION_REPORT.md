# Standard ViT verification

## Full-model smoke · 2026-12-10

On the NVIDIA RTX 4000 Ada with Python 3.12.10, torch 2.10.0+cu128, torchvision 0.25.0+cu128 and timm 1.0.31, the actual model processed two generated RGB inputs under BF16 autocast. It passed the no-network and no-checkpoint-read checks during random initialization. The initial state was saved once, reloaded into both models, and checked against a repeat from the same seed. A second trial seed produced different tensors.

| Observation | Measured value |
| --- | --- |
| Input, patch projection, patch sequence | 2 × 3 × 224 × 224, 2 × 768 × 14 × 14, 2 × 196 × 768 |
| Position and each of 12 blocks | 2 × 197 × 768 |
| Final CLS and logits | 2 × 768, 2 × 3 |
| Total / trainable / frozen parameters | 85,800,963 / 85,800,963 / 0 |
| Positional and classifier parameters | 151,296 and 2,307 |
| Cross-entropy | 0.884765625 |
| Peak allocated CUDA memory | 1,844,385,792 bytes |
| Forward allocation delta | 358,172,672 bytes, including tensors retained by instrumentation |
| AdamW state tensors | 686,408,312 bytes |
| Forward / backward / optimizer update | 0.5911 / 0.1708 / 0.1710 s |
| Synthetic model throughput | 2.14 images/s and 1.07 optimizer updates/s for one cold batch |
| Synthetic DataLoader throughput | 150.21 images/s for one pinned batch |

Projected tokens matched row-major flattening. The input to the blocks matched a single standard positional addition, and the head input matched the normalized CLS token. The combined QKV projection width was 2,304, with 12 heads of width 64 and scale 0.125. Each block used pre-normalization and a GELU MLP of width 3,072. Optimizer membership covered every parameter. The patch projection, position table, CLS token, blocks 0, 5 and 11, final normalization, and classifier had nonzero finite gradients and changed after one AdamW update.

The [smoke JSON](standard-vit-smoke.json) records per-layer shapes, gradient norms, maximum updates and the initial-state SHA-256. The synthetic timings include startup overhead and do not estimate full-dataset throughput.

## Pre-dataset integration · 2026-12-10

Data-free CLI validation ran with site packages disabled. The fixture suite exercises both authorized scratch profiles through production-shaped evidence in a temporary directory. It checks the archive, inventory and report contract, paired image and XML hashes, known and unknown partition membership, stale and malformed approvals, changed data/recipe/split/cohort/initial state, and fail-closed authorization. The fixture retained one selection and calibration cohort per their respective policies, committed one epoch before an interruption, resumed at the second epoch and evaluated the four cross-condition cells. The engine's separate deterministic fixture matched the uninterrupted final tensors and rejected a corrupt checkpoint.

The actual ViT CLS adapter returned `(1, 768)` for a generated 224 × 224 input. Its result matched `forward_features(input)[:, 0]` exactly, and the head reproduced the model logits. Synthetic semantic checks cover class geometry, source-excluded retrieval, known-training-only centroid fitting, unlabeled semantic difficulty, PCA and within-checkpoint representation stability. Probe tests cover explicit native masks, genuine black foreground, crop geometry, held-out donor selection and input gradients. The read-only preprocessing replay verified seven stored instances from five sources.

### Warmed-up synthetic GPU measurements

RTX 4000 Ada Generation, 20,475 MiB total, CUDA 12.8 PyTorch runtime and native BF16. This run used three synthetic known classes, two warmup and four measured AdamW updates per setting, and accumulation of two. GPU operations were synchronized between timed phases. The measurement and its recipe digest are in the [JSON report](standard-vit-resources.json). [Synthetic recipe](../tests/fixtures/standard_vit_resource_recipe.json)

| Micro-batch | Effective batch | Peak allocated bytes | Peak reserved bytes | Forward ms | Backward ms | Update ms | Images/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 1,789,971,968 | 2,027,945,984 | 31.45 | 54.94 | 35.07 | 9.62 |
| 2 | 4 | 1,801,565,184 | 2,030,043,136 | 29.92 | 41.59 | 31.63 | 22.90 |
| 4 | 8 | 1,942,961,152 | 2,109,734,912 | 34.85 | 46.02 | 35.46 | 40.57 |

Timing excludes dataset decode, transfer from a real loader, validation and checkpoint I/O. Production throughput and a resource assessment bound to the actual known class count and final recipe are pending. The local transfer candidate's tensor compatibility remains unmeasured. The historical architecture smoke and repository baseline remain linked above.

## Regression and verification

The approved Python environment was Python 3.12.10. Commands ran from the respective checkout roots.

| Verification | Command | Passed | Failed | Skipped | Runtime | Exit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standard ViT focused | `python -B -m unittest discover -s tests -p test_standard_vit.py -v` | 17 | 0 | 0 | 6.521 s | 0 |
| Full feature branch | `python -B -m unittest discover -s tests -v` with `PYTHONPATH=src` | 71 | 0 | 0 | 127.570 s | 0 |
| Hiera on main | `python -B -m unittest discover -s tests -p test_hiera.py -v` | 7 | 0 | 0 | 5.935 s | 0 |

Full discovery without `PYTHONPATH=src` hit the existing `test_ablation` import error. The configured run above exercised all tests and passed. `python -B -m pip check` reported no broken requirements. The live `validate-data` probe with the checked-in production template returned `Final inventory required` and exit 2. It produced no receipt. The production summary showed zero observed paired outcomes in both test conditions. Only temporary synthetic fixtures contained approval and training evidence.

Verified the feature implementation at `8fe9ce4`. A read-only Git merge preview against `c6541b7` found documentation conflicts in `docs/CHANGELOG.md` and `docs/PROJECT_STATUS.md`. Main's Hiera wrapper and tests have no source-file overlap with the ViT implementation.
