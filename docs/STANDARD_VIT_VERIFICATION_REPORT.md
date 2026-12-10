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
