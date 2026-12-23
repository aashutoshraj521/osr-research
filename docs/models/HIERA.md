# Hiera-Base (`hiera_base_224`) Classifier Architecture

> **Superseded (`2026-12-23`)**: Standalone supervised-from-scratch Hiera training (`HIERA-ORIGINAL`/`HIERA-FOREGROUND`, `configs/hiera.json`, `scripts/hiera.py`) has been **removed** from active execution. The shared `HieraBase224Classifier` wrapper in `src/models/hiera.py` and `tests/test_hiera.py` are retained for the sole active Hiera-Base pipeline: two-stage sparse MAE pretraining + end-to-end supervised fine-tuning (`HIERA-E1`–`HIERA-E5`); see [`HIERA_MAE.md`](HIERA_MAE.md).

Standard 2D Hiera-Base (`hiera_base_224`) image-classification wrapper constructed directly from the pinned `timm==1.0.31` library for future Open Set Recognition (OSR) and foreground/background experiments.

- **Model ID**: `hiera_base_224`
- **Module paths**: [`src/models/hiera.py`](../../src/models/hiera.py), [`src/models/__init__.py`](../../src/models/__init__.py)
- **Acceptance tests**: [`tests/test_hiera.py`](../../tests/test_hiera.py)
- **Execution status**: CPU architecture and paired integration fixtures, full-model CUDA training and resource probes, and exact same-host epoch restart on synthetic inputs. Real data and training approval are pending.

---

## Historical standalone supervised pipeline (removed 2026-12-23)

Standalone supervised-from-scratch Hiera training (`HIERA-ORIGINAL`/`HIERA-FOREGROUND`, `configs/hiera.json`, `scripts/hiera.py`, and `configs/recipes/hiera_supervised_pilot.json`) was removed on `2026-12-23` (`RD-017`). See [`HIERA_MAE.md`](HIERA_MAE.md) for all active Hiera-Base commands, pilot optimization settings, and single-seed settings (`HIERA-E1`–`HIERA-E5`, `master_seed: 42`, `initial_repeats: 1`).

---

## 1. References and Pinned Environment

- **Hiera Paper**: Chaitanya Ryali, Yuan-Ting Hu, Daniel Bolya, Chen Wei, Haoqi Fan, Po-Yao Huang, Vaibhav Aggarwal, Arkabandhu Chowdhury, Omid Poursaeed, Judy Hoffman, Jitendra Malik, Yanghao Li, Christoph Feichtenhofer, *"Hiera: A Hierarchical Vision Transformer without the Bells-and-Whistles"*, ICML 2023 (`https://proceedings.mlr.press/v202/ryali23a.html`)
- **Original Implementation**: `https://github.com/facebookresearch/hiera`
- **Maintained `timm` Implementation & Documentation**:
  - Source: `https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/hiera.py`
  - Model docs: `https://huggingface.co/docs/timm/main/models/hiera`
  - Model API docs: `https://huggingface.co/docs/timm/main/model_api`
- **Pinned Runtime Packages** (verified in `..\test research\.venv`):
  - `timm==1.0.31`
  - `torch==2.10.0+cu128`
  - `torchvision==0.25.0+cu128`
  - Python `3.12.10`

---

## 2. Architecture Specification (`timm==1.0.31`)

`HieraBase224Classifier` instantiates `timm.create_model("hiera_base_224", pretrained=False, num_classes=num_classes)` where `num_classes` is a validated positive integer (`K >= 1`, not hardcoded to `1000`).

| Component | Verified Specification (`timm==1.0.31`) |
| --- | --- |
| **Model class** | `timm.models.hiera.Hiera` (`num_features = 768`) |
| **Stages & depths** | 4 stages, depths `(2, 3, 16, 3)` (`24` total `HieraBlock` layers, `stage_ends = [1, 4, 20, 23]`) |
| **Stage feature dims** | `(96, 192, 384, 768)` (`embed_dim=96`, `dim_mul=2.0`) |
| **Attention heads per stage** | `(1, 2, 4, 8)` (`num_heads=1`, `head_mul=2.0`, head dimension `96`) |
| **Patch embedding** | `PatchEmbed`: `Conv2d(3, 96, kernel_size=(7, 7), stride=(4, 4), padding=(3, 3))` -> `tokens_spatial_shape = [56, 56]` (`3,136` tokens) |
| **Query pooling** | `q_pool = 3`, `q_stride = (2, 2)` (applied at stage transitions `blocks[2]`, `blocks[5]`, `blocks[21]`; spatial grid `56x56 -> 28x28 -> 14x14 -> 7x7`, `49` tokens) |
| **Mask-unit attention** | `mask_unit_size = (8, 8)` (`mu_size = 64`, `mask_spatial_shape = [7, 7]`), `use_mask_unit_attn = (True, True, False, False)` (windowed mask-unit attention in stages 1–2; global attention in stages 3–4) |
| **Transformer block MLP & norm** | `mlp_ratio = 4.0`, `GELU(approximate='none')`, pre-norm `LayerNorm(eps=1e-06, elementwise_affine=True)`, `drop_path_rate = 0.0` |
| **Classifier head** | `timm.layers.classifier.ClNormMlpClassifierHead` (`pool_type='avg'`, `input_fmt='NLC'`, `norm=LayerNorm((768,), eps=1e-06, elementwise_affine=True)`, `pre_logits=Identity()`, `drop=Dropout(p=0.0, inplace=False)`, `fc=Linear(in_features=768, out_features=K, bias=True)`) |
| **Parameter count (`K = 1000`)** | **`51,524,968`** total parameters (`50,755,968` backbone + head norm parameters, plus `769 * K` parameters in `head.fc`), all with `requires_grad = True` |

### Upstream `default_cfg` Reference Metadata

When `pretrained=False`, the upstream `default_cfg` metadata is **not** used to fetch weights, but documents the standard upstream preprocessing convention:

- `hf_hub_id`: `'timm/hiera_base_224.mae_in1k_ft_in1k'` (`tag='mae_in1k_ft_in1k'`, unused when `pretrained=False`)
- `input_size`: `(3, 224, 224)`, `fixed_input_size`: `True`
- `mean`: `(0.485, 0.456, 0.406)`, `std`: `(0.229, 0.224, 0.225)`
- `interpolation`: `'bicubic'`, `crop_pct`: `0.9`, `crop_mode`: `'center'`
- `first_conv`: `'patch_embed.proj'`, `classifier`: `'head.fc'`

---

## 3. Tensor Shapes and Interface

All forward entry points validate that `x` is a floating-point `torch.Tensor` of shape `[B, 3, 224, 224]` with `B >= 1`.

| Method | Input | Output Shape | Notes |
| --- | --- | --- | --- |
| `forward_features(x)` | `[B, 3, 224, 224]` | `[B, 49, 768]` | Unpooled stage-4 spatial token features; no `torch.no_grad()` wrapper |
| `forward_head(feats, pre_logits=True)` | `[B, 49, 768]` | `[B, 768]` | Upstream global average pool over token dim (`dim=1`) -> `head.norm` (`LayerNorm(768)`) -> `head.pre_logits` (`Identity`) -> `head.drop` (`p=0.0`) |
| `forward_pooled_features(x)` | `[B, 3, 224, 224]` | `[B, 768]` | Calls `forward_head(forward_features(x), pre_logits=True)` |
| `forward(x)` | `[B, 3, 224, 224]` | `[B, K]` | Raw unnormalized classification logits (no `Softmax` or `LogSoftmax`) |
| `forward_head(feats, pre_logits=False)` | `[B, 49, 768]` | `[B, K]` | Applies `head.fc` on pooled features to emit raw logits |
| `forward_with_features(x)` | `[B, 3, 224, 224]` | `([B, K], [B, 768])` | Single-pass `(logits, pooled_features)` matching `forward(x)` and `forward_pooled_features(x)` |

---

## 4. Initialization Policy and MAE Pretraining Considerations

### Default Initialization (`pretrained=False`)

- **No checkpoint downloads or weight transfer**: `HieraBase224Classifier` always passes `pretrained=False` to `timm.create_model`. It never downloads weights, forces constructor device placement (parameters remain on CPU until caller calls `.to(device)`), or loads weights from HQ-SAM 2 (`src/vision.py`), DINOv2, CLIP, ViT, SAM 2's modified encoder, or other Hiera models.
- **Trainability**: Every parameter in `model.parameters()` has `requires_grad == True`.
- **Upstream `timm` initialization behavior**: `timm.models.hiera.Hiera` initializes `pos_embed` with `trunc_normal_(std=0.02)`, applies `init_weight_vit(..., classifier_name='head.fc')` (which initializes backbone `Linear`/`Conv2d` weights randomly while **zero-initializing** `head.fc.weight` and `head.fc.bias` to `0.0`), applies `fix_init_weight()` (rescaling `attn.proj.weight` and `mlp.fc2.weight` by `1 / sqrt(2 * layer_id)`), and scales `head.fc` weight/bias by `head_init_scale=0.001` (preserving exact `0.0`).
- **Step-1 gradient implication**: Because `head.fc` starts at exact `0.0`, a freshly initialized model emits exact `0.0` initial logits. On a single backward pass from fresh init with `K >= 2` and `F.cross_entropy`, `head.fc.weight` and `head.fc.bias` receive non-zero gradients while backbone `.grad` tensors are non-`None` exact zeros (`0.0`); subsequent optimizer steps break symmetry.

### MAE Pretraining Considerations

- Although `timm`'s `default_cfg` references `timm/hiera_base_224.mae_in1k_ft_in1k` (MAE self-supervised pretraining on ImageNet-1K followed by ImageNet-1K supervised fine-tuning), that configuration tag is **unused** under `pretrained=False`.
- In future `E1`–`E5` OSR experiments, using an ImageNet-1K MAE or supervised checkpoint vs random scratch initialization affects **Control 6** of [`docs/EXPERIMENT_PLAN.md`](../EXPERIMENT_PLAN.md) and OSR split isolation (ImageNet-1K checkpoints have been exposed to all 1,000 ImageNet classes, including any classes later designated as open-set unknowns).
- Any use of MAE-pretrained or externally fine-tuned checkpoints requires **explicit methodological review and researcher approval** before downloading or loading weights.

---

## 5. Usage Examples

Both import conventions used in this repository are supported without side effects on import:

- From repository root: `from src.models import HieraBase224Classifier, build_hiera_base_224`
- With `PYTHONPATH=src`: `from models import HieraBase224Classifier, build_hiera_base_224`

### Construction and Raw Logits

```python
import torch
import torch.nn.functional as F
from src.models import build_hiera_base_224

model = build_hiera_base_224(num_classes=200)  # dynamic positive integer K
x = torch.randn(4, 3, 224, 224)              # caller-preprocessed RGB tensor
targets = torch.tensor([0, 12, 45, 199], dtype=torch.long)

logits = model(x)                            # [4, 200] raw logits (no softmax)
loss = F.cross_entropy(logits, targets)
```

### Feature Extraction in Evaluation Mode

```python
import torch
from src.models import HieraBase224Classifier

model = HieraBase224Classifier(num_classes=200)
model.eval()

x = torch.randn(1, 3, 224, 224)
with torch.inference_mode():
    token_feats = model.forward_features(x)               # [1, 49, 768]
    pooled_from_tokens = model.forward_head(token_feats, pre_logits=True)  # [1, 768]
    pooled_feats = model.forward_pooled_features(x)       # [1, 768]
    logits, wf_pooled = model.forward_with_features(x)    # ([1, 200], [1, 768])
```

---

## 6. Lightweight Verification Results (`2026-12-10`)

All checks below ran on CPU using synthetic tensors (`..\test research\.venv\Scripts\python.exe`, `timm==1.0.31`, `torch==2.10.0+cu128`, `torchvision==0.25.0+cu128`).

1. **Targeted Hiera acceptance tests (repo-root `src.models` import path)**:
   - Command: `& "..\test research\.venv\Scripts\python.exe" -m unittest tests.test_hiera -v`
   - Result: **`Ran 7 tests in 6.387s` — `OK`** (exit code `0`).
   - Verified: zero import side effects and `pretrained=False` / no-download / CPU-only init; dual `src.models` and `models` import compatibility; `num_classes` validation (`0`, `-1`, booleans, floats, strings, `None` rejected; `1`, `7`, `1000` accepted); `51,524,968` params at `K=1000` (`50,755,968 + 769*7` at `K=7`) with `requires_grad=True`; synthetic `[1, 3, 224, 224]` and `[2, 3, 224, 224]` `.eval()` + `torch.inference_mode()` passes producing finite `[B, K]` raw logits (no `Softmax`/`LogSoftmax`), `[B, 49, 768]` token features, and `[B, 768]` pooled features; strict input validation; single-step `F.cross_entropy` + `.backward()`, `state_dict`/`load_state_dict` roundtrip, `.train()`/`.eval()`, and `.to("cpu")`.

2. **Full repository test suite (`PYTHONPATH=src`)**:
   - Command: `$env:PYTHONPATH = 'src'; & "..\test research\.venv\Scripts\python.exe" -m unittest discover -s tests -v`
   - Result: **`Ran 61 tests in 147.378s` — `OK`** (exit code `0`: `7` tests in `tests/test_hiera.py` + `54` existing tests across `test_ablation.py`, `test_archives.py`, `test_download.py`, `test_phase1_acceptance.py`, `test_phase2c_images.py`, `test_pipeline.py`, and `test_readiness.py`).

3. **Direct `timm==1.0.31` synthetic `[1, 3, 224, 224]` inspection (`.eval()` + `torch.inference_mode()`)**:
   - `total_params` (`K=1000`): `51,524,968`, all `requires_grad=True`
   - `logits`: shape `(1, 1000)`, `torch.float32`, finite (`max_abs=0.0` at fresh zero-init `head.fc`)
   - `forward_features(x)`: shape `(1, 49, 768)`, `torch.float32`, finite
   - `forward_pooled_features(x)`: shape `(1, 768)`, `torch.float32`, finite
   - `forward_with_features(x)`: exact tensor equality with `(forward(x), forward_pooled_features(x))`

---

## 7. Known Limitations and Non-Executed Scope

- **Fixed-resolution input constraint**: The classifier strictly requires preprocessed floating-point RGB tensors of shape `[B, 3, 224, 224]` (`B >= 1`). It performs no image decoding, resizing, center-cropping, padding, or channel normalization, and explicitly rejects other spatial dimensions, channel counts, batch sizes `< 1`, or integer dtypes with `ValueError`.
- **No variable-resolution or mask-token support exposed**: `HieraBase224Classifier` exposes standard fixed-`224x224` classification and pooled feature extraction only.
- **Historical wrapper-only checkpoint**: This section records the original architecture verification. Later synthetic training, OSR and CUDA results are in the [integration audit](../ARCHITECTURE_INTEGRATION_AUDIT.md). Real-data training and evaluation remain subject to the [experiment plan](../EXPERIMENT_PLAN.md).

## Post-training OSR

Use `scripts/hiera_mae.py features` to export the pooled tensor that enters the upstream linear classifier. See the [shared scoring runbook](OSR_SCORING.md) for the export commands, `--classifier-parameters`, and production evidence.

## Active pilot & single-seed policy

See [`HIERA_MAE.md`](HIERA_MAE.md) and [`configs/optimization_policies.json`](../../configs/optimization_policies.json) (`configs/hiera_mae.json`, `master_seed: 42`, `initial_repeats: 1`, reserved repeat seeds `43`/`44`). Standalone `configs/recipes/hiera_supervised_pilot.json` and `configs/hiera.json` were removed on `2026-12-23`.
