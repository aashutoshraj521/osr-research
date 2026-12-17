"""Code-verified 6-architecture compatibility matrix for rectangular bucketing and OSR training.

Inspects all six recognition model families implemented in ``osr-research`` (Standard ViT,
Hiera, DINOv3, ConvNeXt V2 + FCMAE, ResNet-50 V1.5, and SigLIP 2) purely read-only,
verifying cited repository files, line ranges, and symbols without modifying any model or
checkpoint code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CodeReference:
    path: str
    lines: str
    symbol: str
    note: str

    def to_dict(self) -> dict[str, str]:
        return {
            "path": self.path,
            "lines": self.lines,
            "symbol": self.symbol,
            "note": self.note,
        }


def _repo_root(repo_root: Path | str | None = None) -> Path:
    if repo_root is not None:
        return Path(repo_root).resolve()
    return Path(__file__).resolve().parents[2]


def _verify_repo_reference(root: Path, ref: CodeReference) -> dict[str, Any]:
    target = root / ref.path
    if not target.is_file():
        return {"path": ref.path, "exists": False, "valid_lines": False, "symbol_present": False}
    text = target.read_text(encoding="utf-8-sig")
    lines_list = text.splitlines()
    total_lines = len(lines_list)
    start_s, _, end_s = ref.lines.partition("-")
    start_line = int(start_s)
    end_line = int(end_s) if end_s else start_line
    valid_lines = 1 <= start_line <= end_line <= total_lines
    snippet = "\n".join(lines_list[start_line - 1 : end_line]) if valid_lines else ""
    if ref.symbol:
        parts = ref.symbol.split(".")
        symbol_present = all(part in text for part in parts) and (parts[-1] in snippet)
    else:
        symbol_present = True
    return {
        "path": ref.path,
        "lines": ref.lines,
        "symbol": ref.symbol,
        "exists": True,
        "total_lines": total_lines,
        "valid_lines": valid_lines,
        "symbol_present": symbol_present,
    }


def _verify_external_library_specs() -> dict[str, dict[str, Any]]:
    """Read-only inspection of installed timm/torchvision/transformers paths & versions."""
    info: dict[str, dict[str, Any]] = {}
    import timm
    import timm.layers.patch_embed as pe_mod
    import timm.models.convnext as cnx_mod
    import timm.models.hiera as hiera_mod
    import timm.models.vision_transformer as vit_mod
    import torchvision
    import torchvision.models.resnet as res_mod

    for name, mod, ver in (
        ("timm.models.vision_transformer", vit_mod, timm.__version__),
        ("timm.layers.patch_embed", pe_mod, timm.__version__),
        ("timm.models.hiera", hiera_mod, timm.__version__),
        ("timm.models.convnext", cnx_mod, timm.__version__),
        ("torchvision.models.resnet", res_mod, torchvision.__version__),
    ):
        p = Path(mod.__file__)
        info[name] = {
            "version": ver,
            "file": str(p),
            "exists": p.is_file(),
            "lines": len(p.read_text(encoding="utf-8").splitlines()) if p.is_file() else 0,
        }
    try:
        import transformers
        import transformers.models.siglip.modeling_siglip as siglip_mod

        p = Path(siglip_mod.__file__)
        info["transformers.models.siglip.modeling_siglip"] = {
            "version": transformers.__version__,
            "file": str(p),
            "exists": p.is_file(),
            "lines": len(p.read_text(encoding="utf-8").splitlines()) if p.is_file() else 0,
        }
    except ImportError as exc:
        info["transformers.models.siglip.modeling_siglip"] = {
            "version": None,
            "file": None,
            "exists": False,
            "note": f"Optional transformers dependency not on sys.path: {exc}",
        }
    return info


def build_compatibility_specs() -> list[dict[str, Any]]:
    """Build full code-verified specification for all 6 architectures."""
    return [
        {
            "architecture_id": "standard_vit_b16",
            "display_name": "Standard Vision Transformer (ViT-B/16)",
            "model_id": "vit_base_patch16_224",
            "family_type": "ViT (Isotropic Global Attention)",
            "supports_rectangular_as_implemented": False,
            "supports_rectangular_with_adaptation": True,
            "adaptation_status": "Gated on separate researcher approval (fixed 224x224 in approved recipe).",
            "patch_or_stride_divisor": 16,
            "min_height": 16,
            "min_width": 16,
            "approved_square_resolution": [224, 224],
            "rectangular_patch_grids": (
                "Supported structurally in timm VisionTransformer only when dynamic_img_size=True "
                "(timm VisionTransformer.__init__ L858-860, _pos_embed L1099-1108); disabled in current "
                "build_model() which instantiates strict_img_size=True."
            ),
            "positional_encoding": "Learned 1D absolute pos_embed of shape [1, 197, 768] (1 CLS + 14x14 patches).",
            "positional_interpolation": (
                "timm resample_abs_pos_embed() performs bicubic 2D interpolation over spatial grid while "
                "preserving CLS token when dynamic_img_size=True or set_input_size() is called; NOT enabled in repo."
            ),
            "rope_or_relative_pos": "None.",
            "window_attention_constraints": "None (global self-attention across all patches + CLS).",
            "internal_padding": (
                "None by default (dynamic_img_pad=False in PatchEmbed L43/L135-138); strict_img_size=True asserts "
                "exact H==224 and W==224."
            ),
            "token_complexity": "O(N^2) attention over N = 1 + (H/16)*(W/16) tokens (~197 tokens at 50,176 px budget).",
            "checkpoint_compatibility": (
                "Scratch init works at any fixed size if enabled; fallback checkpoint vit_base_patch16_224.augreg_in1k "
                "enforces exact key and shape match in load_pretrained_backbone() (pos_embed=[1, 197, 768]), requiring "
                "pos_embed resampling before loading if resolution changes."
            ),
            "cnn_cumulative_stride": None,
            "min_feature_dims": "1x1 patch grid (H>=16, W>=16, divisible by 16).",
            "pooling_and_classifier_head": "CLS token + final LayerNorm -> Linear(768, K) (pre_logits CLS=768).",
            "batchnorm_and_partial_batches": (
                "No BatchNorm (LayerNorm only); invariant to physical batch size including partial tail B=1."
            ),
            "fcmae_rectangular_notes": "Not applicable.",
            "recommended_bucket_alignment": 16,
            "code_references": [
                CodeReference("src/standard_vit/model.py", "19-34", "build_model", "timm.create_model without dynamic_img_size"),
                CodeReference("src/standard_vit/model.py", "49-68", "load_pretrained_backbone", "Exact state_dict shape check"),
                CodeReference("src/standard_vit/data.py", "206-210", "patch_grid", "Checks H,W >= 16 and % 16 == 0"),
                CodeReference("src/standard_vit/data.py", "213-235", "InputTransform", "PairedDataset fixes size=(224, 224)"),
                CodeReference("src/standard_vit/config.py", "19-26", "profiles", "Enforces spec['resolution'] == 224"),
                CodeReference("configs/standard_vit.json", "1-24", "vit_base_patch16_224", "Locked resolution=224"),
            ],
            "external_references": [
                "timm/models/vision_transformer.py:757-949 (VisionTransformer.__init__, dynamic_img_size L854-861)",
                "timm/models/vision_transformer.py:1061-1125 (set_input_size & _pos_embed resample_abs_pos_embed)",
                "timm/layers/patch_embed.py:26-145 (PatchEmbed strict_img_size L122-134 & dynamic_img_pad L135-138)",
            ],
        },
        {
            "architecture_id": "hiera_base_224",
            "display_name": "Hiera-Base (hiera_base_224)",
            "model_id": "hiera_base_224",
            "family_type": "Hierarchical Masked-Unit Vision Transformer",
            "supports_rectangular_as_implemented": False,
            "supports_rectangular_with_adaptation": False,
            "adaptation_status": (
                "Blocked without deep upstream fork: fixed pos_embed, static Unroll/Reroll schedules, and "
                "8x8 mask-unit attention grids bind to 224x224."
            ),
            "patch_or_stride_divisor": 32,
            "min_height": 224,
            "min_width": 224,
            "approved_square_resolution": [224, 224],
            "rectangular_patch_grids": (
                "Rejected at wrapper level (_validate_input enforces [B, 3, 224, 224]) AND incompatible with "
                "upstream timm hiera_base_224 without rebuilding Unroll/Reroll and positional embeddings."
            ),
            "positional_encoding": (
                "Fixed learned 1D pos_embed of shape [1, 3136, 96] (56x56 stem grid); hiera_base_224 sets "
                "abs_win_pos_embed=False and sep_pos_embed=False."
            ),
            "positional_interpolation": (
                "None in hiera_base_224 (_pos_embed L715-716 adds self.pos_embed directly without interpolation; "
                "checkpoint_filter_fn L980-988 explicitly comments out resampling)."
            ),
            "rope_or_relative_pos": "None.",
            "window_attention_constraints": (
                "Stages 0 & 1 use local MaskUnitAttention (mask_unit_attn=(True, True, False, False)) with "
                "mask_unit_size=(8, 8) over stem stride-4 patches -> requires (H/4, W/4) divisible by (8, 8), "
                "i.e. 32-pixel divisibility, plus static Unroll.size/Reroll.schedule initialized from img_size=(224, 224)."
            ),
            "internal_padding": "None; mismatched dims crash Unroll.forward view() reshapes.",
            "token_complexity": (
                "Windowed attention O(M * w^2) in stages 0-1 (64 / 16 tokens per window), global O(N^2) in "
                "stages 2-3 (196 / 49 tokens at 224x224)."
            ),
            "checkpoint_compatibility": "Scratch-only (src/standard_vit/model.py:74-75); fixed [1, 3136, 96] pos_embed.",
            "cnn_cumulative_stride": 32,
            "min_feature_dims": "Fixed 7x7 final token grid [B, 49, 768] at 224x224 (4x patch_stride * 2^3 q_pool = 32).",
            "pooling_and_classifier_head": "ClNormMlpClassifierHead: global mean pool over 49 tokens + LayerNorm -> Linear(768, K).",
            "batchnorm_and_partial_batches": (
                "No BatchNorm (LayerNorm only); safe for B >= 1 (_validate_input rejects B < 1)."
            ),
            "fcmae_rectangular_notes": "Not applicable.",
            "recommended_bucket_alignment": None,
            "code_references": [
                CodeReference("src/models/hiera.py", "7-9", "HIERA_INPUT_SIZE", "Hardcoded (3, 224, 224)"),
                CodeReference("src/models/hiera.py", "39-56", "_validate_input", "Raises ValueError if shape[1:] != (3, 224, 224)"),
                CodeReference("src/standard_vit/config.py", "47-57", "hiera_profiles", "Enforces resolution == 224"),
                CodeReference("configs/hiera.json", "1-10", "hiera_base_224", "Fixed resolution: 224"),
                CodeReference("scripts/hiera.py", "1-13", "HIERA_MODEL", "Delegates to standard_vit.cli"),
            ],
            "external_references": [
                "timm/models/hiera.py:117-257 (Unroll & Reroll baked to img_size and q_stride)",
                "timm/models/hiera.py:260-349 (MaskUnitAttention 5D windowed attention)",
                "timm/models/hiera.py:468-617 (Hiera.__init__: stride-4 stem, q_pool=3, mask_unit_size=(8,8), pos_embed [1,3136,96])",
                "timm/models/hiera.py:702-728, 980-988, 1026-1029 (No pos_embed interpolation in hiera_base_224)",
            ],
        },
        {
            "architecture_id": "dinov3_vitb16",
            "display_name": "DINOv3 (dinov3_vitb16 / dinov3_vits16)",
            "model_id": "dinov3_vitb16",
            "family_type": "ViT with Axial RoPE + DINO/iBOT/KoLeo/Gram SSL + Linear Probe",
            "supports_rectangular_as_implemented": True,
            "supports_rectangular_with_adaptation": True,
            "adaptation_status": (
                "Backbone natively supports any H, W >= 16 divisible by 16 via AxialRotary RoPE! "
                "However, SSL MultiCrop uses fixed square 224/96/448 crops by recipe and linear.py currently calls square PairedDataset."
            ),
            "patch_or_stride_divisor": 16,
            "min_height": 16,
            "min_width": 16,
            "approved_square_resolution": [224, 224],
            "rectangular_patch_grids": (
                "Natively supported in DinoVisionTransformer.forward_features() (grid = H//16, W//16; "
                "tested on 48x64 and 32x48 in tests/test_dinov3.py)."
            ),
            "positional_encoding": "Zero absolute positional embedding table; positional geometry comes purely from AxialRotary RoPE.",
            "positional_interpolation": "Not required — AxialRotary generates dynamic sin/cos phases for arbitrary (H//16, W//16) grids.",
            "rope_or_relative_pos": (
                "AxialRotary normalizes y and x patch-center coordinates independently to [-1, 1] in FP32 with base=100; "
                "requires head_dim % 4 == 0 (satisfied: B/16 & S/16 head_dim=64). Prefix CLS & storage tokens unrotated."
            ),
            "window_attention_constraints": "None (global self-attention via SDPA or standard FP32 attention).",
            "internal_padding": "None; forward_features() raises ValueError if H % 16 != 0 or W % 16 != 0 or min(H,W) < 16.",
            "token_complexity": "O(N^2) attention over N = 1 + storage_tokens + (H/16)*(W/16) tokens.",
            "checkpoint_compatibility": (
                "100% portable across any 16-divisible rectangular bucket because no positional tables depend on H or W."
            ),
            "cnn_cumulative_stride": None,
            "min_feature_dims": "1x1 patch grid (H>=16, W>=16, % 16 == 0); Gram stage bicubic-interpolates anchor grid to student grid.",
            "pooling_and_classifier_head": (
                "CLS token + final LayerNorm (768-d for B/16, 384-d for S/16) -> Linear(D, K) in DinoLinearClassifier."
            ),
            "batchnorm_and_partial_batches": (
                "No BatchNorm (LayerNorm only) in backbone/linear head, safe for B=1 in linear stage; "
                "HOWEVER SSL koleo_loss strictly requires physical micro_batch_size >= 2 (fails on B=1 partial batch)."
            ),
            "fcmae_rectangular_notes": "Uses rectangular block_mask() on arbitrary patch grids (rows, cols) in make_masks().",
            "recommended_bucket_alignment": 16,
            "code_references": [
                CodeReference("src/models/dinov3.py", "14-15", "PATCH_SIZE", "PATCH_SIZE = 16; B/16 & S/16 variants"),
                CodeReference("src/models/dinov3.py", "26-50", "AxialRotary", "Dynamic normalized H/W RoPE phases; head_dim % 4 == 0"),
                CodeReference("src/models/dinov3.py", "124-149", "forward_features", "Enforces min(H,W)>=16 and %16==0; dynamic grid"),
                CodeReference("src/models/dinov3.py", "168-195", "DinoLinearClassifier", "Frozen backbone + trainable linear head"),
                CodeReference("src/dinov3/ssl.py", "66-76", "koleo_loss", "Requires physical micro_batch_size >= 2"),
                CodeReference("src/dinov3/ssl.py", "121-163", "DinoSSL.forward", "Bicubic spatial resize when anchor.grid != student.grid (L155-158)"),
                CodeReference("src/dinov3/data.py", "112-170", "MultiCrop", "SSL RandomResizedCrop square views (224/96/448)"),
                CodeReference("src/dinov3/linear.py", "28-30", "make_dataset", "Delegates to square PairedDataset"),
            ],
            "external_references": [
                "Pure PyTorch implementation in src/models/dinov3.py (zero external timm/transformers model dependency).",
            ],
        },
        {
            "architecture_id": "convnextv2_base_fcmae",
            "display_name": "ConvNeXt V2-Base + Dense FCMAE",
            "model_id": "convnextv2_base",
            "family_type": "Pure Convolutional Architecture with GRN & Dense Masked Autoencoding",
            "supports_rectangular_as_implemented": True,
            "supports_rectangular_with_adaptation": True,
            "adaptation_status": (
                "Fully supports rectangular buckets divisible by 32 (min side >= 64 in config) across both "
                "FG-FCMAE pretraining and supervised fine-tuning."
            ),
            "patch_or_stride_divisor": 32,
            "min_height": 64,
            "min_width": 64,
            "approved_square_resolution": [224, 224],
            "rectangular_patch_grids": (
                "Natively supported: BucketDataset supports list of [H, W] buckets; FCMAE patch_grid(H, W) requires "
                "H, W >= 32 and % 32 == 0 (config requires >= 64 so >= 2x2 patches)."
            ),
            "positional_encoding": "None (purely translation-equivariant 7x7 depthwise & 4x4/2x2 convolutions).",
            "positional_interpolation": "Not applicable (no positional embeddings).",
            "rope_or_relative_pos": "None.",
            "window_attention_constraints": "None (7x7 depthwise conv kernels).",
            "internal_padding": (
                "ConvNeXt uses valid/same conv padding (no dynamic input padding); letterbox border validity is "
                "explicitly tracked via boolean 'valid' mask in BucketDataset and FCMAE."
            ),
            "token_complexity": "Linear O(H * W) in pixels / O(gh * gw) in 32x32 FCMAE patches (no quadratic attention).",
            "checkpoint_compatibility": (
                "100% portable across resolutions: transfer_encoder() checks exact spatial encoder keys; "
                "weights depend only on channel dims [128, 256, 512, 1024]."
            ),
            "cnn_cumulative_stride": 32,
            "min_feature_dims": (
                "Encoder output map is [B, 1024, H//32, W//32]; FCMAE requires >= 32x32 (1x1 grid), config enforces "
                ">= 64x64 (>= 2x2 grid) so at least 1 patch stays visible alongside masked patches."
            ),
            "pooling_and_classifier_head": (
                "Global spatial mean over [H//32, W//32] -> affine LayerNorm -> Linear(1024, K)."
            ),
            "batchnorm_and_partial_batches": (
                "No BatchNorm (LayerNorm2d + channels-last LayerNorm + per-sample spatial GRN); safe on B=1 partial "
                "batches. Note: epoch_groups() currently splits mixed buckets inside effective batches and drops < effective tail."
            ),
            "fcmae_rectangular_notes": (
                "FCMAE fully handles rectangular HxW (% 32 == 0): random_mask() excludes all-padding patches via "
                "eligible = patchify(valid).any(-1) and ensures >= 1 eligible patch remains visible when padded; "
                "weighted_reconstruction_terms() excludes ~valid pixels and weights foreground/background cleanly; "
                "optimizer_update() fails closed if an entire effective batch has zero scored foreground pixels."
            ),
            "recommended_bucket_alignment": 32,
            "code_references": [
                CodeReference("src/models/convnextv2.py", "6-52", "ConvNeXtV2Classifier", "timm convnextv2_base wrapper"),
                CodeReference("src/convnextv2/fcmae.py", "8-15", "patch_grid", "Requires H,W >= 32 and % 32 == 0"),
                CodeReference("src/convnextv2/fcmae.py", "38-49", "random_mask", "Padding-aware rectangular patch masking"),
                CodeReference("src/convnextv2/fcmae.py", "56-79", "masked_block", "Zeroes hidden activations before conv & GRN"),
                CodeReference("src/convnextv2/fcmae.py", "132-147", "weighted_reconstruction_terms", "FG-FCMAE masked+valid+fg loss"),
                CodeReference("src/convnextv2/fcmae.py", "181-202", "transfer_encoder", "Strict spatial encoder transfer"),
                CodeReference("src/convnextv2/data.py", "20-23", "bucket_for", "Nearest log(W/H) bucket assignment"),
                CodeReference("src/convnextv2/data.py", "180-268", "BucketDataset", "Rectangular letterbox, valid map & epoch_groups"),
                CodeReference("src/convnextv2/config.py", "34-65", "load_config", "Requires buckets H,W >= 64 and % 32 == 0 (L57-65)"),
                CodeReference("src/convnextv2/trainer.py", "207-230", "optimizer_update", "Fails on zero effective reconstruction weight"),
            ],
            "external_references": [
                "timm/models/convnext.py:123-219 (ConvNeXtBlock 7x7 dwconv, GRN, no BatchNorm)",
                "timm/models/convnext.py:344-642 (ConvNeXt stride-4 stem + three stride-2 downsamples = 32x reduction)",
                "timm/models/convnext.py:1390-1394 (convnextv2_base depths=[3,3,27,3], dims=[128,256,512,1024])",
            ],
        },
        {
            "architecture_id": "resnet50_v1_5",
            "display_name": "TorchVision ResNet-50 V1.5",
            "model_id": "resnet50",
            "family_type": "Standard Residual CNN with BatchNorm2d",
            "supports_rectangular_as_implemented": True,
            "supports_rectangular_with_adaptation": True,
            "adaptation_status": (
                "Supports rectangular [H, W] buckets >= 33x33 with homogeneous physical batches; "
                "requires careful BatchNorm sensitivity evaluation on small/partial tail batches."
            ),
            "patch_or_stride_divisor": 1,
            "min_height": 33,
            "min_width": 33,
            "approved_square_resolution": [224, 224],
            "rectangular_patch_grids": "Not patch-based; accepts any integer (H, W) >= (33, 33) (alignment 16 or 32 recommended for hardware efficiency).",
            "positional_encoding": "None.",
            "positional_interpolation": "Not applicable.",
            "rope_or_relative_pos": "None.",
            "window_attention_constraints": "None.",
            "internal_padding": "Standard Conv2d/MaxPool2d padding (3, 1, 1); odd dimensions handled cleanly.",
            "token_complexity": "Linear O(H * W) in pixels.",
            "checkpoint_compatibility": "100% portable across all resolutions >= 33x33 (AdaptiveAvgPool2d((1, 1)) decouples fc from H,W).",
            "cnn_cumulative_stride": 32,
            "min_feature_dims": (
                "Output map before pooling has shape [B, 2048, ceil(H/32), ceil(W/32)]. At min(H, W) <= 32, "
                "layer4 map becomes 1x1 spatial, causing BatchNorm2d.train() to crash when B == 1; config enforces >= 33 (>= 2x2)."
            ),
            "pooling_and_classifier_head": "AdaptiveAvgPool2d((1, 1)) -> flatten [B, 2048] -> Linear(2048, K).",
            "batchnorm_and_partial_batches": (
                "CRITICAL SENSITIVITY: Uses BatchNorm2d throughout stem & all 16 bottleneck blocks. "
                "Physical micro-batch statistics update running_mean/var per sub-batch; small physical batches "
                "or trailing partial batches (especially B=1) inflate BN variance and skew running stats. "
                "epoch_groups() currently splits mixed buckets inside effective batches (logged via physical_batch_counts); "
                "optimizer_update(..., restore_buffers_on_overflow=True) restores BN buffers on AMP overflow."
            ),
            "fcmae_rectangular_notes": "Not applicable.",
            "recommended_bucket_alignment": 32,
            "code_references": [
                CodeReference("src/models/resnet50.py", "10-59", "ResNet50Classifier", "Wraps torchvision resnet50; adaptive avgpool -> fc"),
                CodeReference("src/resnet50/config.py", "20-33", "load_config", "Requires bucket sides >= 33 for BatchNorm (L27-33)"),
                CodeReference("src/resnet50/trainer.py", "40-124", "fit", "Uses epoch_groups, physical_batch_counts, restore_buffers_on_overflow=True"),
                CodeReference("configs/resnet50.json", "6-12", "buckets", "Configured [[224, 224]]"),
            ],
            "external_references": [
                "torchvision/models/resnet.py:166-285 (conv1 stride 2, maxpool stride 2, layer2-4 stride 2 = 32x, BatchNorm2d, AdaptiveAvgPool2d((1,1)))",
            ],
        },
        {
            "architecture_id": "siglip2_base_patch16_224",
            "display_name": "Pretrained SigLIP 2 Base/16",
            "model_id": "siglip2_base_patch16_224",
            "family_type": "Pretrained Vision-Language ViT with MAP Pooling",
            "supports_rectangular_as_implemented": False,
            "supports_rectangular_with_adaptation": False,
            "adaptation_status": (
                "Fixed 224x224 strictly enforced by wrapper, config, and pretrained checkpoint weights; "
                "upstream transformers supports interpolate_pos_encoding=True for 16-divisible grids, but "
                "google/siglip2-base-patch16-224 was pretrained strictly on 224x224 (unlike NaFlex checkpoints)."
            ),
            "patch_or_stride_divisor": 16,
            "min_height": 224,
            "min_width": 224,
            "approved_square_resolution": [224, 224],
            "rectangular_patch_grids": (
                "Rejected by Siglip2Classifier.forward_features() (requires exact [B, 3, 224, 224]) and "
                "siglip2.config.load_config() (requires buckets == [[224, 224]])."
            ),
            "positional_encoding": "Learned 2D-grid absolute position_embedding [196, 768] (14x14 patches, no CLS token).",
            "positional_interpolation": (
                "Upstream SiglipVisionEmbeddings.interpolate_pos_encoding() implements bicubic interpolation over "
                "(14, 14) -> (H//16, W//16), explicitly disabled by interpolate_pos_encoding=False in Siglip2Classifier."
            ),
            "rope_or_relative_pos": "None.",
            "window_attention_constraints": "None (global self-attention).",
            "internal_padding": "None; Conv2d patch_embedding uses padding='valid', stride=16.",
            "token_complexity": "O(N^2) attention over N = (H/16)*(W/16) patches (196 at 224x224).",
            "checkpoint_compatibility": (
                "Pinned SHA-256 google/siglip2-base-patch16-224 rev 75de2d55... expects 224x224; variable-aspect "
                "evaluation/fine-tuning would distort pretrained 14x14 positional embeddings unless switching to a NaFlex checkpoint."
            ),
            "cnn_cumulative_stride": None,
            "min_feature_dims": "Fixed 14x14 patch grid (224x224) as implemented; 16-divisible if interpolated.",
            "pooling_and_classifier_head": (
                "SiglipMultiheadAttentionPoolingHead (learned probe query cross-attending over encoder tokens -> 768-d) "
                "+ unit L2 cosine against frozen text_embeddings * exp(logit_scale) + logit_bias."
            ),
            "batchnorm_and_partial_batches": "No BatchNorm (LayerNorm only); safe for B=1 partial batches.",
            "fcmae_rectangular_notes": "Not applicable.",
            "recommended_bucket_alignment": None,
            "code_references": [
                CodeReference("src/models/siglip2.py", "29-34", "forward_features", "Rejects != (3, 224, 224) & passes interpolate_pos_encoding=False"),
                CodeReference("src/models/siglip2.py", "35-48", "matching", "Unit L2 visual alignment against frozen text buffer"),
                CodeReference("src/siglip2/config.py", "15-38", "load_config", "Requires input.buckets == [[224, 224]] (L22-25)"),
                CodeReference("src/siglip2/pretrained.py", "52-76", "Pretrained", "Validates image_size=224, patch_size=16 (L63-76)"),
                CodeReference("configs/siglip2.json", "1-14", "siglip2_base_patch16_224", "Fixed buckets=[[224, 224]]"),
            ],
            "external_references": [
                "transformers/models/siglip/modeling_siglip.py:216-285 (SiglipVisionEmbeddings, interpolate_pos_encoding bicubic L237-273)",
                "transformers/models/siglip/modeling_siglip.py:678-737 (SiglipVisionTransformer & SiglipMultiheadAttentionPoolingHead)",
            ],
        },
    ]


def inspect_architecture_compatibility(
    repo_root: Path | str | None = None,
    *,
    verify_files: bool = True,
    verify_external_libs: bool = True,
) -> dict[str, Any]:
    """Return the code-verified 6-architecture compatibility matrix and verification status."""
    root = _repo_root(repo_root)
    specs = build_compatibility_specs()

    verified_entries: list[dict[str, Any]] = []
    all_refs_ok = True
    for entry in specs:
        refs = entry["code_references"]
        ref_dicts = [r.to_dict() for r in refs]
        verification_results: list[dict[str, Any]] = []
        if verify_files:
            for r in refs:
                res = _verify_repo_reference(root, r)
                verification_results.append(res)
                if not (res["exists"] and res["valid_lines"] and res["symbol_present"]):
                    all_refs_ok = False
        cleaned = dict(entry)
        cleaned["code_references"] = ref_dicts
        cleaned["reference_verification"] = verification_results
        cleaned["all_repo_references_verified"] = (
            all(r["exists"] and r["valid_lines"] and r["symbol_present"] for r in verification_results)
            if verify_files
            else None
        )
        verified_entries.append(cleaned)

    external_libs = _verify_external_library_specs() if verify_external_libs else {}
    return {
        "repo_root": str(root),
        "num_architectures": len(verified_entries),
        "all_repo_references_verified": all_refs_ok if verify_files else None,
        "rectangular_ready_as_implemented": [
            e["architecture_id"] for e in verified_entries if e["supports_rectangular_as_implemented"]
        ],
        "fixed_224_as_implemented": [
            e["architecture_id"] for e in verified_entries if not e["supports_rectangular_as_implemented"]
        ],
        "bucket_alignment_summary": {
            "stride_16_only": ["dinov3_vitb16", "standard_vit_b16 (if dynamic_img_size approved)", "siglip2 (if interpolated/NaFlex)"],
            "stride_32_required": ["convnextv2_base_fcmae (FCMAE)", "hiera_base_224 (4x8 mask-unit)"],
            "unconstrained_min_33_bn": ["resnet50_v1_5 (stride-32 recommended, side>=33 required for BN)"],
            "common_lcm_alignment_note": (
                "Alignment=32 satisfies ConvNeXt V2 FCMAE (32), DINOv3 (16|32), and ResNet-50 (>=33); "
                "however exact 50,176 px = 224x224 has only trivial 7x7 / 1x49 factorizations at stride 32, "
                "so stride-32 rectangular buckets require ~2-5% area tolerance (e.g., 192x256, 160x320, 128x384)."
            ),
        },
        "architectures": verified_entries,
        "external_library_verification": external_libs,
    }


def format_compatibility_markdown(matrix: dict[str, Any]) -> str:
    """Format the code-verified 6-architecture compatibility matrix as concise Markdown."""
    lines = [
        "# Six-Architecture Rectangular Bucketing Compatibility Matrix",
        "",
        "| Architecture | Model ID | Rect. (Current) | Rect. (Adapted) | Divisor | Min HxW | Pos. / Window | Pooling / Norm | Partial-Batch / FCMAE Notes |",
        "| --- | --- | --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for arch in matrix["architectures"]:
        cur = "YES" if arch["supports_rectangular_as_implemented"] else "NO (224x224)"
        adp = "YES" if arch["supports_rectangular_with_adaptation"] else "NO"
        lines.append(
            f"| {arch['display_name']} | `{arch['model_id']}` | {cur} | {adp} | "
            f"{arch['patch_or_stride_divisor']} | {arch['min_height']}x{arch['min_width']} | "
            f"{arch['positional_encoding'][:60]}... | {arch['pooling_and_classifier_head'][:55]}... | "
            f"{arch['batchnorm_and_partial_batches'][:60]}... |"
        )
    lines.append("")
    for arch in matrix["architectures"]:
        lines.append(f"## {arch['display_name']} (`{arch['model_id']}`)")
        lines.append(f"- **Current rectangular support**: `{arch['supports_rectangular_as_implemented']}` | **Adaptable**: `{arch['supports_rectangular_with_adaptation']}` ({arch['adaptation_status']})")
        lines.append(f"- **Divisor & Minimums**: divisor `{arch['patch_or_stride_divisor']}`, min `({arch['min_height']}, {arch['min_width']})`, cumulative stride `{arch['cnn_cumulative_stride']}`, min feature dims: {arch['min_feature_dims']}")
        lines.append(f"- **Positional & Interpolation**: {arch['positional_encoding']} | {arch['positional_interpolation']}")
        lines.append(f"- **RoPE / Window / Internal Padding**: {arch['rope_or_relative_pos']} | {arch['window_attention_constraints']} | {arch['internal_padding']}")
        lines.append(f"- **Complexity & Checkpoints**: {arch['token_complexity']} | {arch['checkpoint_compatibility']}")
        lines.append(f"- **Pooling & Head**: {arch['pooling_and_classifier_head']}")
        lines.append(f"- **BatchNorm & Partial Batches**: {arch['batchnorm_and_partial_batches']}")
        lines.append(f"- **FCMAE Rectangular Notes**: {arch['fcmae_rectangular_notes']}")
        lines.append("- **Verified Code References**:")
        for ref in arch["code_references"]:
            lines.append(f"  - `{ref['path']}:{ref['lines']}` (`{ref['symbol']}`): {ref['note']}")
        for ext in arch["external_references"]:
            lines.append(f"  - External: `{ext}`")
        lines.append("")
    return "\n".join(lines)
