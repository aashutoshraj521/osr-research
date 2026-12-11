"""Scratch DINOv3 ViT backbones using the fast ImageNet recipe's token layout."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .hiera import validate_num_classes


DINOV3_VARIANTS = {"dinov3_vitb16": (768, 12, 12), "dinov3_vits16": (384, 12, 6)}
PATCH_SIZE = 16


@dataclass
class DinoFeatures:
    global_embedding: Tensor
    patch_embeddings: Tensor
    grid: tuple[int, int]
    storage_tokens: Tensor


class AxialRotary(nn.Module):
    """Patch-center coordinates, normalized separately on the two spatial axes."""

    def __init__(self, head_dim: int, base: float = 100.0):
        super().__init__()
        if head_dim % 4:
            raise ValueError("Axial RoPE needs a head dimension divisible by four")
        self.register_buffer("periods", base ** (torch.arange(head_dim // 4) / (head_dim // 4)))

    def forward(self, height: int, width: int) -> tuple[Tensor, Tensor]:
        y_axis = (torch.arange(height, device=self.periods.device) + 0.5) * (2 / height) - 1
        x_axis = (torch.arange(width, device=self.periods.device) + 0.5) * (2 / width) - 1
        coordinates = torch.stack(torch.meshgrid(y_axis, x_axis, indexing="ij"), -1)
        phases = (2 * math.pi * coordinates.reshape(-1, 2, 1)) / self.periods
        phases = phases.flatten(1).repeat(1, 2)
        return phases.sin(), phases.cos()


def rotate_patches(x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
    sin, cos = rope
    prefix = x.size(-2) - sin.size(0)
    patches = x[..., prefix:, :].float()
    first, second = patches.chunk(2, dim=-1)
    rotated = patches * cos + torch.cat((-second, first), dim=-1) * sin
    return torch.cat((x[..., :prefix, :], rotated.to(x.dtype)), dim=-2)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, backend: str):
        super().__init__()
        self.heads = heads
        self.backend = backend
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        batch, tokens, dim = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate_patches(q, rope), rotate_patches(k, rope)
        if self.backend == "sdpa":
            result = F.scaled_dot_product_attention(q, k, v)
        else:
            with torch.autocast(x.device.type, enabled=False):
                scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(q.size(-1))
                result = (scores.softmax(dim=-1) @ v.float()).to(v.dtype)
        return self.proj(result.transpose(1, 2).reshape(batch, tokens, dim))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, layerscale, drop_path, backend):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, backend)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.attn_gamma = nn.Parameter(torch.full((dim,), layerscale))
        self.mlp_gamma = nn.Parameter(torch.full((dim,), layerscale))
        self.drop_path = drop_path

    def residual(self, x, branch):
        if self.training and self.drop_path:
            batch = len(x)
            count = max(int(batch * (1 - self.drop_path)), 1)
            indices = torch.randperm(batch, device=x.device)[:count]
            return x.index_add(0, indices, branch(x.index_select(0, indices)).to(x.dtype), alpha=batch / count)
        return x + branch(x)

    def forward(self, x, rope):
        x = self.residual(x, lambda value: self.attn(self.norm1(value), rope) * self.attn_gamma)
        return self.residual(x, lambda value: self.mlp(self.norm2(value)) * self.mlp_gamma)


class DinoVisionTransformer(nn.Module):
    """Normalized class, row-major patch, and storage features for patch-aligned RGB."""

    def __init__(self, dim, depth, heads, *, storage_tokens=0, mlp_ratio=4.0,
                 layerscale=1e-5, drop_path=0.3, activation_checkpointing=False, attention="sdpa"):
        super().__init__()
        if (min(dim, depth, heads) < 1 or dim % heads or storage_tokens < 0 or not 0 <= drop_path < 1
                or mlp_ratio <= 0 or layerscale <= 0 or attention not in {"sdpa", "standard"}):
            raise ValueError("Invalid DINOv3 architecture")
        self.num_features = dim
        self.patch_size = PATCH_SIZE
        self.activation_checkpointing = activation_checkpointing
        self.patch_embed = nn.Conv2d(3, dim, PATCH_SIZE, stride=PATCH_SIZE)
        self.cls_token = nn.Parameter(torch.empty(1, 1, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.storage_tokens = nn.Parameter(torch.empty(1, storage_tokens, dim)) if storage_tokens else None
        self.rope = AxialRotary(dim // heads)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio, layerscale, drop_path, attention)
                                   for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        nn.init.normal_(self.cls_token, std=0.02)
        if self.storage_tokens is not None:
            nn.init.normal_(self.storage_tokens, std=0.02)
        self.apply(init_linear)

    def forward_features(self, images: Tensor, masks: Tensor | None = None) -> DinoFeatures:
        if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point() or not len(images):
            raise ValueError("Expected a nonempty floating-point [B, 3, H, W] batch")
        height, width = images.shape[-2:]
        if min(height, width) < PATCH_SIZE or height % PATCH_SIZE or width % PATCH_SIZE:
            raise ValueError("Both image dimensions must be positive multiples of 16")
        grid = height // PATCH_SIZE, width // PATCH_SIZE
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        if masks is not None:
            if masks.dtype != torch.bool or masks.shape != tokens.shape[:2]:
                raise ValueError("Masks must be Boolean and match [B, H/16 * W/16]")
            tokens = torch.where(masks.unsqueeze(-1), self.mask_token.to(tokens.dtype), tokens)
        prefix = [self.cls_token.expand(len(images), -1, -1)]
        if self.storage_tokens is not None:
            prefix.append(self.storage_tokens.expand(len(images), -1, -1))
        x = torch.cat((*prefix, tokens), dim=1)
        rope = self.rope(*grid)
        for block in self.blocks:
            if self.training and self.activation_checkpointing:
                x = checkpoint(block, x, rope, use_reentrant=False)
            else:
                x = block(x, rope)
        x = self.norm(x)
        first_patch = x.size(1) - grid[0] * grid[1]
        return DinoFeatures(x[:, 0], x[:, first_patch:], grid, x[:, 1:first_patch])

    def forward(self, images: Tensor) -> Tensor:
        return self.forward_features(images).global_embedding


def init_linear(module):
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def build_dinov3(model_id: str = "dinov3_vitb16", **options) -> DinoVisionTransformer:
    """Build a confirmed scratch variant. This factory has no weight-loading path."""
    if model_id not in DINOV3_VARIANTS:
        raise ValueError(f"Unknown DINOv3 model: {model_id}")
    return DinoVisionTransformer(*DINOV3_VARIANTS[model_id], **options)


class DinoLinearClassifier(nn.Module):
    """One K-way linear head over a permanently frozen teacher backbone."""

    def __init__(self, backbone: DinoVisionTransformer, num_classes: int):
        super().__init__()
        validate_num_classes(num_classes)
        self.backbone = backbone.requires_grad_(False).eval()
        self.num_classes = num_classes
        self.num_features = backbone.num_features
        self.head = nn.Linear(self.num_features, num_classes)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward_pooled_features(self, images: Tensor) -> Tensor:
        # Frozen weights retain the input gradient needed for attribution.
        return self.backbone(images)

    def forward_with_features(self, images: Tensor) -> tuple[Tensor, Tensor]:
        features = self.forward_pooled_features(images)
        return self.head(features), features

    def forward(self, images: Tensor) -> Tensor:
        return self.forward_with_features(images)[0]
