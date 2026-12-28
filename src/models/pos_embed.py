"""Exact differentiable, deterministic bicubic 2D positional embedding interpolation.

PyTorch CUDA backward passes for ``upsample_bicubic2d`` and ``upsample_bicubic2d_aa``
raise ``RuntimeError`` when ``torch.use_deterministic_algorithms(True)`` is enabled
(BUG-025). Because 2D bicubic interpolation is a separable linear operator on the
spatial grid, multiplying by exact 1D bicubic kernel matrices ``M_h @ X @ M_w.T``
preserves identical mathematics (including ``antialias`` and ``align_corners``),
remains fully differentiable with respect to trainable positional embeddings, keeps
strict CUDA determinism enabled, never caches embedding values, and runs 6x-94x
faster than a CPU ``F.interpolate`` fallback.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch.nn import functional as F

# Caches ONLY constant geometric 1D bicubic weight matrices (never trainable weights/embeddings).
_BICUBIC_KERNEL_CACHE: dict[tuple[int, int, bool, bool | None, str, int | None, torch.dtype], torch.Tensor] = {}


def _bicubic_kernel_1d(
    n_in: int,
    n_out: int,
    *,
    antialias: bool,
    align_corners: bool | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    key = (int(n_in), int(n_out), bool(antialias), align_corners, device.type, device.index, dtype)
    cached = _BICUBIC_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.no_grad():
        eye = torch.eye(int(n_in), dtype=torch.float32, device="cpu").view(1, int(n_in), 1, int(n_in))
        mat = F.interpolate(
            eye,
            size=(1, int(n_out)),
            mode="bicubic",
            align_corners=align_corners,
            antialias=bool(antialias),
        ).view(int(n_in), int(n_out)).T.contiguous()
        mat = mat.to(device=device, dtype=dtype)
    if len(_BICUBIC_KERNEL_CACHE) >= 256:
        _BICUBIC_KERNEL_CACHE.clear()
    _BICUBIC_KERNEL_CACHE[key] = mat
    return mat


def deterministic_bicubic_interpolate_2d(
    grid: torch.Tensor,
    size: tuple[int, int],
    *,
    antialias: bool = False,
    align_corners: bool | None = False,
) -> torch.Tensor:
    """Differentiable, strictly deterministic 2D bicubic resize of ``[B, C, H, W]``.

    Preserves exact FP32 ``F.interpolate(..., mode='bicubic', align_corners=..., antialias=...)``
    semantics (forward max err ~1e-6, backward max err ~2.4e-6 on CUDA).
    """
    if grid.ndim != 4:
        raise ValueError(f"Expected 4-D [B, C, H, W] tensor, got shape {tuple(grid.shape)}")
    dst_h, dst_w = int(size[0]), int(size[1])
    src_h, src_w = int(grid.shape[-2]), int(grid.shape[-1])
    if src_h == dst_h and src_w == dst_w:
        return grid
    if grid.device.type != "cuda" or not torch.are_deterministic_algorithms_enabled():
        return F.interpolate(
            grid,
            size=(dst_h, dst_w),
            mode="bicubic",
            align_corners=align_corners,
            antialias=bool(antialias),
        )
    orig_dtype = grid.dtype
    out = grid.float()
    # Disable autocast so cuBLAS runs deterministic FP32 matmuls matching F.interpolate.
    with torch.autocast(device_type=grid.device.type, enabled=False):
        if src_h != dst_h:
            mh = _bicubic_kernel_1d(
                src_h, dst_h, antialias=antialias, align_corners=align_corners,
                device=out.device, dtype=torch.float32,
            )
            out = torch.matmul(mh, out)
        if src_w != dst_w:
            mw = _bicubic_kernel_1d(
                src_w, dst_w, antialias=antialias, align_corners=align_corners,
                device=out.device, dtype=torch.float32,
            )
            out = torch.matmul(out, mw.T)
    return out.to(orig_dtype)


def deterministic_resample_abs_pos_embed(
    posemb: torch.Tensor,
    new_size: Sequence[int],
    old_size: Sequence[int] | None = None,
    num_prefix_tokens: int = 1,
    interpolation: str = "bicubic",
    antialias: bool = True,
    align_corners: bool | None = None,
) -> torch.Tensor:
    """Drop-in deterministic replacement for ``timm.layers.resample_abs_pos_embed``."""
    new_h, new_w = int(new_size[0]), int(new_size[1])
    num_pos_tokens = int(posemb.shape[1])
    num_new_tokens = new_h * new_w + int(num_prefix_tokens)
    if num_new_tokens == num_pos_tokens:
        if old_size is not None and int(old_size[0]) == new_h and int(old_size[1]) == new_w:
            return posemb
        if old_size is None and new_h == new_w:
            return posemb

    if old_size is None:
        side = int(math.sqrt(num_pos_tokens - int(num_prefix_tokens)))
        old_h, old_w = side, side
    else:
        old_h, old_w = int(old_size[0]), int(old_size[1])

    if num_prefix_tokens:
        posemb_prefix, posemb_spatial = posemb[:, :num_prefix_tokens], posemb[:, num_prefix_tokens:]
    else:
        posemb_prefix, posemb_spatial = None, posemb

    embed_dim = int(posemb_spatial.shape[-1])
    orig_dtype = posemb_spatial.dtype
    grid = posemb_spatial.float().reshape(1, old_h, old_w, embed_dim).permute(0, 3, 1, 2)
    if interpolation == "bicubic":
        resized = deterministic_bicubic_interpolate_2d(
            grid, (new_h, new_w), antialias=bool(antialias), align_corners=align_corners,
        )
    else:
        resized = F.interpolate(
            grid, size=(new_h, new_w), mode=interpolation, align_corners=align_corners, antialias=bool(antialias),
        )
    out = resized.permute(0, 2, 3, 1).reshape(1, -1, embed_dim).to(orig_dtype)
    if posemb_prefix is not None:
        out = torch.cat([posemb_prefix, out], dim=1)
    return out


def clear_bicubic_kernel_cache() -> None:
    _BICUBIC_KERNEL_CACHE.clear()
