"""Reproducible mask-unit selection, official patchification, and padding-aware MAE loss.

Mask convention matches official `facebookresearch/hiera` (`b12b842542ee5c757fcfec8c41f6b56fcbe89b65`):
- `keep_mask`: bool [B, 49], `True` = VISIBLE (kept), `False` = MASKED (removed/reconstructed).
- `len_keep = int(num_units * (1 - mask_ratio))` -> for 49 units and 0.60 ratio: 19 kept, 30 masked.
- `get_pixel_label_2d` ordering: `img.permute(0, 2, 3, 1).unfold(1, P, P).unfold(2, P, P).flatten(1, 2).flatten(2)`
  producing `[B, num_patches, C * P * P]` with CHW ordering inside each patch.
- External letterbox padding is excluded from target mean, target variance, and MSE loss using
  explicit runtime geometry validity masks (never inferred from black RGB values).
- Foreground masks are used STRICTLY for read-only diagnostics, never as loss weights.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from standard_vit.repro import seed


def generate_mask_unit_mask(
    *,
    num_units: int = 49,
    mask_ratio: float = 0.6,
    source_id: str,
    instance_id: str,
    run: str,
    epoch: int,
    stream: str = "mae_mask_unit",
) -> torch.Tensor:
    """Generate a single deterministic Boolean keep-mask [num_units] (True=keep, False=masked).

    Strictly independent of class label and foreground membership.
    """
    if type(num_units) is not int or num_units < 2:
        raise ValueError("num_units must be an integer >= 2")
    if type(mask_ratio) not in (int, float) or not math.isfinite(mask_ratio) or not 0.0 < mask_ratio < 1.0:
        raise ValueError(f"mask_ratio must lie in (0, 1), got {mask_ratio!r}")
    len_keep = int(num_units * (1.0 - float(mask_ratio)))
    if not 1 <= len_keep < num_units:
        raise ValueError(f"Invalid keep count {len_keep} for num_units={num_units}, mask_ratio={mask_ratio}")

    rng_seed = seed(
        "hiera_mae_mask",
        source=source_id,
        instance=instance_id,
        run=run,
        epoch=epoch,
        stream=stream,
    )
    gen = torch.Generator(device="cpu").manual_seed(rng_seed)
    noise = torch.rand(num_units, generator=gen)
    ids_shuffle = torch.argsort(noise, dim=0)
    ids_restore = torch.argsort(ids_shuffle, dim=0)
    mask = torch.zeros(num_units, dtype=torch.bool)
    mask[:len_keep] = True
    return torch.gather(mask, dim=0, index=ids_restore)


def patchify_mask_units_2d(tensor: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Patchify [B, C, H, W] -> [B, (H/P)*(W/P), C*P*P] matching official Hiera get_pixel_label_2d."""
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4-D [B, C, H, W] tensor, got shape {tuple(tensor.shape)}")
    _b, _c, h, w = tensor.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(f"Spatial dimensions {(h, w)} must be divisible by patch_size={patch_size}")
    return (
        tensor.permute(0, 2, 3, 1)
        .unfold(1, patch_size, patch_size)
        .unfold(2, patch_size, patch_size)
        .flatten(1, 2)
        .flatten(2)
    )


def compute_padding_aware_mae_loss(
    images: torch.Tensor,
    pred: torch.Tensor,
    pred_keep_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    pred_stride: int = 32,
    normalize_targets: bool = True,
    var_eps: float = 1e-6,
    fg_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute standard padding-aware MAE reconstruction loss in FP32.

    Args:
        images: [B, 3, H, W] normalized RGB input tensor.
        pred: [B, N, 3 * pred_stride^2] decoder reconstruction predictions.
        pred_keep_mask: [B, N] bool where True = VISIBLE, False = MASKED (reconstructed).
        valid_mask: [B, H, W] bool where True = valid image content, False = external letterbox padding.
        pred_stride: Spatial side length of each prediction patch (32 for q_pool=3, 16 for q_pool=2).
        normalize_targets: Per-patch normalized targets (official Hiera MAE default True).
        var_eps: Variance stabilizer added inside sqrt(var + var_eps).
        fg_mask: Optional [B, H, W] bool foreground mask for READ-ONLY diagnostics (never weights loss!).

    Returns:
        (loss_fp32_scalar, diagnostics_dict)
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected [B, 3, H, W] images, got {tuple(images.shape)}")
    bsz, ch, h, w = images.shape
    if valid_mask.shape != (bsz, h, w) or valid_mask.dtype != torch.bool:
        raise ValueError(f"Expected bool valid_mask [{bsz}, {h}, {w}], got {tuple(valid_mask.shape)} {valid_mask.dtype}")
    if fg_mask is not None and (fg_mask.shape != (bsz, h, w) or fg_mask.dtype != torch.bool):
        raise ValueError(f"Expected bool fg_mask [{bsz}, {h}, {w}], got {tuple(fg_mask.shape)} {fg_mask.dtype}")
    expected_n = (h // pred_stride) * (w // pred_stride)
    expected_dim = ch * pred_stride * pred_stride
    if pred.shape != (bsz, expected_n, expected_dim):
        raise ValueError(f"Expected pred [{bsz}, {expected_n}, {expected_dim}], got {tuple(pred.shape)}")
    if pred_keep_mask.shape != (bsz, expected_n) or pred_keep_mask.dtype != torch.bool:
        raise ValueError(f"Expected bool pred_keep_mask [{bsz}, {expected_n}]")

    hidden_mask = ~pred_keep_mask  # True = masked / reconstructed
    if not hidden_mask.any():
        raise ValueError("MAE batch contains zero hidden mask units")

    device = images.device
    with torch.autocast(device_type=device.type, enabled=False):
        x_f = images.float()
        p_f = pred.float()
        if not torch.isfinite(x_f).all() or not torch.isfinite(p_f).all():
            raise FloatingPointError("Nonfinite images or MAE predictions encountered")

        targets_raw = patchify_mask_units_2d(x_f, pred_stride)  # [B, N, D]
        valid_3ch = valid_mask.unsqueeze(1).expand(bsz, ch, h, w).to(torch.float32)
        valid_patches = patchify_mask_units_2d(valid_3ch, pred_stride)  # [B, N, D] in {0.0, 1.0}

        # Select hidden units only.
        raw_h = targets_raw[hidden_mask]       # [M, D]
        val_h = valid_patches[hidden_mask]     # [M, D]
        pred_h = p_f[hidden_mask]              # [M, D]

        valid_scalar_counts = val_h.sum(dim=-1)  # [M]
        eligible = valid_scalar_counts > 0.0
        skipped_empty = int((~eligible).sum().item())
        if not eligible.any():
            raise ValueError("MAE batch has zero hidden mask units containing valid image content")

        raw_e = raw_h[eligible]        # [E, D]
        val_e = val_h[eligible]        # [E, D]
        pred_e = pred_h[eligible]      # [E, D]
        cnt_e = valid_scalar_counts[eligible].unsqueeze(-1)  # [E, 1]

        if normalize_targets:
            mean = (raw_e * val_e).sum(dim=-1, keepdim=True) / cnt_e
            centered = (raw_e - mean) * val_e
            denom_var = (cnt_e - 1.0).clamp_min(1.0)
            var = (centered ** 2).sum(dim=-1, keepdim=True) / denom_var
            zero_var_units = int((var.squeeze(-1) <= 1e-12).sum().item())
            targets_e = centered / torch.sqrt(var + float(var_eps))
        else:
            targets_e = raw_e * val_e
            zero_var_units = 0

        sq_err = ((pred_e - targets_e) ** 2) * val_e
        per_unit_mse = sq_err.sum(dim=-1) / cnt_e.squeeze(-1)
        loss = per_unit_mse.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite MAE reconstruction loss: {loss.item()}")

        with torch.no_grad():
            diagnostics: dict[str, Any] = {
                "loss": float(loss.item()),
                "eligible_hidden_units": int(eligible.sum().item()),
                "total_hidden_units": int(hidden_mask.sum().item()),
                "skipped_empty_padded_units": skipped_empty,
                "zero_variance_units": zero_var_units,
                "valid_pixel_fraction_in_masked": float((val_h.sum() / val_h.numel()).item()),
                "fg_only_mse": None,
                "bg_only_mse": None,
                "masked_fg_fraction": None,
                "bg_only_masked_units": None,
            }
            if fg_mask is not None:
                fg_3ch = (fg_mask & valid_mask).unsqueeze(1).expand(bsz, ch, h, w).to(torch.float32)
                fg_patches = patchify_mask_units_2d(fg_3ch, pred_stride)[hidden_mask][eligible]
                bg_patches = (val_e - fg_patches).clamp_min(0.0)
                fg_cnt = fg_patches.sum()
                bg_cnt = bg_patches.sum()
                diagnostics["masked_fg_fraction"] = float((fg_cnt / val_e.sum()).item())
                diagnostics["bg_only_masked_units"] = int((fg_patches.sum(dim=-1) == 0).sum().item())
                diagnostics["fg_only_mse"] = float((((pred_e - targets_e) ** 2) * fg_patches).sum().item() / fg_cnt.item()) if fg_cnt.item() > 0 else None
                diagnostics["bg_only_mse"] = float((((pred_e - targets_e) ** 2) * bg_patches).sum().item() / bg_cnt.item()) if bg_cnt.item() > 0 else None

    return loss, diagnostics
