"""Sparse hierarchical Hiera-Base MAE model aligned with official `facebookresearch/hiera`.

Official reference: https://github.com/facebookresearch/hiera (commit b12b842542ee5c757fcfec8c41f6b56fcbe89b65)
License: Apache 2.0 (source code). Zero pretrained weights downloaded or loaded.

Adaptation note:
- Official `mae_hiera_base_224` uses `q_pool=2` (pred_stride=16, 768 scalars/patch, skips stage 3).
- Pinned `timm==1.0.31` `hiera_base_224` classifier uses `q_pool=3` (stage grids 56², 28², 14², 7²).
- Default `q_pool=3` here generalizes the EXACT official `multi_scale_fusion_heads` formula across
  all 4 stages (`8×8`, `4×4`, `2×2`, `1×1` -> `768`) and predicts `32×32×3 = 3,072` normalized RGB
  scalars per mask unit, giving 1:1 encoder transfer into `HieraBase224Classifier` with zero pooling
  mismatch. `q_pool=2` is also supported if requested.
"""

from __future__ import annotations

from functools import partial
import hashlib
import math
from pathlib import Path
import re

import timm
from timm.models.hiera import HieraBlock, undo_windowing
import torch
from torch import nn

from models.hiera import (
    HieraBase224Classifier,
    build_hiera_base_224,
    hiera_rectangular_forward,
    interpolate_pos_embed_2d,
    validate_hiera_spatial_hw,
)
from standard_vit.config import HIERA_MODEL
from standard_vit.repro import atomic_write, digest, exclusive_writer, seed


def apply_fusion_head(head: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Apply a stage fusion conv to masked tokens [B, #MUs, My, Mx, C] -> [B, #MUs, My', Mx', C']."""
    if isinstance(head, nn.Identity):
        return x
    bsz, num_mus = x.shape[0], x.shape[1]
    permute_in = [0] + [len(x.shape) - 2] + list(range(1, len(x.shape) - 2))
    x = head(x.reshape(bsz * num_mus, *x.shape[2:]).permute(permute_in))
    permute_out = [0] + list(range(2, len(x.shape))) + [1]
    x = x.permute(permute_out).reshape(bsz, num_mus, *x.shape[2:], x.shape[1])
    return x


class HieraSparseMAE(nn.Module):
    """Sparse hierarchical Masked Autoencoder using the pinned `timm==1.0.31` Hiera-Base backbone."""

    def __init__(
        self,
        *,
        q_pool: int = 3,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 8,
        decoder_num_heads: int = 16,
        decoder_mlp_ratio: float = 4.0,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        if q_pool not in (2, 3):
            raise ValueError("HieraSparseMAE supports q_pool=3 (timm hiera_base_224) or q_pool=2 (official MAE)")
        self.q_pool = q_pool
        self.decoder_embed_dim = decoder_embed_dim
        self.decoder_depth = decoder_depth
        self.decoder_num_heads = decoder_num_heads
        norm_layer = partial(nn.LayerNorm, eps=norm_eps)

        # Build exact standard Hiera-Base 224 backbone from pinned timm (random init, pretrained=False).
        self.encoder = timm.create_model(
            HIERA_MODEL,
            pretrained=False,
            num_classes=0,
            q_pool=q_pool,
        )
        # Drop classification head from MAE pretraining path.
        if hasattr(self.encoder, "head"):
            del self.encoder.head

        encoder_dim_out = self.encoder.blocks[-1].dim_out
        self.encoder_dim_out = int(encoder_dim_out)
        self.encoder_norm = norm_layer(encoder_dim_out)

        self.mask_unit_spatial_shape_final = [
            i // (s ** self.q_pool) for i, s in zip(self.encoder.mask_unit_size, self.encoder.q_stride)
        ]
        self.tokens_spatial_shape_final = [
            i // (s ** self.q_pool) for i, s in zip(self.encoder.tokens_spatial_shape, self.encoder.q_stride)
        ]

        # Official multi-scale fusion heads aligning each pooled stage to final mask-unit resolution.
        curr_mu_size = list(self.encoder.mask_unit_size)
        self.multi_scale_fusion_heads = nn.ModuleList()
        for stage_end_idx in self.encoder.stage_ends[: self.q_pool]:
            kernel = [i // s for i, s in zip(curr_mu_size, self.mask_unit_spatial_shape_final)]
            curr_mu_size = [i // s for i, s in zip(curr_mu_size, self.encoder.q_stride)]
            self.multi_scale_fusion_heads.append(
                nn.Conv2d(
                    self.encoder.blocks[stage_end_idx].dim_out,
                    encoder_dim_out,
                    kernel_size=kernel,
                    stride=kernel,
                )
            )
        self.multi_scale_fusion_heads.append(nn.Identity())

        # Official MAE decoder architecture (default: width=512, depth=8, heads=16, mlp_ratio=4.0).
        self.decoder_embed = nn.Linear(encoder_dim_out, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, math.prod(self.tokens_spatial_shape_final), decoder_embed_dim)
        )
        self.decoder_blocks = nn.ModuleList(
            [
                HieraBlock(
                    dim=decoder_embed_dim,
                    dim_out=decoder_embed_dim,
                    heads=decoder_num_heads,
                    norm_layer=norm_layer,
                    mlp_ratio=decoder_mlp_ratio,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.pred_stride = int(self.encoder.patch_stride[-1] * (self.encoder.q_stride[-1] ** self.q_pool))
        self.pred_dim = int((self.pred_stride ** 2) * self.encoder.in_chans)
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.pred_dim)
        self._rect_cache: dict = {}

        self.initialize_mae_weights()

    def initialize_mae_weights(self) -> None:
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        self.apply(self._mae_init_weights)
        w = self.encoder.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

    @staticmethod
    def _mae_init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_encoder(self, x: torch.Tensor, keep_mask: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run sparse hierarchical Hiera encoder on visible mask units only.

        Supports canonical ``[B, 3, 224, 224]`` verbatim and stride-32 rectangular buckets
        ``[B, 3, H, W]`` (``(H//32)*(W//32) >= 2``) via bicubic ``pos_embed`` interpolation
        and cached zero-parameter ``Unroll``/``Reroll`` without altering ``state_dict`` shapes.

        Args:
            x: [B, 3, H, W] RGB tensor (multiples of 32).
            keep_mask: [B, (H/32)*(W/32)] Boolean mask where True = VISIBLE, False = MASKED.

        Returns:
            (fused_latent [B, #MUs_vis, MUy_final, MUx_final, 768], stage_intermediates)
        """
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected [B, 3, H, W] input, got {tuple(x.shape)}")
        h, w = validate_hiera_spatial_hw(int(x.shape[2]), int(x.shape[3]), min_units=2)
        expected_units = (h // 32) * (w // 32)
        if keep_mask.ndim != 2 or keep_mask.shape != (x.shape[0], expected_units) or keep_mask.dtype != torch.bool:
            raise ValueError(
                f"Expected bool keep_mask [{x.shape[0]}, {expected_units}], got {tuple(keep_mask.shape)} {keep_mask.dtype}"
            )
        counts = keep_mask.sum(dim=1)
        if (counts != counts[0]).any() or counts[0].item() < 1:
            raise ValueError("Sparse Hiera encoder requires an equal positive number of visible mask units per sample")

        if (h, w) == (224, 224):
            all_interms = self.encoder.forward_intermediates(
                x,
                mask=keep_mask,
                output_fmt="NHWC",
                intermediates_only=True,
            )
        else:
            all_interms = hiera_rectangular_forward(
                self.encoder,
                x,
                cache=self._rect_cache,
                mask=keep_mask,
                output_fmt="NHWC",
                intermediates_only=True,
            )
        # Match official Hiera: stages up to q_pool plus final stage.
        selected = list(all_interms[: self.q_pool]) + [all_interms[-1]]

        fused = 0.0
        for head, interm_x in zip(self.multi_scale_fusion_heads, selected, strict=True):
            fused = fused + apply_fusion_head(head, interm_x)
        fused = self.encoder_norm(fused)
        return fused, selected

    def forward_decoder(
        self,
        latent: torch.Tensor,
        keep_mask: torch.Tensor,
        *,
        input_hw: tuple[int, int] = (224, 224),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Insert learned mask tokens, unwindow to spatial grid, decode, and predict patch pixels."""
        x = self.decoder_embed(latent)
        # latent shape: [B, #MUs_vis, *mu_final, D_dec]
        mu_final = list(x.shape[2:-1])
        x_dec = torch.zeros(*keep_mask.shape, *x.shape[2:], device=x.device, dtype=x.dtype)
        mask_tokens = self.mask_token.view((1,) * (len(keep_mask.shape) + len(mu_final)) + (-1,))
        exp_mask = keep_mask.reshape(*keep_mask.shape, *(1,) * len(x.shape[2:])).expand(-1, -1, *x.shape[2:])
        x_dec = x_dec.masked_scatter(exp_mask, x)
        x_dec = torch.where(exp_mask, x_dec, mask_tokens.to(x_dec.dtype))

        src_final_hw = tuple(self.tokens_spatial_shape_final)
        scale_div = int(self.encoder.patch_stride[-1] * (self.encoder.q_stride[-1] ** self.q_pool))
        dst_final_hw = (input_hw[0] // scale_div, input_hw[1] // scale_div)

        x = undo_windowing(x_dec, list(dst_final_hw), self.mask_unit_spatial_shape_final)
        pred_mask = undo_windowing(
            exp_mask[..., 0:1],
            list(dst_final_hw),
            self.mask_unit_spatial_shape_final,
        )

        x = x.reshape(x.shape[0], -1, x.shape[-1])
        pred_mask = pred_mask.reshape(x.shape[0], -1).bool()
        dec_pos = interpolate_pos_embed_2d(self.decoder_pos_embed, src_final_hw, dst_final_hw)
        x = x + dec_pos
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        pred = self.decoder_pred(x)
        return pred, pred_mask

    def forward(self, x: torch.Tensor, keep_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        latent, intermediates = self.forward_encoder(x, keep_mask)
        pred, pred_keep_mask = self.forward_decoder(latent, keep_mask, input_hw=(int(x.shape[2]), int(x.shape[3])))
        return {
            "pred": pred,
            "pred_keep_mask": pred_keep_mask,
            "latent": latent,
            "num_stages_used": torch.tensor(len(intermediates)),
        }

    def encoder_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()}

    def decoder_state_dict(self) -> dict[str, torch.Tensor]:
        keys = (
            "encoder_norm",
            "multi_scale_fusion_heads",
            "decoder_embed",
            "mask_token",
            "decoder_pos_embed",
            "decoder_blocks",
            "decoder_norm",
            "decoder_pred",
        )
        out = {}
        for k, v in self.state_dict().items():
            if k.split(".", 1)[0] in keys:
                out[k] = v.detach().cpu()
        return out


def build_hiera_mae(
    *,
    q_pool: int = 3,
    decoder_embed_dim: int = 512,
    decoder_depth: int = 8,
    decoder_num_heads: int = 16,
    decoder_mlp_ratio: float = 4.0,
) -> HieraSparseMAE:
    return HieraSparseMAE(
        q_pool=q_pool,
        decoder_embed_dim=decoder_embed_dim,
        decoder_depth=decoder_depth,
        decoder_num_heads=decoder_num_heads,
        decoder_mlp_ratio=decoder_mlp_ratio,
    )


def transfer_encoder_to_classifier(
    encoder_state: dict[str, torch.Tensor],
    num_classes: int,
    *,
    encoder_norm_state: dict[str, torch.Tensor] | None = None,
    transfer_encoder_norm: bool = True,
    head_seed: int | None = None,
    allow_rectangular: bool = False,
) -> tuple[HieraBase224Classifier, dict]:
    """Strictly transfer Stage 1 MAE encoder weights into `HieraBase224Classifier`.

    Discards all decoder/fusion/mask-token weights. Reports EVERY transferred,
    freshly initialized, missing, and unexpected key explicitly (zero silent skips).
    """
    if head_seed is not None:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(head_seed)
            classifier = build_hiera_base_224(num_classes, allow_rectangular=allow_rectangular)
    else:
        classifier = build_hiera_base_224(num_classes, allow_rectangular=allow_rectangular)

    target_state = classifier.backbone.state_dict()
    head_keys = {k for k in target_state if k.startswith("head.")}
    encoder_target_keys = set(target_state.keys()) - head_keys
    supplied_keys = set(encoder_state.keys())

    missing = sorted(encoder_target_keys - supplied_keys)
    unexpected = sorted(supplied_keys - encoder_target_keys)
    if missing or unexpected:
        raise ValueError(
            f"Incompatible Hiera encoder transfer keys (missing={missing[:5]}, unexpected={unexpected[:5]})"
        )

    merged = {k: v.clone() for k, v in target_state.items()}
    transferred_keys: list[str] = []
    for k in sorted(encoder_target_keys):
        src = encoder_state[k]
        dst = merged[k]
        if src.shape != dst.shape or src.dtype != dst.dtype:
            raise ValueError(f"Tensor mismatch during Hiera transfer for {k}: {src.shape}/{src.dtype} vs {dst.shape}/{dst.dtype}")
        merged[k] = src.clone()
        transferred_keys.append(k)

    norm_transferred = False
    if transfer_encoder_norm and encoder_norm_state is not None:
        for suffix in ("weight", "bias"):
            src_k = f"encoder_norm.{suffix}"
            dst_k = f"head.norm.{suffix}"
            if src_k in encoder_norm_state and dst_k in merged:
                if encoder_norm_state[src_k].shape != merged[dst_k].shape:
                    raise ValueError(f"encoder_norm shape mismatch for {suffix}")
                merged[dst_k] = encoder_norm_state[src_k].clone()
                transferred_keys.append(dst_k)
        norm_transferred = True

    classifier.backbone.load_state_dict(merged, strict=True)
    classifier.requires_grad_(True)
    report = {
        "transferred_tensor_count": len(transferred_keys),
        "encoder_norm_transferred_to_head_norm": norm_transferred,
        "freshly_initialized_keys": sorted(head_keys - ({"head.norm.weight", "head.norm.bias"} if norm_transferred else set())),
        "missing_encoder_keys": missing,
        "unexpected_encoder_keys": unexpected,
        "num_classes": num_classes,
    }
    return classifier, report


def state_dict_digest(state_dict: dict[str, torch.Tensor]) -> str:
    checksum = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        val = state_dict[name]
        checksum.update(name.encode("utf-8"))
        checksum.update(memoryview(val.detach().cpu().contiguous().numpy()).cast("B"))
    return checksum.hexdigest()


def stage1_seed(trial: int) -> int:
    return seed("hiera_mae_stage1_init", run=f"scratch:trial-{trial}", stream="mae_weights")


def stage2_head_seed(trial: int, num_classes: int) -> int:
    return seed("hiera_mae_stage2_head_init", run=f"scratch:trial-{trial}:k={num_classes}", stream="head_weights")


def create_initial_stage1(path: Path, trial: int, recipe: dict) -> tuple[dict, str]:
    path = Path(path)
    with exclusive_writer(path.with_suffix(path.suffix + ".lock")):
        if path.exists():
            raise FileExistsError(f"Stage 1 initial state already exists: {path}")
        s = stage1_seed(trial)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(s)
            model = build_hiera_mae(
                q_pool=recipe["q_pool"],
                decoder_embed_dim=recipe["decoder_embed_dim"],
                decoder_depth=recipe["decoder_depth"],
                decoder_num_heads=recipe["decoder_num_heads"],
                decoder_mlp_ratio=recipe["decoder_mlp_ratio"],
            )
        enc_state = model.encoder_state_dict()
        dec_state = model.decoder_state_dict()
        prov = {
            "schema": 1,
            "stage": "stage1_mae",
            "model": HIERA_MODEL,
            "trial": trial,
            "q_pool": recipe["q_pool"],
            "decoder_embed_dim": recipe["decoder_embed_dim"],
            "decoder_depth": recipe["decoder_depth"],
            "decoder_num_heads": recipe["decoder_num_heads"],
            "timm": timm.__version__,
            "torch": str(torch.__version__),
            "seed": s,
            "encoder_tensor_sha256": state_dict_digest(enc_state),
            "decoder_tensor_sha256": state_dict_digest(dec_state),
        }
        atomic_write(path, lambda stream: torch.save({"provenance": prov, "encoder": enc_state, "decoder": dec_state}, stream))
        return prov, digest(path)


def restore_initial_stage1(model: HieraSparseMAE, path: Path, sha256: str, trial: int) -> dict:
    if not re.fullmatch(r"[a-f0-9]{64}", sha256 or ""):
        raise ValueError("Stage 1 initial state requires a valid 64-hex SHA-256")
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("Stage 1 initial state SHA-256 mismatch")
        stream.seek(0)
        state = torch.load(stream, weights_only=True, map_location="cpu")
    prov = state["provenance"]
    if (
        prov.get("stage") != "stage1_mae"
        or prov.get("model") != HIERA_MODEL
        or prov.get("trial") != trial
        or prov.get("seed") != stage1_seed(trial)
        or prov.get("q_pool") != model.q_pool
        or prov.get("decoder_embed_dim") != model.decoder_embed_dim
        or prov.get("decoder_depth") != model.decoder_depth
        or prov.get("decoder_num_heads") != model.decoder_num_heads
    ):
        raise ValueError("Stage 1 initial state provenance mismatch")
    model.encoder.load_state_dict(state["encoder"], strict=True)
    # Load decoder parameters strictly.
    dec_keys = set(model.decoder_state_dict().keys())
    if set(state["decoder"].keys()) != dec_keys:
        raise ValueError("Stage 1 decoder initial keys differ")
    model.load_state_dict({**{f"encoder.{k}": v for k, v in state["encoder"].items()}, **state["decoder"]}, strict=True)
    if state_dict_digest(model.encoder.state_dict()) != prov["encoder_tensor_sha256"]:
        raise ValueError("Stage 1 encoder initial tensor digest mismatch")
    if state_dict_digest(model.decoder_state_dict()) != prov["decoder_tensor_sha256"]:
        raise ValueError("Stage 1 decoder initial tensor digest mismatch")
    return {**prov, "file_sha256": sha256}
