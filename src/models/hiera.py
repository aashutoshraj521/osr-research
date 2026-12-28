"""Standard Hiera-Base (``hiera_base_224``) 2D image-classification wrapper."""

import timm
from timm.models.hiera import Reroll, Unroll
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.pos_embed import deterministic_bicubic_interpolate_2d

HIERA_MODEL_ID: str = "hiera_base_224"
HIERA_INPUT_SIZE: tuple[int, int, int] = (3, 224, 224)
HIERA_FEATURE_DIM: int = 768
HIERA_MASK_UNIT_PIXELS: int = 32


def validate_hiera_spatial_hw(height: int, width: int, *, min_units: int = 1) -> tuple[int, int]:
    """Validate stride-32 mask-unit-aligned spatial dimensions for Hiera-Base."""
    if min(height, width) < HIERA_MASK_UNIT_PIXELS or height % HIERA_MASK_UNIT_PIXELS or width % HIERA_MASK_UNIT_PIXELS:
        raise ValueError(
            f"Hiera-Base rectangular inputs must be positive multiples of {HIERA_MASK_UNIT_PIXELS}, got {(height, width)}"
        )
    units = (height // HIERA_MASK_UNIT_PIXELS) * (width // HIERA_MASK_UNIT_PIXELS)
    if units < min_units:
        raise ValueError(f"Hiera-Base input {(height, width)} yields {units} mask units (< {min_units})")
    return (height, width)


def interpolate_pos_embed_2d(pos_embed: torch.Tensor, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> torch.Tensor:
    """Bicubic 2D interpolation of [1, H*W, C] learned positional embeddings preserving exact identity when unchanged."""
    if src_hw == dst_hw:
        return pos_embed
    bsz, n_tok, dim = pos_embed.shape
    sh, sw = src_hw
    if n_tok != sh * sw:
        raise ValueError(f"pos_embed length {n_tok} does not match src_hw={src_hw}")
    grid = pos_embed.float().reshape(bsz, sh, sw, dim).permute(0, 3, 1, 2)
    resized = deterministic_bicubic_interpolate_2d(grid, dst_hw, antialias=False, align_corners=False)
    return resized.permute(0, 2, 3, 1).reshape(bsz, dst_hw[0] * dst_hw[1], dim).to(pos_embed.dtype)


def _get_rectangular_rolls(
    cache: dict[tuple[int, int], tuple[Unroll, Reroll, tuple[int, int]]],
    backbone: nn.Module,
    hw: tuple[int, int],
) -> tuple[Unroll, Reroll, tuple[int, int]]:
    if hw not in cache:
        schedule = [backbone.q_stride] * len(backbone.stage_ends[:-1])
        unroll = Unroll(hw, backbone.patch_stride, schedule)
        reroll = Reroll(hw, backbone.patch_stride, schedule, backbone.stage_ends, backbone.q_pool)
        mu_hw = (hw[0] // HIERA_MASK_UNIT_PIXELS, hw[1] // HIERA_MASK_UNIT_PIXELS)
        cache[hw] = (unroll, reroll, mu_hw)
    return cache[hw]


def hiera_rectangular_forward(
    backbone: nn.Module,
    x: torch.Tensor,
    *,
    cache: dict[tuple[int, int], tuple[Unroll, Reroll, tuple[int, int]]],
    mask: torch.Tensor | None = None,
    take_indices: list[int] | None = None,
    output_fmt: str = "NHWC",
    intermediates_only: bool = False,
):
    """Run ``timm`` Hiera-Base faithfully on any stride-32 ``(H, W)`` preserving exact state_dict shapes.

    - Delegates verbatim to ``timm`` when ``(H, W) == (224, 224)`` (bit-identical).
    - For rectangular ``(H, W)``, bicubic-interpolates ``pos_embed`` ``(56, 56) -> (H//4, W//4)``
      and uses zero-parameter cached ``Unroll``/``Reroll`` matching the input mask-unit grid.
    """
    h, w = int(x.shape[-2]), int(x.shape[-1])
    hw = validate_hiera_spatial_hw(h, w, min_units=2 if mask is not None else 1)
    if hw == tuple(HIERA_INPUT_SIZE[1:]):
        if intermediates_only:
            return backbone.forward_intermediates(
                x, mask=mask, indices=take_indices, output_fmt=output_fmt, intermediates_only=True
            )
        return backbone.forward_features(x, mask=mask)

    unroll, reroll, mu_hw = _get_rectangular_rolls(cache, backbone, hw)
    tok_hw = (h // backbone.patch_stride[0], w // backbone.patch_stride[1])
    src_tok_hw = tuple(backbone.tokens_spatial_shape)

    if mask is not None:
        expected_units = mu_hw[0] * mu_hw[1]
        if mask.ndim != 2 or mask.shape != (x.shape[0], expected_units) or mask.dtype != torch.bool:
            raise ValueError(f"Expected bool mask [{x.shape[0]}, {expected_units}] for {(h, w)}, got {tuple(mask.shape)}")
        patch_mask = mask.view(x.shape[0], 1, *mu_hw)
    else:
        patch_mask = None

    tokens = backbone.patch_embed(x, mask=patch_mask)
    pos = interpolate_pos_embed_2d(backbone.pos_embed, src_tok_hw, tok_hw)
    tokens = tokens + pos
    tokens = unroll(tokens)

    if mask is not None:
        tokens = tokens[mask[..., None].tile(1, backbone.mu_size, tokens.shape[2])].view(
            tokens.shape[0], -1, tokens.shape[-1]
        )

    if intermediates_only:
        indices = list(range(len(backbone.stage_ends))) if take_indices is None else list(take_indices)
        stage_blocks = [backbone.stage_ends[i] for i in indices]
        max_index = max(stage_blocks)
        intermediates = []
        for i, blk in enumerate(backbone.blocks[: max_index + 1]):
            tokens = blk(tokens)
            if i in stage_blocks:
                x_int = reroll(tokens, i, mask=mask)
                intermediates.append(x_int.permute(0, 3, 1, 2) if output_fmt == "NCHW" else x_int)
        return intermediates

    for blk in backbone.blocks:
        tokens = blk(tokens)
    return tokens


def validate_num_classes(num_classes: int) -> int:
    """Validate that ``num_classes`` is a positive integer (excluding booleans)."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int):
        raise ValueError(
            f"num_classes must be a positive int, got {type(num_classes).__name__}: {num_classes!r}"
        )
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    return num_classes


class HieraBase224Classifier(nn.Module):
    """Minimal ``nn.Module`` wrapper around ``timm`` ``hiera_base_224``.

    Default ``allow_rectangular=False`` preserves strict ``[B, 3, 224, 224]`` enforcement.
    Pass ``allow_rectangular=True`` for E2-E5 stride-32 bucketed inputs without altering
    parameter shapes or ``state_dict`` compatibility.
    """

    def __init__(self, num_classes: int, *, allow_rectangular: bool = False) -> None:
        super().__init__()
        validate_num_classes(num_classes)
        self.backbone: nn.Module = timm.create_model(
            HIERA_MODEL_ID,
            pretrained=False,
            num_classes=num_classes,
        )
        self.num_classes: int = num_classes
        self.num_features: int = int(self.backbone.num_features)
        self.model_id: str = HIERA_MODEL_ID
        self.input_size: tuple[int, int, int] = HIERA_INPUT_SIZE
        self.allow_rectangular: bool = bool(allow_rectangular)
        self._rect_cache: dict[tuple[int, int], tuple[Unroll, Reroll, tuple[int, int]]] = {}

    def _validate_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"Expected a torch.Tensor input, got {type(x).__name__}")
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D tensor [B, 3, 224, 224], got shape {tuple(x.shape)} (ndim={x.ndim})"
            )
        if x.shape[0] < 1:
            raise ValueError(f"Expected batch size >= 1, got shape {tuple(x.shape)}")
        if x.shape[1] != HIERA_INPUT_SIZE[0]:
            raise ValueError(
                f"Expected input shape [B, {HIERA_INPUT_SIZE[0]}, {HIERA_INPUT_SIZE[1]}, "
                f"{HIERA_INPUT_SIZE[2]}], got {tuple(x.shape)}"
            )
        if not self.allow_rectangular:
            if tuple(x.shape[1:]) != HIERA_INPUT_SIZE:
                raise ValueError(
                    f"Expected input shape [B, {HIERA_INPUT_SIZE[0]}, {HIERA_INPUT_SIZE[1]}, "
                    f"{HIERA_INPUT_SIZE[2]}], got {tuple(x.shape)}"
                )
        else:
            validate_hiera_spatial_hw(int(x.shape[2]), int(x.shape[3]), min_units=1)
        if not x.is_floating_point():
            raise ValueError(
                f"Expected a floating-point tensor input, got dtype={x.dtype}"
            )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return unpooled spatial token features (``[B, 49, 768]`` at ``224x224``)."""
        self._validate_input(x)
        if self.allow_rectangular:
            return hiera_rectangular_forward(self.backbone, x, cache=self._rect_cache)
        return self.backbone.forward_features(x)

    def forward_head(
        self, features: torch.Tensor, pre_logits: bool = False
    ) -> torch.Tensor:
        """Apply the upstream classifier head to spatial token features."""
        return self.backbone.forward_head(features, pre_logits=pre_logits)

    def forward_pooled_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return upstream pooled pre-classifier features of shape ``[B, 768]``."""
        features = self.forward_features(x)
        return self.forward_head(features, pre_logits=True)

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute raw logits ``[B, K]`` and pooled features ``[B, 768]`` in one pass."""
        features = self.forward_features(x)
        pooled = self.forward_head(features, pre_logits=True)
        logits = self.backbone.head.fc(pooled)
        return logits, pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw unnormalized classification logits of shape ``[B, K]``."""
        if self.allow_rectangular:
            logits, _ = self.forward_with_features(x)
            return logits
        self._validate_input(x)
        return self.backbone(x)


def build_hiera_base_224(num_classes: int, *, allow_rectangular: bool = False) -> HieraBase224Classifier:
    """Build a fresh ``HieraBase224Classifier`` with ``pretrained=False``."""
    validate_num_classes(num_classes)
    if allow_rectangular:
        return HieraBase224Classifier(num_classes=num_classes, allow_rectangular=True)
    return HieraBase224Classifier(num_classes=num_classes)
