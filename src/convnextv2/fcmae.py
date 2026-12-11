"""Dense masked FCMAE using timm ConvNeXt V2 encoder parameters."""

import torch
from timm.layers import trunc_normal_
from timm.models.convnext import ConvNeXtBlock
from torch import nn

PATCH_SIZE = 32
PIXELS_PER_PATCH = PATCH_SIZE ** 2 * 3


def patch_grid(height, width):
    if min(height, width) < PATCH_SIZE or height % PATCH_SIZE or width % PATCH_SIZE:
        raise ValueError("FCMAE height and width must be positive multiples of 32")
    return height // PATCH_SIZE, width // PATCH_SIZE


def patchify(images):
    """Channel-last pixels within each patch, in row-major patch order."""
    batch, channels, height, width = images.shape
    gh, gw = patch_grid(height, width)
    p = PATCH_SIZE
    return (images.reshape(batch, channels, gh, p, gw, p)
            .permute(0, 2, 4, 3, 5, 1).reshape(batch, gh * gw, p * p * channels))


def unpatchify(patches, grid):
    batch, length, values = patches.shape
    gh, gw = grid
    p = PATCH_SIZE
    if min(gh, gw) < 1 or length != gh * gw or values % (p * p):
        raise ValueError("Patch shape does not match the supplied grid")
    channels = values // (p * p)
    return (patches.reshape(batch, gh, gw, p, p, channels)
            .permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, gh * p, gw * p))


def random_mask(eligible, ratio, *, generator=None):
    """Rank independent normal noise. False entries in eligible are padding."""
    if eligible.ndim != 3 or eligible.dtype != torch.bool or not 0 < ratio < 1:
        raise ValueError("Expected a boolean patch grid and a masking ratio in (0, 1)")
    flat = eligible.flatten(1)
    # Float64 reproduces Python's int(length * (1 - ratio)) convention.
    eligible_count = flat.sum(1, keepdim=True)
    keep = (eligible_count.double() * (1 - ratio)).long()
    keep = torch.where((eligible_count < flat.shape[1]) & (eligible_count > 1), keep.clamp_min(1), keep)
    noise = torch.randn(flat.shape, device=flat.device, generator=generator)
    ranks = noise.masked_fill(~flat, float("inf")).argsort(dim=1).argsort(dim=1)
    return (ranks >= keep).reshape_as(eligible)


def spatial_mask(hidden, scale):
    return hidden[:, None].repeat_interleave(scale, dim=2).repeat_interleave(scale, dim=3)


def masked_block(block, x, hidden):
    shortcut = x.masked_fill(hidden, 0)
    x = block.conv_dw(shortcut).masked_fill(hidden, 0).permute(0, 2, 3, 1)
    mlp = block.mlp
    x = mlp.drop1(mlp.act(mlp.fc1(block.norm(x))))
    # Zero masked activations before GRN's spatial L2 reduction (including FC bias).
    hidden_nhwc = hidden.permute(0, 2, 3, 1)
    x = mlp.grn(x.masked_fill(hidden_nhwc, 0).float()).to(x.dtype)
    x = mlp.drop2(mlp.fc2(x)).permute(0, 3, 1, 2)
    return (shortcut + block.drop_path(x)).masked_fill(hidden, 0)


def masked_encode(encoder, images, hidden):
    if hidden.dtype != torch.bool or hidden.shape != (len(images), *patch_grid(*images.shape[-2:])):
        raise ValueError("Expected a boolean hidden patch grid aligned to the images")
    x = encoder.stem(images.masked_fill(spatial_mask(hidden, PATCH_SIZE), 0))
    for index, stage in enumerate(encoder.stages):
        # Each stride-2 window lies within a single stride-32 patch.
        x = stage.downsample(x)
        stage_mask = spatial_mask(hidden, 8 >> index)
        x = x.masked_fill(stage_mask, 0)
        for block in stage.blocks:
            x = masked_block(block, x, stage_mask)
    return x


def normalization_terms(target, selected):
    count = selected.sum(-1, keepdim=True)
    mean = target.masked_fill(~selected, 0).sum(-1, keepdim=True) / count.clamp_min(1)
    centered = (target - mean).masked_fill(~selected, 0)
    variance = centered.square().sum(-1, keepdim=True) / (count - 1).clamp_min(1)
    inv_std = (variance + 1e-6).rsqrt()
    return centered * inv_std, mean, inv_std


def patch_targets(images, valid, normalized, *, foreground=None, normalize_background=False):
    """Return FP32 targets, defined RGB elements and inverse-transform statistics."""
    target = patchify(images.float())
    valid = patchify(valid).repeat_interleave(3, dim=-1)
    if not normalized:
        return target, valid, None, None
    if foreground is None:
        values, mean, inv_std = normalization_terms(target, valid)
        return values, valid, mean, inv_std
    selected = patchify(foreground).repeat_interleave(3, dim=-1) & valid
    values, mean, inv_std = normalization_terms(target, selected)
    if not normalize_background:
        return values, selected, mean, inv_std
    bg, bg_mean, bg_inv_std = normalization_terms(target, valid & ~selected)
    return values + bg, valid, torch.where(selected, mean, bg_mean), torch.where(selected, inv_std, bg_inv_std)


def reconstruction_error(images, prediction, valid, normalized, *, foreground=None,
                         normalize_background=False, scored=None):
    targets, elements, mean, inv_std = patch_targets(
        images, valid, normalized, foreground=foreground, normalize_background=normalize_background,
    )
    used = elements if scored is None else elements & scored.repeat_interleave(3, dim=-1)
    squared = (prediction.float() - targets).masked_fill(~used, 0).square()
    return squared, elements, mean, inv_std


def reconstruction_loss_terms(images, prediction, hidden, valid, normalized):
    squared, elements, _, _ = reconstruction_error(images, prediction, valid, normalized)
    count = elements.sum(-1)
    scored = hidden.flatten(1) & (count > 0)
    patch_mse = squared.sum(-1) / count.clamp_min(1)
    return patch_mse.masked_fill(~scored, 0).sum(), scored.sum()


def masked_pixel_regions(hidden, valid, foreground):
    masked = patchify(valid) & hidden.flatten(1)[..., None]
    selected = patchify(foreground)
    return masked & selected, masked & ~selected


def weighted_reconstruction_terms(images, prediction, hidden, valid, foreground, normalized, *,
                                  background_weight, target_normalization):
    fg, bg = masked_pixel_regions(hidden, valid, foreground)
    include_background = background_weight > 0
    squared, _, _, _ = reconstruction_error(
        images, prediction, valid, normalized,
        foreground=foreground if target_normalization == "foreground" else None,
        normalize_background=include_background, scored=fg | bg if include_background else fg,
    )
    error = squared.unflatten(-1, (-1, 3)).mean(-1)
    numerator = error.masked_fill(~fg, 0).sum().double()
    denominator = fg.sum().double()
    if include_background:
        numerator = numerator + background_weight * error.masked_fill(~bg, 0).sum().double()
        denominator = denominator + background_weight * bg.sum().double()
    return numerator, denominator


class FCMAE(nn.Module):
    def __init__(self, encoder, *, mask_ratio=0.6, norm_pix_loss=True, decoder_dim=512):
        super().__init__()
        self.encoder = encoder
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self.projection = nn.Conv2d(encoder.feature_dim, decoder_dim, 1)
        self.mask_token = nn.Parameter(torch.empty(1, decoder_dim, 1, 1))
        self.decoder = ConvNeXtBlock(decoder_dim, use_grn=True, ls_init_value=None)
        self.prediction = nn.Conv2d(decoder_dim, PIXELS_PER_PATCH, 1)
        for part in (self.projection, self.decoder, self.prediction):
            for layer in part.modules():
                if isinstance(layer, (nn.Conv2d, nn.Linear)):
                    trunc_normal_(layer.weight, std=0.02)
                    nn.init.zeros_(layer.bias)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, images, *, hidden=None, valid=None, generator=None):
        if valid is None:
            valid = torch.ones_like(images[:, :1], dtype=torch.bool)
        if hidden is None:
            gh, gw = patch_grid(*images.shape[-2:])
            eligible = patchify(valid).any(-1).reshape(len(images), gh, gw)
            hidden = random_mask(eligible, self.mask_ratio, generator=generator)
        features = masked_encode(self.encoder, images, hidden)
        projected = self.projection(features)
        tokens = torch.where(hidden[:, None], self.mask_token.to(projected.dtype), projected)
        prediction = self.prediction(self.decoder(tokens)).flatten(2).transpose(1, 2)
        return prediction, hidden


def transfer_encoder(classifier, state):
    """Load the entire encoder and audit exact compatibility and copied values."""
    prefix = "encoder."
    weights = {name.removeprefix(prefix): value for name, value in state.items()
               if name.startswith(prefix)}
    target = classifier.encoder.state_dict()
    missing = sorted(target.keys() - weights.keys())
    unexpected = sorted(f"encoder.{key}" for key in weights.keys() - target.keys())
    incompatible = [key for key in target.keys() & weights.keys()
                    if target[key].shape != weights[key].shape or target[key].dtype != weights[key].dtype]
    discarded = sorted(key for key in state if not key.startswith(prefix))
    unexpected += [key for key in discarded if key != "mask_token"
                   and not key.startswith(("projection.", "decoder.", "prediction."))]
    if missing or unexpected or incompatible:
        raise ValueError(f"Transfer failed: missing={missing}, unexpected={unexpected}, "
                         f"incompatible={sorted(incompatible)}")
    classifier.encoder.load_state_dict(weights, strict=True)
    for key, tensor in classifier.encoder.state_dict().items():
        if not torch.equal(tensor, weights[key].to(tensor.device)):
            raise ValueError(f"Transferred encoder value differs: {key}")
    return {"transferred_tensors": len(weights), "missing": missing, "unexpected": unexpected,
            "discarded": discarded, "new_parameters": sorted(f"head.{k}" for k in classifier.head.state_dict())}
