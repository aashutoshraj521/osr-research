"""Fixed-grid SigLIP 2 image tower and known-class image-text classifier."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.pos_embed import deterministic_bicubic_interpolate_2d

SIGLIP2_MODEL_ID = "siglip2_base_patch16_224"


class Siglip2Classifier(nn.Module):
    def __init__(self, vision, text_embeddings, logit_scale, logit_bias, *, allow_rectangular=False):
        super().__init__()
        self.vision = vision.requires_grad_(True)
        self.num_features = vision.config.hidden_size
        self.input_size = vision.config.image_size
        self.patch_size = vision.config.patch_size
        self.allow_rectangular = bool(allow_rectangular)
        self.num_classes = len(text_embeddings)
        if (text_embeddings.ndim != 2 or text_embeddings.shape != (self.num_classes, self.num_features)
                or self.num_classes < 2 or not text_embeddings.isfinite().all()
                or not torch.allclose(text_embeddings.float().norm(dim=-1),
                                      text_embeddings.new_ones(self.num_classes, dtype=torch.float32),
                                      atol=1e-6, rtol=1e-6)):
            raise ValueError("Expected unit text embeddings in contiguous known-class order")
        self.register_buffer("text_embeddings", text_embeddings.detach().float().clone(), persistent=False)
        if any(value.numel() != 1 or not value.isfinite().all() for value in (logit_scale, logit_bias)):
            raise ValueError("Expected one finite shared logit scale parameter and bias")
        self.logit_scale = nn.Parameter(logit_scale.detach().float().clone())
        self.logit_bias = nn.Parameter(logit_bias.detach().float().clone())

    def forward_features(self, images):
        if images.ndim != 4 or not len(images) or not images.is_floating_point() or images.shape[1] != 3:
            raise ValueError(f"SigLIP 2 requires RGB tensors at fixed {self.input_size} x {self.input_size}")
        hw = tuple(images.shape[2:])
        if not self.allow_rectangular:
            if hw != (self.input_size, self.input_size):
                raise ValueError(f"SigLIP 2 requires RGB tensors at fixed {self.input_size} x {self.input_size}")
            return self.vision(pixel_values=images, interpolate_pos_encoding=False).pooler_output
        h, w = hw
        if min(h, w) < self.patch_size or h % self.patch_size or w % self.patch_size:
            raise ValueError(
                f"SigLIP 2 rectangular inputs must be positive multiples of {self.patch_size}, got {hw}"
            )
        interpolate = hw != (self.input_size, self.input_size)
        if not interpolate:
            return self.vision(pixel_values=images, interpolate_pos_encoding=False).pooler_output
        # Differentiable deterministic bicubic pos_embed interpolation (BUG-025 Option A / BUG-051).
        vm = self.vision.vision_model if hasattr(self.vision, "vision_model") else self.vision
        emb = vm.embeddings
        target_dtype = emb.patch_embedding.weight.dtype
        patch_embeds = emb.patch_embedding(images.to(dtype=target_dtype))
        hidden_states = patch_embeds.flatten(2).transpose(1, 2)
        num_positions = emb.position_embedding.weight.shape[0]
        src_side = int(math.isqrt(num_positions))
        dim = hidden_states.shape[-1]
        new_h, new_w = h // self.patch_size, w // self.patch_size
        pos_grid = emb.position_embedding.weight.unsqueeze(0).reshape(1, src_side, src_side, dim).permute(0, 3, 1, 2)
        patch_pos_embed = deterministic_bicubic_interpolate_2d(
            pos_grid, (new_h, new_w), antialias=False, align_corners=False,
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim).to(hidden_states.dtype)
        hidden_states = hidden_states + patch_pos_embed
        encoder_outputs = vm.encoder(inputs_embeds=hidden_states)
        last_hidden_state = vm.post_layernorm(encoder_outputs.last_hidden_state)
        return vm.head(last_hidden_state) if vm.use_head else last_hidden_state

    def matching(self, pooled):
        with torch.autocast(pooled.device.type, enabled=False):
            alignment = F.normalize(pooled.float(), dim=-1)
            cosine = alignment @ self.text_embeddings.float().T
            scale = self.logit_scale.float().exp()
            logits = cosine * scale + self.logit_bias.float()
        if not (torch.isfinite(scale) & (scale > 0)).all() or not logits.isfinite().all():
            raise FloatingPointError("SigLIP 2 similarity scale or logits are outside the finite FP32 range")
        return logits, cosine, alignment

    def forward_with_features(self, images):
        pooled = self.forward_features(images)
        return self.matching(pooled)[0], pooled.float()

    def forward(self, images):
        return self.forward_with_features(images)[0]


def build_siglip2(num_classes, *, vision, text_embeddings, logit_scale, logit_bias, allow_rectangular=False):
    if len(text_embeddings) != num_classes:
        raise ValueError("SigLIP 2 class count must match its ordered text cache")
    return Siglip2Classifier(
        vision, text_embeddings, logit_scale, logit_bias, allow_rectangular=allow_rectangular
    )


def class_aware_loss(logits, labels):
    """Return mean BCE and positive/negative means over their own pair counts."""
    if (logits.ndim != 2 or not len(logits) or logits.shape[1] < 2
            or labels.dtype != torch.long or labels.shape != (len(logits),)
            or ((labels < 0) | (labels >= logits.shape[1])).any()):
        raise ValueError("Require one integer known-class index per image")
    targets = F.one_hot(labels, num_classes=logits.shape[1]).bool()
    terms = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    # Report each term using its own denominator and keep training at the B*K mean.
    with torch.no_grad():
        positive = terms.gather(1, labels[:, None]).mean()
        negative = terms.masked_fill(targets, 0).sum() / (terms.numel() - len(labels))
    return terms.mean(), positive, negative
