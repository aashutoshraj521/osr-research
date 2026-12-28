"""Single-process DINO, iBOT, KoLeo, and subsequent-stage Gram anchoring."""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.dinov3 import init_linear


class ProjectionHead(nn.Module):
    def __init__(self, dim, *, hidden, bottleneck, prototypes, layers):
        super().__init__()
        widths = [dim] + [hidden] * (layers - 1) + [bottleneck]
        modules = []
        for index, (left, right) in enumerate(zip(widths, widths[1:])):
            if index:
                modules.append(nn.GELU())
            modules.append(nn.Linear(left, right))
        self.mlp = nn.Sequential(*modules)
        self.last_layer = nn.Linear(bottleneck, prototypes, bias=False)
        self.apply(init_linear)

    def forward(self, features):
        bottleneck = self.mlp(features)
        epsilon = 1e-6 if bottleneck.dtype == torch.float16 else 1e-12
        return self.last_layer(F.normalize(bottleneck.float(), dim=-1, eps=epsilon).to(bottleneck.dtype))


@torch.no_grad()
def sinkhorn(logits, temperature, iterations=3):
    """Balance prototype mass and sample mass in log space, in FP32."""
    if len(logits) == 0:
        return logits.float()
    log_q = logits.float() / temperature
    log_q = log_q - log_q.amax()
    samples, prototypes = log_q.shape
    for _ in range(iterations):
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True) - math.log(prototypes)
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True) - math.log(samples)
    return (log_q + math.log(samples)).exp()


def dino_loss(student_global, student_local, teacher, temperature, *, ignore_diagonal=True):
    """Mean cross-entropy over all eligible views of each corresponding sample."""
    n_global, batch, _ = student_global.shape
    student = torch.cat((student_global, student_local))
    log_probs = F.log_softmax(student.float() / temperature, dim=-1)
    pair_losses = -(log_probs.flatten(1) @ teacher.flatten(1).T) / batch
    if ignore_diagonal:
        keep = torch.ones_like(pair_losses, dtype=torch.bool)
        keep[:n_global].fill_diagonal_(False)
        return (pair_losses * keep).sum() / (pair_losses.numel() - n_global)
    return pair_losses.mean()


def ibot_loss(student_masked, teacher_masked, masks, temperature):
    counts = masks.sum(-1).clamp_min(1)
    weights = counts.float().reciprocal().unsqueeze(-1).expand_as(masks)[masks]
    nll = -(teacher_masked * F.log_softmax(student_masked.float() / temperature, dim=-1)).sum(-1)
    return (nll * weights).sum() / len(masks)


def koleo_loss(features, eps=1e-8):
    """Log nearest-neighbor distances, summed over global views as in upstream."""
    if features.shape[1] < 2:
        raise ValueError("KoLeo requires a physical batch of at least two images")
    unit = F.normalize(features.float(), dim=-1, eps=eps)
    with torch.no_grad():
        similarities = unit @ unit.transpose(-2, -1)
        similarities.diagonal(dim1=-2, dim2=-1).fill_(-torch.inf)
        nearest = similarities.argmax(-1).unsqueeze(-1).expand_as(unit)
    distance = F.pairwise_distance(unit.flatten(0, 1), unit.gather(1, nearest).flatten(0, 1), eps=eps)
    return -torch.log(distance + eps).reshape(features.shape[:2]).mean(1).sum()


def gram_loss(student, anchor, masks, *, tokens, image_level):
    """Normalized patch similarity MSE with the recipe's signed similarities."""
    if tokens != "all":
        selection = masks if tokens == "masked" else ~masks
        student, anchor = student[selection], anchor[selection]
    elif not image_level:
        student, anchor = student.flatten(0, 1), anchor.flatten(0, 1)
    if student.numel() == 0:
        return student.float().sum()
    student, anchor = F.normalize(student.float(), dim=-1), F.normalize(anchor.float(), dim=-1)
    return F.mse_loss(student @ student.transpose(-2, -1), anchor @ anchor.transpose(-2, -1))


class DinoSSL(nn.Module):
    def __init__(self, backbone, dino_head, ibot_head, loss, gram=None):
        super().__init__()
        self.student = nn.ModuleDict({
            "backbone": backbone,
            "dino_head": ProjectionHead(backbone.num_features, **dino_head),
            "ibot_head": ProjectionHead(backbone.num_features, **ibot_head),
        })
        self.teacher = deepcopy(self.student).requires_grad_(False).eval()
        self.anchor = deepcopy(backbone).requires_grad_(False).eval() if gram is not None else None
        self.loss = loss
        self.gram = gram

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        if self.anchor is not None:
            self.anchor.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum):
        for student, teacher in zip(self.student.parameters(), self.teacher.parameters(), strict=True):
            teacher.lerp_(student, 1 - momentum)

    @torch.no_grad()
    def refresh_anchor(self):
        self.anchor.load_state_dict(self.teacher["backbone"].state_dict())

    def forward(self, global_views, local_views, masks, teacher_temp, *, anchor_views=None):
        views, batch = global_views.shape[:2]
        images = global_views.flatten(0, 1)
        temp = self.loss["student_temperature"]
        with torch.no_grad():
            teacher = self.teacher["backbone"].forward_features(images)
            global_logits = self.teacher["dino_head"](teacher.global_embedding)
            patch_logits = self.teacher["ibot_head"](teacher.patch_embeddings[masks])
            target_global = sinkhorn(global_logits, teacher_temp).reshape(views, batch, -1)
            target_patch = sinkhorn(patch_logits, teacher_temp)
        student = self.student["backbone"].forward_features(images, masks)
        global_features = student.global_embedding.unflatten(0, (views, batch))
        if len(local_views):
            local_features = self.student["backbone"](local_views.flatten(0, 1))
            local_features = local_features.unflatten(0, (len(local_views), batch))
        else:
            local_features = global_features[:0]
        class_logits = self.student["dino_head"](torch.cat((global_features, local_features)))
        masked_logits = self.student["ibot_head"](student.patch_embeddings[masks])
        with torch.autocast(images.device.type, enabled=False):
            dino = dino_loss(class_logits[:views], class_logits[views:], target_global, temp,
                             ignore_diagonal=self.loss["ignore_global_diagonal"])
            ibot = ibot_loss(masked_logits, target_patch, masks, temp)
            koleo = (koleo_loss(global_features) if self.loss["koleo_weight"]
                     else global_features.float().new_zeros(()))
            total = self.loss["dino_weight"] * dino + self.loss["ibot_weight"] * ibot + self.loss["koleo_weight"] * koleo
        results = {"dino": dino, "ibot": ibot, "koleo": koleo}
        if self.anchor is not None:
            if anchor_views is None:
                raise ValueError("Gram training requires aligned anchor views")
            with torch.no_grad():
                anchor = self.anchor.forward_features(anchor_views.flatten(0, 1))
            with torch.autocast(images.device.type, enabled=False):
                anchor_patches = anchor.patch_embeddings.float()
                if anchor.grid != student.grid:
                    from models.pos_embed import deterministic_bicubic_interpolate_2d

                    spatial = anchor_patches.transpose(1, 2).unflatten(-1, anchor.grid)
                    spatial = deterministic_bicubic_interpolate_2d(spatial, student.grid, align_corners=False, antialias=False)
                    anchor_patches = spatial.flatten(2).transpose(1, 2)
                gram = gram_loss(student.patch_embeddings, anchor_patches, masks,
                                 tokens=self.gram["tokens"], image_level=self.gram["image_level"])
                total = total + self.gram["weight"] * gram
            results["gram"] = gram
        return {"total": total, **results}
