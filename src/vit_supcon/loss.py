"""Canonical two-view Supervised Contrastive Loss (Khosla et al., NeurIPS 2020).

All similarity and log-sum-exp reductions execute in FP32 regardless of autocast context.
Fails closed on invalid temperatures, nonfinite/unnormalized embeddings, invalid labels,
or degenerate batches lacking positive or negative support. Never substitutes cross-entropy.
"""

from __future__ import annotations

import math

import torch


def supcon_loss(
    embeddings_view1: torch.Tensor,
    embeddings_view2: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 0.1,
    norm_tolerance: float = 1e-3,
    require_negatives: bool = True,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Compute canonical two-view SupCon loss over 2B normalized contrastive embeddings.

    Args:
        embeddings_view1: L2-normalized [B, D] embeddings from augmented view 1.
        embeddings_view2: L2-normalized [B, D] embeddings from augmented view 2.
        labels: 1-D integer [B] ground-truth known-class labels (>= 0).
        temperature: Positive finite scalar temperature tau (reference: 0.1).
        norm_tolerance: Maximum allowed deviation from unit L2 norm in FP32.
        require_negatives: If True (default), fail closed when any anchor lacks negative support.

    Returns:
        (loss_scalar_fp32, diagnostics_dict)
    """
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"SupCon temperature must be strictly positive and finite, got {temperature!r}")

    if embeddings_view1.ndim != 2 or embeddings_view2.ndim != 2:
        raise ValueError("SupCon expects 2-D [B, D] embedding tensors for both views")
    if embeddings_view1.shape != embeddings_view2.shape:
        raise ValueError(
            f"Two-view embedding shapes must match: {tuple(embeddings_view1.shape)} vs {tuple(embeddings_view2.shape)}"
        )
    batch_size, dim = embeddings_view1.shape
    if batch_size < 1 or dim < 1:
        raise ValueError("SupCon requires nonempty embeddings with positive dimension")

    if labels.ndim != 1 or labels.shape[0] != batch_size:
        raise ValueError(
            f"SupCon labels must be 1-D with length {batch_size}, got shape {tuple(labels.shape)}"
        )
    if labels.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise ValueError(f"SupCon requires integer ground-truth labels, got dtype {labels.dtype}")
    labels_long = labels.long()
    if (labels_long < 0).any():
        raise ValueError("SupCon forbids negative/unknown labels in contrastive training")

    device = embeddings_view1.device
    # Sensitive similarity, mask, and log-sum-exp reductions MUST run in FP32 even under AMP.
    with torch.autocast(device_type=device.type, enabled=False):
        z1 = embeddings_view1.float()
        z2 = embeddings_view2.float()
        if not torch.isfinite(z1).all() or not torch.isfinite(z2).all():
            raise FloatingPointError("Nonfinite embeddings detected in SupCon loss")

        z = torch.cat([z1, z2], dim=0)  # [2B, D]
        norms = z.norm(p=2, dim=-1)
        if not torch.isfinite(norms).all() or (norms <= 0).any():
            raise FloatingPointError("Zero-norm or nonfinite embedding norms in SupCon loss")
        max_norm_err = float((norms - 1.0).abs().max().item())
        if max_norm_err > norm_tolerance:
            raise ValueError(
                f"SupCon embeddings must be L2-normalized (max |norm - 1| = {max_norm_err:.6g} > {norm_tolerance})"
            )

        y = torch.cat([labels_long, labels_long], dim=0)  # [2B]
        total_views = 2 * batch_size

        # Similarity matrix S[i, j] = (z_i . z_j) / tau
        cosine = torch.matmul(z, z.T)  # [2B, 2B]
        if not torch.isfinite(cosine).all():
            raise FloatingPointError("Nonfinite cosine similarity matrix in SupCon loss")
        logits = cosine / float(temperature)

        # Masks: exclude self-comparisons from both P(i) and A(i).
        self_mask = torch.eye(total_views, dtype=torch.bool, device=device)
        all_other_mask = ~self_mask  # A(i)
        same_label_mask = y.unsqueeze(0) == y.unsqueeze(1)
        positive_mask = same_label_mask & all_other_mask  # P(i)
        negative_mask = (~same_label_mask) & all_other_mask

        pos_counts = positive_mask.sum(dim=1)  # [2B]
        neg_counts = negative_mask.sum(dim=1)  # [2B]
        if (pos_counts == 0).any():
            raise ValueError("Degenerate contrastive batch: anchor has zero positives")
        if require_negatives and (neg_counts == 0).any():
            raise ValueError(
                "Degenerate contrastive batch: at least two distinct known classes are required for negatives"
            )

        # Numerically stable log-sum-exp over A(i) with self excluded via -inf masking.
        neg_inf = torch.finfo(logits.dtype).min
        masked_logits = logits.masked_fill(self_mask, float("-inf"))
        row_max = masked_logits.max(dim=1, keepdim=True).values.detach()
        shifted = masked_logits - row_max
        exp_shifted = torch.exp(shifted) * all_other_mask.to(logits.dtype)
        log_denom = torch.log(exp_shifted.sum(dim=1, keepdim=True)) + row_max
        log_prob = logits - log_denom  # [2B, 2B]

        # Average over positives P(i), then over all valid anchors i in [0, 2B).
        pos_log_prob_sum = (log_prob * positive_mask.to(logits.dtype)).sum(dim=1)
        per_anchor_loss = -pos_log_prob_sum / pos_counts.to(logits.dtype)
        loss = per_anchor_loss.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite SupCon loss computed: {loss.item()}")

        with torch.no_grad():
            pos_cos = cosine[positive_mask]
            neg_cos = cosine[negative_mask]
            diagnostics = {
                "loss": float(loss.item()),
                "temperature": float(temperature),
                "physical_samples": int(batch_size),
                "physical_views": int(total_views),
                "valid_anchors": int((pos_counts > 0).sum().item()),
                "total_anchors": int(total_views),
                "distinct_classes": int(torch.unique(labels_long).numel()),
                "mean_positives_per_anchor": float(pos_counts.float().mean().item()),
                "min_positives_per_anchor": int(pos_counts.min().item()),
                "mean_negatives_per_anchor": float(neg_counts.float().mean().item()),
                "min_negatives_per_anchor": int(neg_counts.min().item()),
                "mean_positive_cosine": float(pos_cos.mean().item()),
                "min_positive_cosine": float(pos_cos.min().item()),
                "mean_negative_cosine": float(neg_cos.mean().item()) if neg_cos.numel() else None,
                "max_negative_cosine": float(neg_cos.max().item()) if neg_cos.numel() else None,
                "max_norm_error": max_norm_err,
                "unused_mask_sanity": 0 if not (positive_mask & self_mask).any() and neg_inf < 0 else 1,
            }

    return loss, diagnostics
