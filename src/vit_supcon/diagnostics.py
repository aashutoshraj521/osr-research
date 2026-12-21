"""Representation diagnostics for ViT-SupCon feature spaces.

Reuses `standard_vit.semantic` for class geometry, retrieval, background swaps,
input-gradient attribution, and matched-input representation stability without
duplicating those implementations.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch.nn import functional as F

from standard_vit.semantic import (
    class_geometry,
    diagnostic_report,
    feature_report,
    representation_stability,
)


def cosine_similarity_statistics(features: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    """Compute intra-class and inter-class cosine similarity summary statistics (self-excluded)."""
    if features.ndim != 2 or labels.ndim != 1 or len(features) != len(labels):
        raise ValueError("Expected aligned [N, D] features and [N] labels")
    if len(features) < 2:
        raise ValueError("Cosine similarity statistics require at least two samples")
    if (labels < 0).any():
        raise ValueError("Cosine similarity class statistics require known labels (>= 0)")

    z = F.normalize(features.float(), dim=-1)
    if not torch.isfinite(z).all():
        raise FloatingPointError("Nonfinite features in cosine similarity diagnostics")
    sim = z @ z.T
    n = len(z)
    off_diag = ~torch.eye(n, dtype=torch.bool, device=z.device)
    same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & off_diag
    diff = (labels.unsqueeze(0) != labels.unsqueeze(1)) & off_diag

    def summarize(values: torch.Tensor) -> dict[str, float | int | None]:
        if values.numel() == 0:
            return {"count": 0, "mean": None, "std": None, "min": None, "median": None, "max": None}
        v = values.float()
        return {
            "count": int(v.numel()),
            "mean": float(v.mean().item()),
            "std": float(v.std(unbiased=False).item()),
            "min": float(v.min().item()),
            "median": float(v.median().item()),
            "max": float(v.max().item()),
        }

    intra = summarize(sim[same])
    inter = summarize(sim[diff])
    margin = (
        intra["mean"] - inter["mean"]
        if intra["mean"] is not None and inter["mean"] is not None
        else None
    )
    return {
        "intra_class_cosine": intra,
        "inter_class_cosine": inter,
        "mean_cosine_margin": margin,
    }


def supcon_representation_diagnostics(
    reference: dict,
    test: dict,
    *,
    projection: str | None = None,
) -> dict[str, Any]:
    """Combine standard semantic report with SupCon intra/inter cosine geometry diagnostics."""
    base = feature_report(reference, test, projection=projection)
    test_rows = test["rows"]
    labels = torch.tensor([row["label"] for row in test_rows], dtype=torch.long)
    known_mask = labels >= 0
    if int(known_mask.sum().item()) >= 2:
        base["known_cosine_similarity"] = cosine_similarity_statistics(
            test["cls"][known_mask],
            labels[known_mask],
        )
    else:
        base["known_cosine_similarity"] = {"unavailable": "Fewer than two known test samples"}

    # Explicitly document interpretation boundary.
    base["scientific_caution"] = (
        "Lower SupCon loss and tighter known-class clusters do not alone establish improved "
        "semantic learning or unknown rejection; evaluate alongside held-out AUOSCR/AUROC "
        "and controlled background perturbations."
    )
    return base


def summarize_contrastive_history(history: list[dict]) -> dict[str, Any]:
    """Summarize Stage 1 contrastive loss and positive/negative similarity trajectories."""
    if not history:
        return {"epochs": 0}
    first, last = history[0], history[-1]
    return {
        "epochs": len(history),
        "first_epoch_loss": first.get("loss"),
        "last_epoch_loss": last.get("loss"),
        "min_epoch_loss": min(row["loss"] for row in history),
        "last_mean_positive_cosine": last.get("mean_positive_cosine"),
        "last_mean_negative_cosine": last.get("mean_negative_cosine"),
        "last_min_positive_cosine": last.get("min_positive_cosine"),
        "last_max_negative_cosine": last.get("max_negative_cosine"),
        "physical_contrastive_batch_size": last.get("physical_contrastive_batch_size"),
        "physical_contrastive_views": last.get("physical_contrastive_views"),
        "effective_optimizer_batch_size": last.get("effective_optimizer_batch_size"),
        "accumulation_expands_similarity_matrix": False,
    }


__all__ = [
    "class_geometry",
    "cosine_similarity_statistics",
    "diagnostic_report",
    "representation_stability",
    "summarize_contrastive_history",
    "supcon_representation_diagnostics",
]
