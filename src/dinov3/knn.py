"""Deterministic EMA-teacher k-NN validation for DINOv3 SSL and Gram stages (Q8).

Extracts L2-normalized embeddings from the current EMA teacher checkpoint on:
- A fixed, reproducible, class-balanced reference subset drawn exclusively from ``known_train``.
- The approved common ``foreground``-only ``known_validation`` view (never ``unknown_test``).

Recomputes both reference and validation embeddings at every validation interval, computes
dataset-level balanced validation accuracy, and reports representation-collapse diagnostics
separately from DINO/iBOT/KoLeo/Gram loss terms.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from standard_vit.metrics import classification_from_rankings
from standard_vit.repro import json_digest, seed

from .data import loader

ALLOWED_VAL_PARTITIONS = frozenset({"known_validation"})


def select_balanced_reference_indices(
    rows: Sequence[Any],
    *,
    per_class: int,
    seed_run: str,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Select a fixed, class-balanced reference subset strictly from ``known_train``."""
    if per_class < 1:
        raise ValueError("reference_per_class must be >= 1")
    if not rows:
        raise ValueError("Cannot build k-NN reference subset from empty known_train rows")
    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        if row.partition != "known_train" or int(row.label) < 0:
            raise ValueError(
                f"k-NN reference subset permits exclusively known_train samples; got partition={row.partition!r}, label={row.label!r}"
            )
        by_label[int(row.label)].append(idx)
    if num_classes is not None and len(by_label) != num_classes:
        missing = sorted(set(range(num_classes)) - set(by_label))
        raise ValueError(f"k-NN reference subset missing {len(missing)} known classes (sample={missing[:5]})")
    # Sort each class deterministically, prioritizing distinct source_ids first.
    ranked_by_label: dict[int, list[int]] = {}
    for label in sorted(by_label):
        def _sort_key(idx: int) -> tuple[int, str]:
            r = rows[idx]
            h = seed("dinov3_knn_ref", run=str(seed_run), source=r.source_id, instance=r.instance_id, stream="ref")
            return (h, r.instance_id)

        ordered = sorted(by_label[label], key=_sort_key)
        seen_sources: set[str] = set()
        primary: list[int] = []
        secondary: list[int] = []
        for idx in ordered:
            src = rows[idx].source_id
            if src not in seen_sources:
                seen_sources.add(src)
                primary.append(idx)
            else:
                secondary.append(idx)
        ranked_by_label[label] = primary + secondary

    effective_per_class = min(per_class, min(len(v) for v in ranked_by_label.values()))
    if effective_per_class < 1:
        raise ValueError("At least one known class has zero reference candidates")
    selected_indices: list[int] = []
    for label in sorted(ranked_by_label):
        selected_indices.extend(ranked_by_label[label][:effective_per_class])
    instance_ids = [rows[i].instance_id for i in selected_indices]
    ref_sha = hashlib.sha256("\n".join(instance_ids).encode("utf-8")).hexdigest()
    return {
        "indices": selected_indices,
        "instance_ids_sha256": ref_sha,
        "num_classes": len(ranked_by_label),
        "requested_per_class": int(per_class),
        "effective_per_class": int(effective_per_class),
        "total_reference_samples": len(selected_indices),
    }


def validate_knn_validation_rows(rows: Sequence[Any]) -> str:
    if not rows:
        raise ValueError("DINOv3 k-NN validation requires nonempty known_validation rows")
    for row in rows:
        if row.partition not in ALLOWED_VAL_PARTITIONS or int(row.label) < 0:
            raise ValueError(
                f"DINOv3 k-NN validation forbids partition={row.partition!r} (only known_validation allowed; unknown_test prohibited)"
            )
    ids = sorted(row.instance_id for row in rows)
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


@torch.inference_mode()
def compute_collapse_diagnostics(raw_embeddings: torch.Tensor, *, max_cosine_samples: int = 512) -> dict[str, Any]:
    """Compute representation-collapse diagnostics separately from SSL losses."""
    if raw_embeddings.ndim != 2 or raw_embeddings.shape[0] < 2:
        raise ValueError("Collapse diagnostics require at least 2 embeddings of shape [N, D]")
    raw_f = raw_embeddings.detach().to(dtype=torch.float64, device="cpu")
    norms = raw_f.norm(dim=1)
    if not norms.isfinite().all():
        raise FloatingPointError("Nonfinite embedding norms in DINOv3 k-NN diagnostics")
    near_zero_frac = float((norms < 1e-6).to(torch.float64).mean().item())
    unit = F.normalize(raw_f, dim=1, eps=1e-12)
    feat_std = unit.std(dim=0, unbiased=False)
    mean_std = float(feat_std.mean().item())
    min_std = float(feat_std.min().item())

    # Effective rank (Roy & Vetterli) from centered singular values.
    centered = unit - unit.mean(dim=0, keepdim=True)
    # Deterministic subset if N is very large to bound SVD cost during frequent eval.
    svd_mat = centered if centered.shape[0] <= max_cosine_samples else centered[:max_cosine_samples]
    sv = torch.linalg.svdvals(svd_mat)
    sv_sum = float(sv.sum().item())
    if sv_sum > 0:
        probs = (sv / sv_sum).clamp_min(1e-15)
        entropy = float(-(probs * probs.log()).sum().item())
        effective_rank = float(math.exp(entropy))
    else:
        effective_rank = 0.0

    # Mean off-diagonal cosine similarity on evenly strided deterministic subset.
    n = unit.shape[0]
    if n > max_cosine_samples:
        step = max(1, n // max_cosine_samples)
        sub = unit[::step][:max_cosine_samples]
    else:
        sub = unit
    gram = sub @ sub.T
    m = sub.shape[0]
    off_diag_mean = float(((gram.sum() - gram.diagonal().sum()) / (m * (m - 1))).item())
    return {
        "count": int(n),
        "dim": int(unit.shape[1]),
        "mean_norm_before_l2": float(norms.mean().item()),
        "min_norm_before_l2": float(norms.min().item()),
        "near_zero_norm_fraction": near_zero_frac,
        "mean_unit_feature_std": mean_std,
        "min_unit_feature_std": min_std,
        "effective_rank": effective_rank,
        "mean_off_diagonal_cosine": off_diag_mean,
        "collapse_warning": bool(mean_std < 1e-3 or effective_rank < 2.0 or near_zero_frac > 0.01),
    }


@torch.inference_mode()
def weighted_knn_rankings(
    ref_unit: torch.Tensor,
    ref_labels: torch.Tensor,
    val_unit: torch.Tensor,
    *,
    num_classes: int,
    k: int = 20,
    temperature: float = 0.07,
    chunk_size: int = 512,
) -> list[list[int]]:
    """Deterministic cosine-similarity weighted k-NN top-5 class rankings."""
    if k < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid k-NN parameters (require k >= 1 and finite temperature > 0)")
    ref_f = ref_unit.detach().to(dtype=torch.float64, device="cpu")
    val_f = val_unit.detach().to(dtype=torch.float64, device="cpu")
    labels_cpu = ref_labels.detach().to(dtype=torch.long, device="cpu")
    k_eff = min(int(k), ref_f.shape[0])
    top_k_out = min(5, num_classes)
    rankings: list[list[int]] = []
    for start in range(0, val_f.shape[0], chunk_size):
        chunk = val_f[start:start + chunk_size]
        sims = chunk @ ref_f.T  # [C, R]
        if not sims.isfinite().all():
            raise FloatingPointError("Nonfinite similarity matrix in DINOv3 k-NN evaluation")
        order = torch.argsort(sims, dim=1, descending=True, stable=True)[:, :k_eff]
        top_sim = sims.gather(1, order)
        top_lbl = labels_cpu[order]
        # Shift by row maximum similarity for overflow-safe exponentiation.
        weights = torch.exp((top_sim - top_sim[:, :1]) / float(temperature))
        votes = torch.zeros((chunk.shape[0], num_classes), dtype=torch.float64)
        votes.scatter_add_(1, top_lbl, weights)
        top_cls = torch.argsort(votes, dim=1, descending=True, stable=True)[:, :top_k_out]
        rankings.extend(top_cls.tolist())
    return rankings


class DINOv3KNNEvaluator:
    """Reusable EMA-teacher k-NN validator bound to frozen reference/validation config."""

    def __init__(
        self,
        ref_dataset: Any,
        val_dataset: Any,
        *,
        num_classes: int,
        runtime: dict[str, Any],
        knn_config: dict[str, Any],
        selection_condition: str,
        device: torch.device,
        seed_run: str,
    ):
        if selection_condition != "foreground":
            raise ValueError(
                f"Q8 DINOv3 SSL/Gram k-NN validation requires approved selection_condition='foreground', got {selection_condition!r}"
            )
        if num_classes < 2:
            raise ValueError("k-NN validation requires at least 2 known classes")
        self.ref_dataset = ref_dataset
        self.val_dataset = val_dataset
        self.num_classes = int(num_classes)
        self.runtime = dict(runtime)
        self.device = device
        self.seed_run = str(seed_run)
        self.selection_condition = str(selection_condition)
        self.k = int(knn_config["knn_k"])
        self.temperature = float(knn_config["knn_temperature"])
        self.reference_per_class = int(knn_config["reference_per_class"])
        self.batch_size = int(knn_config["batch_size"])
        if self.k < 1 or self.batch_size < 1 or not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid DINOv3 k-NN validation configuration")

        # Validate datasets strictly forbid unknown_test and preserve balanced known_train reference.
        self.ref_info = select_balanced_reference_indices(
            ref_dataset.rows, per_class=self.reference_per_class, seed_run=self.seed_run, num_classes=self.num_classes
        )
        # Subset dataset wrapper retaining exact row/shape/mask metadata and dynamic bucket sampler support.
        self.ref_subset = _IndexedDataset(ref_dataset, self.ref_info["indices"])
        self.val_sha = validate_knn_validation_rows(val_dataset.rows)
        self.metadata = {
            "selection_condition": self.selection_condition,
            "knn_k": self.k,
            "knn_temperature": self.temperature,
            "reference_per_class_requested": self.ref_info["requested_per_class"],
            "reference_per_class_effective": self.ref_info["effective_per_class"],
            "reference_samples": self.ref_info["total_reference_samples"],
            "reference_instance_ids_sha256": self.ref_info["instance_ids_sha256"],
            "validation_samples": len(val_dataset.rows),
            "validation_instance_ids_sha256": self.val_sha,
            "batch_size": self.batch_size,
            "resampling": str(knn_config["resampling"]),
        }
        self.config_sha256 = json_digest(self.metadata)

    def _make_loader(self, dataset: Any):
        eval_runtime = {**self.runtime, "workers": int(self.runtime.get("workers", 0))}
        if hasattr(dataset, "batch_sampler") and getattr(dataset, "operation", "E1") != "E1":
            return loader(dataset, eval_runtime, self.device, batch_sampler=dataset.batch_sampler(self.batch_size))
        return loader(dataset, eval_runtime, self.device, batch_size=self.batch_size, shuffle=False)

    @torch.inference_mode()
    def _extract(self, backbone: torch.nn.Module, dataset: Any, *, dtype=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        backbone.eval()
        raw_chunks: list[torch.Tensor] = []
        lbl_chunks: list[torch.Tensor] = []
        for batch in self._make_loader(dataset):
            imgs = batch["image"].to(self.device, non_blocking=True)
            with torch.autocast(self.device.type, dtype=dtype, enabled=dtype is not None):
                feats = backbone(imgs)
            feats = feats.detach().float()
            if not feats.isfinite().all():
                raise FloatingPointError("Nonfinite EMA teacher features during DINOv3 k-NN evaluation")
            raw_chunks.append(feats.cpu())
            lbl_chunks.append(batch["label"].detach().to(dtype=torch.long, device="cpu"))
        raw = torch.cat(raw_chunks, dim=0)
        labels = torch.cat(lbl_chunks, dim=0)
        unit = F.normalize(raw.to(torch.float64), dim=1, eps=1e-12)
        return raw, unit, labels

    @torch.inference_mode()
    def evaluate(self, teacher_backbone: torch.nn.Module, *, dtype=None) -> dict[str, Any]:
        was_training = teacher_backbone.training
        try:
            ref_raw, ref_unit, ref_labels = self._extract(teacher_backbone, self.ref_subset, dtype=dtype)
            val_raw, val_unit, val_labels = self._extract(teacher_backbone, self.val_dataset, dtype=dtype)
        finally:
            if was_training:
                teacher_backbone.train()
        rankings = weighted_knn_rankings(
            ref_unit, ref_labels, val_unit,
            num_classes=self.num_classes, k=self.k, temperature=self.temperature,
        )
        cls_metrics = classification_from_rankings(rankings, val_labels.tolist(), self.num_classes)
        cls_metrics.pop("confusion_matrix", None)
        cls_metrics.pop("per_class_accuracy", None)
        ref_diag = compute_collapse_diagnostics(ref_raw)
        val_diag = compute_collapse_diagnostics(val_raw)
        return {
            "validation_knn_balanced_accuracy": float(cls_metrics["balanced_accuracy"]),
            "validation_knn_top1": float(cls_metrics["top1"]),
            "validation_knn_top5": float(cls_metrics["top5"]) if cls_metrics["top5"] is not None else None,
            "validation_knn_macro_precision": float(cls_metrics["macro_precision"]),
            "validation_knn_macro_f1": float(cls_metrics["macro_f1"]),
            "knn_config_sha256": self.config_sha256,
            "reference_samples": int(ref_raw.shape[0]),
            "validation_samples": int(val_raw.shape[0]),
            "collapse_diagnostics": {"reference": ref_diag, "validation": val_diag},
        }


class _IndexedDataset:
    """Thin view selecting fixed reference indices while preserving dynamic bucket compatibility."""

    def __init__(self, base: Any, indices: Sequence[int]):
        self._base = base
        self._indices = [int(i) for i in indices]
        self.rows = [base.rows[i] for i in self._indices]
        self.operation = getattr(base, "operation", "E1")
        self.run_seed = getattr(base, "run_seed", getattr(base, "seed_run", "dinov3"))
        self.seed_run = self.run_seed
        self.epoch = 0
        if hasattr(base, "shapes"):
            self.shapes = [base.shapes[i] for i in self._indices]

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int):
        return self._base[self._indices[idx]]

    def batch_sampler(self, batch_size: int):
        # Group selected indices by assigned bucket shape deterministically.
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for local_i, shape in enumerate(self.shapes):
            groups[tuple(shape)].append(local_i)
        batches: list[list[int]] = []
        for shape in sorted(groups):
            members = sorted(groups[shape])
            for pos in range(0, len(members), batch_size):
                batches.append(members[pos:pos + batch_size])
        return batches
