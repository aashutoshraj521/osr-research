"""Secondary frozen-feature One-vs-Rest (OvR) logistic evaluator.

Strictly a secondary diagnostic evaluator on frozen native pooled embeddings:
- Trains K independent binary logistic heads (vectorized linear layer with sigmoid
  output) using class-aware binary targets and weighted binary cross-entropy loss.
- Never updates any backbone parameters and never adds a primary training run.
- Uses deterministic SHA-256-derived initialization from master seed 42.
- Selects the best epoch exclusively on independent ``known_validation`` (never ``unknown_test``).
- Calibrates the rejection threshold on ``max_k sigmoid(z_k)`` using ``known_validation``.
- Reports unknown rejection, OvR class predictions, and classification accuracy separately,
  keeping original classifier predictions intact for the 11 primary OSR detectors.
- Clearly distinguishes itself from SigLIP 2's native image-text sigmoid scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from standard_vit.metrics import calibration_threshold, classification_from_rankings, unknown_detection
from standard_vit.repro import seed as derive_seed
from .serialization import read_package, write_package

IMBALANCE_POLICIES = ("class_balanced", "uniform_k_minus_1", "none")


def compute_pos_weight(
    labels: np.ndarray,
    num_classes: int,
    policy: str = "class_balanced",
) -> np.ndarray:
    """Compute per-class positive BCE weight consistently across experimental conditions."""
    if policy not in IMBALANCE_POLICIES:
        raise ValueError(f"Unsupported OvR imbalance policy: {policy!r}; expected {IMBALANCE_POLICIES}")
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"OvR training lacks classes {np.flatnonzero(counts == 0).tolist()}")
    total = float(len(labels))
    if policy == "none":
        return np.ones(num_classes, dtype=np.float64)
    if policy == "uniform_k_minus_1":
        return np.full(num_classes, float(max(1, num_classes - 1)), dtype=np.float64)
    return (total - counts) / counts


def _normalize_features_cpu(values: np.ndarray, l2_normalize: bool) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or not len(arr) or not np.isfinite(arr).all():
        raise ValueError(f"Expected nonempty finite 2-D features, got {arr.shape}")
    if l2_normalize:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms == 0.0):
            raise ValueError("L2 normalization requires nonzero feature vectors")
        arr = arr / norms
    return arr


@dataclass
class OvRHead:
    weight: np.ndarray
    bias: np.ndarray
    num_classes: int
    feature_dim: int
    l2_normalize: bool
    imbalance_policy: str
    pos_weight: np.ndarray
    identity: dict[str, Any]
    diagnostics: dict[str, Any]

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Compute independent binary membership probabilities ``sigmoid(z_k)`` in [N, K]."""
        x = _normalize_features_cpu(features, self.l2_normalize).astype(np.float64)
        logits = x @ self.weight.T + self.bias[None, :]
        # Numerically stable sigmoid.
        clipped = np.clip(logits, -500.0, 500.0)
        return np.where(
            clipped >= 0.0,
            1.0 / (1.0 + np.exp(-clipped)),
            np.exp(clipped) / (1.0 + np.exp(clipped)),
        )

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(max_membership_score, ovr_class_pred, all_probs)``."""
        probs = self.predict_proba(features)
        scores = probs.max(axis=1)
        preds = probs.argmax(axis=1).astype(np.int64)
        return scores, preds, probs

    def save(self, path) -> None:
        write_package(path, {
            "kind": "osr_secondary_ovr_head",
            "evaluator_role": "secondary_frozen_feature_ovr",
            "distinction_from_siglip2_native": (
                "Independent fitted binary logistic head on frozen pooled embeddings; "
                "distinct from SigLIP 2 native image-text sigmoid scores."
            ),
            "num_classes": int(self.num_classes),
            "feature_dim": int(self.feature_dim),
            "l2_normalize": bool(self.l2_normalize),
            "imbalance_policy": self.imbalance_policy,
            "identity": self.identity,
            "diagnostics": self.diagnostics,
        }, {
            "weight": self.weight.astype(np.float64),
            "bias": self.bias.astype(np.float64),
            "pos_weight": self.pos_weight.astype(np.float64),
        })


def load_ovr_head(path) -> OvRHead:
    info, arrays = read_package(path)
    if info.get("kind") != "osr_secondary_ovr_head":
        raise ValueError("Not a supported secondary frozen-feature OvR head package")
    if set(arrays) != {"weight", "bias", "pos_weight"}:
        raise ValueError("OvR head package arrays do not match expected schema")
    return OvRHead(
        weight=arrays["weight"],
        bias=arrays["bias"],
        num_classes=int(info["num_classes"]),
        feature_dim=int(info["feature_dim"]),
        l2_normalize=bool(info["l2_normalize"]),
        imbalance_policy=str(info["imbalance_policy"]),
        pos_weight=arrays["pos_weight"],
        identity=dict(info["identity"]),
        diagnostics=dict(info["diagnostics"]),
    )


def fit_ovr_head(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    *,
    num_classes: int,
    identity: dict[str, Any] | None = None,
    imbalance_policy: str = "class_balanced",
    l2_normalize: bool = True,
    epochs: int = 30,
    batch_size: int = 512,
    learning_rate: float = 0.05,
    weight_decay: float = 1e-4,
    master_seed: int = 42,
    run_id: str = "ovr_v1",
) -> OvRHead:
    """Fit a deterministic vectorized binary logistic OvR head on frozen features.

    Strictly uses ``known_train`` for optimization and ``known_validation`` for
    epoch selection. Never modifies any input array or backbone parameter.
    """
    started = perf_counter()
    if num_classes < 2:
        raise ValueError(f"OvR requires at least 2 known classes, got {num_classes}")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Invalid OvR optimization hyperparameters")

    x_train = _normalize_features_cpu(train_features, l2_normalize)
    x_val = _normalize_features_cpu(val_features, l2_normalize)
    y_train = np.asarray(train_labels, dtype=np.int64)
    y_val = np.asarray(val_labels, dtype=np.int64)
    if x_train.shape[1] != x_val.shape[1]:
        raise ValueError(f"Train/val feature dimensions differ: {x_train.shape[1]} vs {x_val.shape[1]}")
    if len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise ValueError("Features and labels must be aligned")
    if (y_train < 0).any() or (y_train >= num_classes).any():
        raise ValueError("OvR training requires valid known-class labels in [0, K-1]")
    if (y_val < 0).any() or (y_val >= num_classes).any():
        raise ValueError("OvR validation selection requires valid known-class labels in [0, K-1]")

    pos_w_np = compute_pos_weight(y_train, num_classes, policy=imbalance_policy)
    feat_dim = x_train.shape[1]

    init_seed = derive_seed("ovr_head_init", run=run_id, stream="weights")
    gen = torch.Generator(device="cpu").manual_seed(init_seed)
    head = nn.Linear(feat_dim, num_classes, bias=True, dtype=torch.float32)
    nn.init.zeros_(head.weight)
    prior_prob = 1.0 / float(num_classes)
    init_bias = float(np.log(prior_prob / (1.0 - prior_prob)))
    nn.init.constant_(head.bias, init_bias)

    x_tr_t = torch.from_numpy(x_train.copy())
    y_tr_t = torch.from_numpy(y_train.copy())
    x_va_t = torch.from_numpy(x_val.copy())
    y_va_t = torch.from_numpy(y_val.copy())
    pos_w_t = torch.from_numpy(pos_w_np.astype(np.float32))

    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    history: list[dict[str, float | int]] = []

    n_train = len(x_tr_t)
    for epoch in range(1, epochs + 1):
        head.train()
        order_seed = derive_seed("ovr_head_shuffle", run=run_id, epoch=epoch, stream="order")
        gen.manual_seed(order_seed)
        perm = torch.randperm(n_train, generator=gen)
        tr_loss_sum = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            xb = x_tr_t[idx]
            yb = F.one_hot(y_tr_t[idx], num_classes=num_classes).float()
            logits = head(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w_t, reduction="mean")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.detach()) * len(idx)
        scheduler.step()

        head.eval()
        with torch.no_grad():
            va_logits = head(x_va_t)
            va_targets = F.one_hot(y_va_t, num_classes=num_classes).float()
            va_loss = float(F.binary_cross_entropy_with_logits(va_logits, va_targets, pos_weight=pos_w_t, reduction="mean"))
            va_preds = va_logits.argmax(dim=1)
            va_acc = float((va_preds == y_va_t).float().mean())
        history.append({
            "epoch": epoch,
            "train_bce": tr_loss_sum / n_train,
            "val_bce": va_loss,
            "val_top1": va_acc,
        })
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    diagnostics: dict[str, Any] = {
        "evaluator_role": "secondary_frozen_feature_ovr",
        "backbone_parameters_updated": False,
        "objective": "weighted_binary_cross_entropy_with_logits",
        "imbalance_policy": imbalance_policy,
        "l2_normalize": bool(l2_normalize),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "best_val_bce": float(best_val_loss),
        "selection_partition": "known_validation",
        "unknown_test_used_for_selection": False,
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "master_seed": int(master_seed),
        "init_seed": int(init_seed),
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "history": history,
        "fit_seconds": perf_counter() - started,
    }
    return OvRHead(
        weight=head.weight.detach().double().cpu().numpy(),
        bias=head.bias.detach().double().cpu().numpy(),
        num_classes=num_classes,
        feature_dim=feat_dim,
        l2_normalize=l2_normalize,
        imbalance_policy=imbalance_policy,
        pos_weight=pos_w_np,
        identity=dict(identity or {}),
        diagnostics=diagnostics,
    )


def calibrate_ovr(head: OvRHead, val_features: np.ndarray, val_rows: list[dict[str, Any]], *, target: float = 0.95) -> dict[str, Any]:
    """Calibrate rejection threshold on ``max_k sigmoid(z_k)`` using ``known_validation`` only."""
    if not val_rows or any(r["partition"] != "known_validation" or r["label"] < 0 for r in val_rows):
        raise ValueError("OvR calibration requires independent known_validation records only")
    scores, preds, _ = head.predict(val_features)
    cal_rows = [
        {"partition": r["partition"], "label": int(r["label"]), "score": float(s)}
        for r, s in zip(val_rows, scores, strict=True)
    ]
    threshold = calibration_threshold(cal_rows, target=target)
    return {
        "schema": 1,
        "kind": "osr_secondary_ovr_calibration",
        "evaluator_role": "secondary_frozen_feature_ovr",
        "partition": "known_validation",
        "target": float(target),
        "achieved": float(np.mean(scores >= threshold)),
        "threshold": float(threshold),
        "threshold_ties": int(np.count_nonzero(scores == threshold)),
        "rows": len(scores),
        "val_ovr_top1": float(np.mean(preds == np.asarray([int(r["label"]) for r in val_rows]))),
    }


def evaluate_ovr(
    head: OvRHead,
    test_features: np.ndarray,
    test_rows: list[dict[str, Any]],
    calibration: dict[str, Any],
    *,
    primary_predictions: np.ndarray | None = None,
    manifest=None,
    view=None,
    calibration_sha256=None,
) -> dict[str, Any]:
    """Evaluate OvR head reporting unknown rejection, OvR class predictions, and accuracy separately."""
    if calibration.get("kind") != "osr_secondary_ovr_calibration" or calibration.get("partition") != "known_validation":
        raise ValueError("Incompatible OvR calibration artifact")
    scores, ovr_preds, probs = head.predict(test_features)
    labels = np.asarray([int(r["label"]) for r in test_rows], dtype=np.int64)
    if len(labels) != len(scores):
        raise ValueError("Test features and rows must be aligned")
    known = labels >= 0
    if not known.any() or known.all():
        raise ValueError("OvR evaluation requires both known_test and unknown_test rows")
    threshold = float(calibration["threshold"])

    # Separate OvR classification accuracy (using OvR's own argmax predictions).
    top_k = min(5, head.num_classes)
    ovr_rankings = np.argsort(-probs[known], axis=1, kind="stable")[:, :top_k]
    ovr_cls_metrics = classification_from_rankings(ovr_rankings, labels[known], head.num_classes)

    # Unknown rejection evaluated with OvR predictions AND optionally with preserved primary classifier predictions.
    ovr_detection = unknown_detection(scores, labels, ovr_preds, head.num_classes, threshold=threshold)
    primary_det = None
    if primary_predictions is not None:
        prim = np.asarray(primary_predictions, dtype=np.int64)
        if prim.shape != labels.shape:
            raise ValueError("primary_predictions must match test rows length")
        primary_det = unknown_detection(scores, labels, prim, head.num_classes, threshold=threshold)

    from .evaluation import bind_scores, metrics
    from standard_vit.repro import json_digest

    scored = [{**row, "score": float(score), "prediction": int(pred)}
              for row, score, pred in zip(test_rows, scores, ovr_preds, strict=True)]
    native = metrics(scored, head.num_classes, threshold, manifest=manifest, view=view)
    fingerprint = calibration_sha256 or json_digest(calibration)
    bind_scores(native, calibration.get("ovr_head_sha256"), fingerprint)
    primary = None
    if primary_predictions is not None:
        primary = metrics([{**row, "prediction": int(pred)} for row, pred in zip(scored, prim, strict=True)],
                          head.num_classes, threshold, manifest=manifest, view=view)
        bind_scores(primary, calibration.get("ovr_head_sha256"), fingerprint)

    is_siglip2 = head.identity.get("model_id") == "siglip2_base_patch16_224"
    return {
        "schema": 1,
        "kind": "osr_secondary_ovr_evaluation",
        "evaluator_role": "secondary_frozen_feature_ovr",
        "primary_detector_count_impact": 0,
        "siglip2_note": (
            "Independent fitted OvR binary logistic head on frozen pooled SigLIP 2 visual embeddings; "
            "distinct from SigLIP 2 native image-text sigmoid scores."
            if is_siglip2 else None
        ),
        "threshold": threshold,
        "calibration": calibration,
        "ovr_classification": ovr_cls_metrics,
        "calibration_sha256": fingerprint,
        "semantic_scores": {"ovr_predictions": native, "primary_predictions": primary},
        "unknown_rejection_using_ovr_predictions": {
            k: v for k, v in ovr_detection.items() if k != "open_confusion_matrix"
        },
        "unknown_rejection_using_primary_predictions": (
            {k: v for k, v in primary_det.items() if k != "open_confusion_matrix"} if primary_det is not None else None
        ),
        "score_summary": {
            "known_mean": float(scores[known].mean()),
            "known_std": float(scores[known].std()),
            "unknown_mean": float(scores[~known].mean()),
            "unknown_std": float(scores[~known].std()),
        },
        "rows": [
            {
                "instance_id": r["instance_id"],
                "source_image_id": r["source_image_id"],
                "partition": r["partition"],
                "label": int(r["label"]),
                "ovr_prediction": int(p),
                "wnid": r.get("wnid"),
                "prediction": r.get("prediction"),
                "condition": r.get("condition"),
                "score": float(s),
                "accepted": bool(s >= threshold),
                "difficulty": r.get("difficulty", ""),
            }
            for r, p, s in zip(test_rows, ovr_preds, scores, strict=True)
        ],
    }
