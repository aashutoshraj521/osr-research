"""Shared validation selection and resumable early-stopping policy."""
import json
import math
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from standard_vit.metrics import classification_from_rankings, unknown_detection
from standard_vit.repro import digest


class CheckpointManager:
    def __init__(self, *, classification=True, contrastive=False, patience=None, min_delta=None, warmup=0, state=None):
        self.classification = classification
        kind = "classification" if classification else "contrastive" if contrastive else "reconstruction"
        config = json.loads((Path(__file__).resolve().parents[2] / "configs/checkpoint_policy.json").read_text())
        self.patience = patience if patience is not None else config[kind]["patience"]
        self.min_delta = min_delta if min_delta is not None else config[kind]["min_delta"]
        self.warmup = warmup
        if self.patience < 1 or not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("Invalid early stopping settings")
        self.state = state if state is not None else {"best_epoch": None, "best_metric": None,
            "best_loss": None, "anchor": None, "patience_counter": 0, "history": [], "stopping_reason": None,
            "primary_metric": "validation_balanced_accuracy" if classification else "validation_loss",
            "policy": {"patience": self.patience, "min_delta": self.min_delta, "warmup": warmup}}

    def load_state(self, state):
        if state["policy"] != {"patience": self.patience, "min_delta": self.min_delta, "warmup": self.warmup}:
            raise ValueError("Checkpoint selection policy changed during resume")
        self.state = state

    def observe(self, epoch, metrics, *, limit=False):
        loss = float(metrics["validation_loss"])
        value = float(metrics["validation_balanced_accuracy"] if self.classification else loss)
        if not math.isfinite(value) or not math.isfinite(loss):
            raise ValueError("Checkpoint selection requires finite validation metrics")
        state = self.state
        previous = state["best_metric"]
        improved = previous is None or (value > previous if self.classification else value < previous)
        if self.classification and previous == value:
            improved = loss < state["best_loss"]
        if improved:
            state.update(best_epoch=epoch, best_metric=value, best_loss=loss)
        direction = 1 if self.classification else -1
        anchor = state["anchor"]
        if anchor is None or (direction * (value - anchor) > 0 and direction * (value - anchor) >= self.min_delta):
            state.update(anchor=value, patience_counter=0)
        elif epoch > self.warmup:
            state["patience_counter"] += 1
        if epoch <= self.warmup:
            state["patience_counter"] = 0
        if state["patience_counter"] >= self.patience:
            state["stopping_reason"] = "early_stopping"
        elif limit:
            state["stopping_reason"] = "maximum_budget"
        state["history"].append({"epoch": epoch, **metrics})
        return improved

    @property
    def stopped(self):
        return self.state["stopping_reason"] is not None


def publish_checkpoint(source, target):
    """Publish an independent immutable file reference after the durable checkpoint write."""
    source, target = Path(source), Path(target)
    temporary = target.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def restore_best(model, path, sha, *, key="model"):
    if not Path(path).is_file() or digest(path) != sha:
        raise ValueError(f"Missing or corrupt best checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state[key], strict=True)
    return state


@torch.inference_mode()
def classification_validation(model, batches, device, *, loss_fn=None, dtype=None):
    model.eval()
    labels_all, ranks_all, scores_all = [], [], []
    loss = 0.
    known_count = 0
    for batch in batches:
        labels = batch["label"].to(device)
        partitions = batch["partition"]
        if any(p not in {"known_validation", "unknown_validation"} for p in partitions):
            raise ValueError("Checkpoint selection requires approved validation partitions")
        if any((p == "known_validation") != (int(label) >= 0) for p, label in zip(partitions, labels.tolist(), strict=True)):
            raise ValueError("Validation partition and class label disagree")
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits = model(batch["image"].to(device)).float()
        if not logits.isfinite().all() or (labels >= logits.shape[1]).any() or (labels < -1).any():
            raise ValueError("Invalid validation logits or labels")
        known = labels >= 0
        if known.any():
            known_logits, known_labels = logits[known], labels[known]
            count = len(known_labels)
            loss += float(F.cross_entropy(known_logits, known_labels, reduction="sum") if loss_fn is None
                          else loss_fn(known_logits, known_labels) * count)
            known_count += count
        labels_all.extend(labels.tolist())
        ranks_all.extend(logits.argsort(dim=1, descending=True, stable=True)[:, :5].tolist())
        scores_all.extend(logits.amax(dim=1).tolist())
    if not known_count:
        raise ValueError("Known validation cohort is empty")
    known_ranks = [r for r, label in zip(ranks_all, labels_all, strict=True) if label >= 0]
    result = classification_from_rankings(known_ranks, [label for label in labels_all if label >= 0], logits.shape[1])
    result.pop("confusion_matrix")
    result.pop("per_class_accuracy")
    monitoring = {"validation_oscr": None, "validation_auroc": None, "validation_pr_auc": None}
    if known_count < len(labels_all):
        detection = unknown_detection(scores_all, labels_all, [r[0] for r in ranks_all], logits.shape[1], threshold=0.)
        monitoring = {f"validation_{key}": detection[key] for key in ("oscr", "auroc", "pr_auc")}
    return {**{f"validation_{k}": v for k, v in result.items()}, "validation_loss": loss / known_count, **monitoring}
