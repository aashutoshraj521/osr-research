"""Shared validation selection and resumable early-stopping policy (Q8, all 11 stages)."""
import json
import math
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from standard_vit.metrics import classification_from_rankings, unknown_detection
from standard_vit.repro import digest

from .q8 import EARLY_ONLY, early_only, policy_config, stage_options, stage_policy


def _load_policy_file() -> dict:
    return policy_config()


def load_stage_policy(stage_key: str) -> dict:
    config = _load_policy_file()
    stages = config.get("stages") or {}
    if stage_key not in stages:
        raise ValueError(f"Unknown checkpoint policy stage_key {stage_key!r}; valid={sorted(stages)}")
    return dict(stages[stage_key])


class CheckpointManager:
    def __init__(
        self,
        *,
        classification: bool = True,
        contrastive: bool = False,
        stage_key: str | None = None,
        primary_metric: str | None = None,
        mode: str | None = None,
        patience: int | None = None,
        min_delta: float | None = None,
        warmup: int = 0,
        transition_windows: tuple[tuple[int, int], ...] | list[list[int]] = (),
        state: dict | None = None,
        options: dict | None = None,
        interval_steps: int | None = None,
    ):
        config = _load_policy_file()
        stage_cfg = None
        if stage_key is not None:
            stages = config.get("stages") or {}
            if stage_key not in stages:
                raise ValueError(f"Unknown checkpoint policy stage_key {stage_key!r}; valid={sorted(stages)}")
            stage_cfg = stages[stage_key]
            resolved_mode = mode if mode is not None else str(stage_cfg["mode"])
            resolved_metric = primary_metric if primary_metric is not None else str(stage_cfg["primary_metric"])
            default_patience = int(stage_cfg["patience"])
            default_min_delta = float(stage_cfg["min_delta"])
            self.classification = resolved_mode == "max"
        else:
            self.classification = bool(classification)
            kind = "classification" if self.classification else "contrastive" if contrastive else "reconstruction"
            resolved_mode = mode if mode is not None else ("max" if self.classification else "min")
            resolved_metric = primary_metric if primary_metric is not None else (
                "validation_balanced_accuracy" if self.classification else "validation_loss"
            )
            default_patience = int(config[kind]["patience"])
            default_min_delta = float(config[kind]["min_delta"])
        if resolved_mode not in {"max", "min"}:
            raise ValueError(f"Invalid mode {resolved_mode!r}; expected 'max' or 'min'")
        self.stage_key = stage_key
        self.mode = resolved_mode
        self.primary_metric = resolved_metric
        self.patience = int(patience if patience is not None else default_patience)
        self.min_delta = float(min_delta if min_delta is not None else default_min_delta)
        self.warmup = int(warmup)
        self.transition_windows = [[int(a), int(b)] for a, b in transition_windows]
        for a, b in self.transition_windows:
            if a < 1 or b < a:
                raise ValueError(f"Invalid transition grace window {(a, b)}")
        if self.patience < 1 or self.warmup < 0 or not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("Invalid early stopping settings")
        self._policy = self._build_policy_dict()
        if options is not None and early_only(options):
            expected = stage_policy(stage_key)
            if (options.get("checkpoint_policy") != expected
                    or (self.patience, self.min_delta, self.primary_metric, self.mode)
                    != (expected["patience"], expected["min_delta"], expected["primary_metric"], expected["mode"])):
                raise ValueError(f"Stale or inconsistent runtime policy for {stage_key}")
            schedule = {k: v for k, v in options.items() if k != "checkpoint_policy"}
            self._policy.update(stopping_mode=EARLY_ONLY, checkpoint_policy=expected,
                                interval_steps=interval_steps, schedule=schedule)
        self.state = {
            "best_epoch": None,
            "best_metric": None,
            "best_loss": None,
            "anchor": None,
            "patience_counter": 0,
            "history": [],
            "stopping_reason": None,
            "primary_metric": self.primary_metric,
            "mode": self.mode,
            "stage_key": self.stage_key,
            "policy": dict(self._policy),
        }
        if state is not None:
            self.load_state(state)

    def _build_policy_dict(self) -> dict:
        policy = {"patience": self.patience, "min_delta": self.min_delta, "warmup": self.warmup}
        if self.stage_key is not None:
            policy["stage_key"] = self.stage_key
        if self.primary_metric != ("validation_balanced_accuracy" if self.mode == "max" else "validation_loss"):
            policy["primary_metric"] = self.primary_metric
        if self.mode != ("max" if self.classification else "min"):
            policy["mode"] = self.mode
        if self.transition_windows:
            policy["transition_windows"] = [list(w) for w in self.transition_windows]
        return policy

    def _in_grace_period(self, epoch: int) -> bool:
        if epoch <= self.warmup:
            return True
        return any(start <= epoch <= end for start, end in self.transition_windows)

    def load_state(self, state: dict) -> None:
        saved_policy = state.get("policy")
        if saved_policy != self._policy:
            raise ValueError(
                f"Checkpoint selection policy changed during resume: expected {self._policy}, got {saved_policy}"
            )
        if self._policy.get("stopping_mode") == EARLY_ONLY:
            if (state.get("stage_key") != self.stage_key or state.get("mode") != self.mode
                    or state.get("primary_metric") != self.primary_metric
                    or state.get("stopping_reason") not in (None, "early_stopping")
                    or (state.get("stopping_reason") == "early_stopping") != (state["patience_counter"] == self.patience)
                    or not 0 <= state["patience_counter"] <= self.patience):
                raise ValueError("Invalid early-stopping state")
        self.state = state

    def observe(self, epoch: int, metrics: dict, *, limit: bool = False) -> bool:
        if self.primary_metric not in metrics:
            raise ValueError(f"Missing required primary metric {self.primary_metric!r} in validation metrics")
        value = float(metrics[self.primary_metric])
        loss_raw = metrics.get("validation_loss", value if self.mode == "min" else None)
        loss = float(loss_raw) if loss_raw is not None else None
        if not math.isfinite(value) or (loss is not None and not math.isfinite(loss)):
            raise ValueError("Checkpoint selection requires finite validation metrics")
        state = self.state
        previous = state["best_metric"]
        if previous is None:
            improved = True
        elif self.mode == "max":
            improved = value > previous
            if value == previous and loss is not None and state["best_loss"] is not None:
                improved = loss < state["best_loss"]
        else:
            improved = value < previous
        if improved:
            state.update(best_epoch=epoch, best_metric=value, best_loss=loss)
        direction = 1 if self.mode == "max" else -1
        anchor = state["anchor"]
        in_grace = self._in_grace_period(epoch)
        if anchor is None or (direction * (value - anchor) > 0 and direction * (value - anchor) >= self.min_delta):
            state.update(anchor=value, patience_counter=0)
        elif not in_grace:
            state["patience_counter"] += 1
        if in_grace:
            state["patience_counter"] = 0
        if state["patience_counter"] >= self.patience:
            state["stopping_reason"] = "early_stopping"
        elif limit and self._policy.get("stopping_mode") != EARLY_ONLY:
            state["stopping_reason"] = "maximum_budget"
        state["history"].append({"epoch": epoch, **metrics})
        return improved

    @property
    def stopped(self) -> bool:
        return self.state["stopping_reason"] is not None


def stage_monitor(key, options, *, warmup=0, transition_windows=(), interval_steps=None):
    # Old finite runs used zero loss deltas. Keep their selection state resumable.
    legacy_loss = not early_only(options) and load_stage_policy(key)["mode"] == "min"
    return CheckpointManager(stage_key=key, options=options, warmup=warmup,
                             transition_windows=transition_windows, interval_steps=interval_steps,
                             min_delta=0.0 if legacy_loss else None)


def planning_monitor(key, recipe, updates_per_epoch):
    """Resolve the validation policy for a draft using its stated epoch-size assumption."""
    options = stage_options(recipe, key)
    warmup = options.get("warmup_epochs", math.ceil(
        options.get("warmup_updates", options.get("warmup_steps", 0)) / updates_per_epoch))
    windows = ()
    interval_steps = None
    if key == "resnet50:train":
        warmup = max(warmup, recipe["batch_schedule"]["phases"][-1]["start_epoch"])
    elif key in {"dinov3:ssl", "dinov3:gram"}:
        from dinov3.trainer import _ssl_grace_schedule

        interval_steps = recipe["validation"]["interval_steps"] or updates_per_epoch
        warmup, windows = _ssl_grace_schedule(recipe, interval_steps, options["schedule_steps"],
                                               gram=key == "dinov3:gram")
    return stage_monitor(key, options, warmup=warmup, transition_windows=windows,
                         interval_steps=interval_steps)


def recover_best(source, target, sha):
    """Only republish a verified best referenced by the durable resume record."""
    source, target = Path(source), Path(target)
    if not source.is_file() or digest(source) != sha:
        raise ValueError(f"Missing or corrupt best checkpoint: {source}")
    if not target.is_file() or digest(target) != sha:
        publish_checkpoint(source, target)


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
