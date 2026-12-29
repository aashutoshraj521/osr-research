"""Two-stage ViT-SupCon training, frozen linear probing, and atomic checkpoint/resume engine.

Stage 1 namespace: <output>/stage1/epoch-XXXXXX.pt + progress.json
Stage 2 namespace: <output>/stage2/epoch-XXXXXX.pt + progress.json
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiments.q8 import at_limit, completed, epochs, horizon
from experiments.checkpointing import recover_best, stage_monitor, classification_validation, publish_checkpoint
from experiments.dataloader import resolve_prefetch_factor, worker_loader_kwargs
from standard_vit.engine import optimizer_and_scheduler, precision, read_checkpoint, validation_top1
from standard_vit.repro import atomic_write, capture_rng, digest, exclusive_writer, make_worker_init_fn, restore_rng, seed, write_json

from .data import ClassBalancedBatchSampler, ClassBalancedBucketBatchSampler
from .loss import supcon_loss
from .model import ViTLinearProbe, ViTSupConEncoder, state_dict_digest


def stage_epoch_path(stage_dir: Path, epoch: int) -> Path:
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Invalid checkpoint epoch")
    return Path(stage_dir) / f"epoch-{epoch:06}.pt"


def save_stage1_checkpoint(
    path: Path,
    model: ViTSupConEncoder,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler,
    sampler_state: dict,
    torch_generator: torch.Generator,
    device: torch.device,
    run: dict,
    history: list[dict],
    *, selection=None,
) -> None:
    enc_state = model.encoder_state_dict()
    proj_state = {k: v.detach().cpu() for k, v in model.projection_head.state_dict().items()}
    state = {
        "schema": 1,
        "stage": "stage1_supcon",
        "run": run,
        "encoder": enc_state,
        "projection_head": proj_state,
        "encoder_tensor_sha256": state_dict_digest(enc_state),
        "projection_tensor_sha256": state_dict_digest(proj_state),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "sampler": sampler_state,
        "rng": capture_rng(device, torch_generator),
        "epoch": history[-1]["epoch"],
        "step": history[-1]["global_step"],
        "history": history,
        "selection": selection,
    }
    atomic_write(path, lambda target: torch.save(state, target))


def restore_stage1_checkpoint(
    state: dict,
    model: ViTSupConEncoder,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler,
    batch_sampler: ClassBalancedBatchSampler | None,
    torch_generator: torch.Generator,
    device: torch.device,
    run: dict,
) -> list[dict]:
    if (
        state.get("schema") != 1
        or state.get("stage") != "stage1_supcon"
        or state.get("run") != run
        or state.get("epoch") != len(state.get("history", []))
        or state.get("step") != state["history"][-1]["global_step"]
    ):
        raise ValueError("Stage 1 checkpoint provenance, progress, or inputs differ")
    if (state.get("scaler") is None) != (scaler is None):
        raise ValueError("Stage 1 checkpoint precision differs")
    model.encoder.load_state_dict(state["encoder"], strict=True)
    model.projection_head.load_state_dict(state["projection_head"], strict=True)
    if state_dict_digest(model.encoder.state_dict()) != state.get("encoder_tensor_sha256"):
        raise ValueError("Stage 1 encoder tensor digest mismatch")
    if state_dict_digest(model.projection_head.state_dict()) != state.get("projection_tensor_sha256"):
        raise ValueError("Stage 1 projection head tensor digest mismatch")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    if batch_sampler is not None and isinstance(state.get("sampler"), dict) and "plan_sha256" in state["sampler"]:
        batch_sampler.load_state_dict(state["sampler"])
    restore_rng(state["rng"], torch_generator, device)
    return state["history"]


def verify_stage1_artifact(stage1_dir: Path, expected_run: dict, *, require_complete: bool = True) -> tuple[Path, str, dict]:
    """Validate Stage 1 completion & checkpoint integrity before Stage 2 consumes its encoder."""
    stage1_dir = Path(stage1_dir)
    progress_path = stage1_dir / "progress.json"
    if not progress_path.is_file():
        raise FileNotFoundError(f"Missing Stage 1 progress record: {progress_path}")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    history = progress.get("history", [])
    stage = expected_run["recipe"]["stage1"]
    expected_epochs = horizon(stage, "epochs")
    if not history or [row["epoch"] for row in history] != list(range(1, progress["epoch"] + 1)):
        raise ValueError("Stage 1 progress history is incomplete or malformed")
    if require_complete and not completed(stage, progress, progress["epoch"], "epochs"):
        raise ValueError(
            f"Stage 1 is incomplete ({progress['epoch']}/{expected_epochs} epochs); "
            "Stage 2 requires a completed Stage 1 run"
        )
    if progress.get("selection") and progress["best_epoch"] != progress["selection"]["best_epoch"]:
        raise ValueError("Stage 1 best epoch disagrees with selection")
    ckpt_path = stage1_dir / "best.pt"
    ckpt_sha = progress["best_sha256"]
    state = read_checkpoint(ckpt_path, ckpt_sha)
    if (
        state.get("schema") != 1
        or state.get("stage") != "stage1_supcon"
        or state.get("run") != expected_run
        or state.get("epoch") != progress["best_epoch"]
        or state.get("history") != history[:progress["best_epoch"]]
    ):
        raise ValueError("Stage 1 checkpoint identity or provenance differs from expected Stage 2 parent")
    if state_dict_digest(state["encoder"]) != state.get("encoder_tensor_sha256"):
        raise ValueError("Stage 1 encoder tensor digest failed verification")
    return ckpt_path, ckpt_sha, state


def train_stage1_epoch(
    model: ViTSupConEncoder,
    batches,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    recipe: dict,
    device: torch.device,
    dtype,
    scaler,
    *,
    batch_scheduler=None,
) -> dict:
    """Run one Stage 1 SupCon epoch (encoder + projection head only; NO CE loss)."""
    s1 = recipe["stage1"]
    temperature = float(recipe["temperature"])
    accumulation = int(s1["accumulation"])
    pin = bool(s1["pin_memory"])

    model.train()
    optimizer.zero_grad(set_to_none=True)

    pending_exposures = 0
    pending_steps = 0
    total_exposures = 0
    total_views = 0
    updates = 0
    weighted_loss_sum = 0.0
    pos_cos_weighted = 0.0
    neg_cos_weighted = 0.0
    neg_cos_count = 0
    min_pos_cos = float("inf")
    max_neg_cos = float("-inf")
    batch_sizes: list[int] = []
    effective_opt_batches: list[int] = []
    used_lrs: list[float] = []
    last_norm = 0.0
    started = time.perf_counter()

    all_params = list(model.parameters())
    total_batches = len(batches)
    if total_batches == 0:
        raise ValueError("Stage 1 training batch schedule is empty")

    for step, batch in enumerate(batches, 1):
        view1 = batch["view1"].to(device, non_blocking=pin)
        view2 = batch["view2"].to(device, non_blocking=pin)
        labels = batch["label"].to(device, non_blocking=pin)
        bsz = int(labels.shape[0])
        if bsz < 1 or view1.shape != view2.shape or view1.shape[0] != bsz:
            raise ValueError("Stage 1 requires aligned nonempty two-view batches")
        if labels.dtype != torch.long or labels.ndim != 1 or (labels < 0).any():
            raise ValueError("Stage 1 requires 1-D integer known-class labels (>= 0)")

        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            out1 = model(view1)
            out2 = model(view2)
            z1 = out1["projection"]
            z2 = out2["projection"]

        # SupCon similarity and log-sum-exp ALWAYS run in FP32 outside autocast.
        loss, diag = supcon_loss(z1, z2, labels, temperature=temperature)
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite Stage 1 SupCon loss")

        weighted_loss = loss * bsz
        (weighted_loss if scaler is None else scaler.scale(weighted_loss)).backward()

        pending_exposures += bsz
        pending_steps += 1
        total_exposures += bsz
        total_views += 2 * bsz
        batch_sizes.append(bsz)
        weighted_loss_sum += float(loss.item()) * bsz
        pos_cos_weighted += float(diag["mean_positive_cosine"]) * bsz
        min_pos_cos = min(min_pos_cos, float(diag["min_positive_cosine"]))
        if diag["mean_negative_cosine"] is not None:
            neg_cos_weighted += float(diag["mean_negative_cosine"]) * bsz
            neg_cos_count += bsz
            max_neg_cos = max(max_neg_cos, float(diag["max_negative_cosine"]))

        target_accum = batch_scheduler.current_phase()["accumulation"] if batch_scheduler is not None else accumulation
        if pending_steps < target_accum and step != total_batches:
            continue

        if scaler is not None:
            scaler.unscale_(optimizer)
        grads = [p for p in all_params if p.grad is not None]
        if len(grads) != len(all_params):
            raise ValueError(
                f"Missing gradients in Stage 1 encoder/projection head ({len(grads)}/{len(all_params)})"
            )
        for p in grads:
            p.grad.div_(pending_exposures)
        norm = torch.nn.utils.clip_grad_norm_(
            grads,
            s1["gradient_clip"] or float("inf"),
            error_if_nonfinite=True,
        )
        last_norm = float(norm)
        if batch_scheduler is not None:
            lr_info = batch_scheduler.apply_current_lr()
            used_lrs.append(float(lr_info["applied_lr"]))
            effective_opt_batches.append(int(lr_info["effective_batch_size"]))
        else:
            used_lrs.append(float(optimizer.param_groups[0]["lr"]))
            effective_opt_batches.append(pending_exposures)
        if scaler is None:
            optimizer.step()
        else:
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                if batch_scheduler is not None:
                    batch_scheduler.step(pending_exposures, succeeded=False)
                raise FloatingPointError("AMP overflow interrupted Stage 1 optimizer update")
        optimizer.zero_grad(set_to_none=True)
        if batch_scheduler is not None:
            batch_scheduler.step(pending_exposures, succeeded=True)
        else:
            scheduler.step()
        updates += 1
        pending_exposures = 0
        pending_steps = 0

    seconds = time.perf_counter() - started
    mean_batch = float(sum(batch_sizes) / len(batch_sizes))
    max_phys = max(batch_sizes)
    return {
        "loss": weighted_loss_sum / total_exposures,
        "temperature": temperature,
        "samples": total_exposures,
        "views": total_views,
        "num_augmented_views_per_sample": 2,
        "updates": updates,
        "physical_contrastive_batch_size": max_phys,
        "mean_physical_contrastive_batch_size": mean_batch,
        "physical_contrastive_views": 2 * max_phys,
        "contrastive_similarity_matrix_shape": f"{2 * max_phys}x{2 * max_phys}",
        "effective_optimizer_batch_size": max(effective_opt_batches),
        "accumulation": accumulation,
        "accumulation_expands_similarity_matrix": False,
        "mean_positive_cosine": pos_cos_weighted / total_exposures,
        "min_positive_cosine": min_pos_cos if math.isfinite(min_pos_cos) else None,
        "mean_negative_cosine": (neg_cos_weighted / neg_cos_count) if neg_cos_count else None,
        "max_negative_cosine": max_neg_cos if math.isfinite(max_neg_cos) else None,
        "train_seconds": seconds,
        "images_per_second": total_exposures / max(seconds, 1e-12),
        "updates_per_second": updates / max(seconds, 1e-12),
        "first_lr": used_lrs[0],
        "last_lr": used_lrs[-1],
        "last_gradient_l2": last_norm,
    }


def save_stage2_checkpoint(
    path: Path,
    probe: ViTLinearProbe,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler,
    torch_generator: torch.Generator,
    device: torch.device,
    run: dict,
    parent_stage1: dict,
    history: list[dict],
    *, selection=None,
) -> None:
    enc_state = {k: v.detach().cpu() for k, v in probe.encoder.state_dict().items()}
    head_state = {k: v.detach().cpu() for k, v in probe.head.state_dict().items()}
    state = {
        "schema": 1,
        "stage": "stage2_linear_probe",
        "run": run,
        "parent_stage1": parent_stage1,
        "encoder_tensor_sha256": state_dict_digest(enc_state),
        "head": head_state,
        "model": probe.state_dict(),
        "head_tensor_sha256": state_dict_digest(head_state),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng(device, torch_generator),
        "epoch": history[-1]["epoch"],
        "step": history[-1]["global_step"],
        "history": history,
        "selection": selection,
    }
    atomic_write(path, lambda target: torch.save(state, target))


def restore_stage2_checkpoint(
    state: dict,
    probe: ViTLinearProbe,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler,
    torch_generator: torch.Generator,
    device: torch.device,
    run: dict,
    parent_stage1: dict,
) -> list[dict]:
    if (
        state.get("schema") != 1
        or state.get("stage") != "stage2_linear_probe"
        or state.get("run") != run
        or state.get("parent_stage1") != parent_stage1
        or state.get("epoch") != len(state.get("history", []))
        or state.get("step") != state["history"][-1]["global_step"]
    ):
        raise ValueError("Stage 2 checkpoint provenance, parent Stage 1 link, or progress differs")
    if (state.get("scaler") is None) != (scaler is None):
        raise ValueError("Stage 2 checkpoint precision differs")
    enc_sha = state_dict_digest(probe.encoder.state_dict())
    if state.get("encoder_tensor_sha256") != enc_sha:
        raise ValueError("Frozen encoder differs from Stage 2 checkpoint encoder digest")
    probe.head.load_state_dict(state["head"], strict=True)
    if state_dict_digest(probe.head.state_dict()) != state.get("head_tensor_sha256"):
        raise ValueError("Stage 2 classifier head tensor digest mismatch")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"], torch_generator, device)
    return state["history"]


def verify_encoder_frozen(probe: ViTLinearProbe, expected_encoder_sha: str) -> None:
    if probe.encoder.training:
        raise RuntimeError("Stage 2 invariant violated: encoder must stay in eval mode")
    if any(p.requires_grad for p in probe.encoder.parameters()):
        raise RuntimeError("Stage 2 invariant violated: encoder parameters must be frozen")
    if any(p.grad is not None for p in probe.encoder.parameters()):
        raise RuntimeError("Stage 2 invariant violated: encoder received gradients")
    actual_sha = state_dict_digest(probe.encoder.state_dict())
    if actual_sha != expected_encoder_sha:
        raise RuntimeError("Stage 2 invariant violated: encoder weights changed during linear probing")


def train_stage2_epoch(
    probe: ViTLinearProbe,
    batches,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    recipe: dict,
    device: torch.device,
    dtype,
    scaler,
    expected_encoder_sha: str,
    *,
    batch_scheduler=None,
) -> dict:
    """Train only the Linear(768, K) classification head with encoder frozen in eval mode."""
    s2 = recipe["stage2"]
    accumulation = int(s2["accumulation"])
    pin = bool(s2["pin_memory"])

    probe.freeze_encoder()
    probe.train()
    verify_encoder_frozen(probe, expected_encoder_sha)
    optimizer.zero_grad(set_to_none=True)

    head_params = list(probe.head.parameters())
    pending = pending_steps = seen = correct = updates = 0
    loss_sum = 0.0
    used_lrs: list[float] = []
    last_norm = 0.0
    started = time.perf_counter()

    total_batches = len(batches)
    if total_batches == 0:
        raise ValueError("Stage 2 training batch schedule is empty")

    for step, batch in enumerate(batches, 1):
        # Guarantee encoder remains in eval mode even after external hooks or calls.
        probe.encoder.eval()
        images = batch["image"].to(device, non_blocking=pin)
        labels = batch["label"].to(device, non_blocking=pin)
        if labels.dtype != torch.long or labels.ndim != 1 or len(labels) == 0 or (labels < 0).any():
            raise ValueError("Stage 2 requires nonempty hard known-class labels")
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits, _cls = probe.forward_with_features(images)
            if logits.ndim != 2 or logits.shape[0] != len(labels) or (labels >= logits.shape[1]).any():
                raise ValueError("Stage 2 logits and labels disagree with known-class mapping K")
            loss = F.cross_entropy(
                logits.float(),
                labels,
                reduction="sum",
                label_smoothing=float(s2["label_smoothing"]),
            )
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite Stage 2 linear-probe loss")
        (loss if scaler is None else scaler.scale(loss)).backward()
        pending += len(labels)
        pending_steps += 1
        seen += len(labels)
        correct += int((logits.detach().argmax(1) == labels).sum())
        loss_sum += float(loss.item())

        target_accum = batch_scheduler.current_phase()["accumulation"] if batch_scheduler is not None else accumulation
        if pending_steps < target_accum and step != total_batches:
            continue
        if scaler is not None:
            scaler.unscale_(optimizer)
        missing = [p for p in head_params if p.grad is None]
        if missing:
            raise ValueError("Stage 2 classifier head is missing gradients")
        for p in head_params:
            p.grad.div_(pending)
        norm = torch.nn.utils.clip_grad_norm_(
            head_params,
            s2["gradient_clip"] or float("inf"),
            error_if_nonfinite=True,
        )
        last_norm = float(norm)
        if batch_scheduler is not None:
            lr_info = batch_scheduler.apply_current_lr()
            used_lrs.append(float(lr_info["applied_lr"]))
        else:
            used_lrs.append(float(optimizer.param_groups[0]["lr"]))
        if scaler is None:
            optimizer.step()
        else:
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                if batch_scheduler is not None:
                    batch_scheduler.step(pending, succeeded=False)
                raise FloatingPointError("AMP overflow interrupted Stage 2 optimizer update")
        optimizer.zero_grad(set_to_none=True)
        if batch_scheduler is not None:
            batch_scheduler.step(pending, succeeded=True)
        else:
            scheduler.step()
        updates += 1
        pending = 0
        pending_steps = 0

    verify_encoder_frozen(probe, expected_encoder_sha)
    seconds = time.perf_counter() - started
    return {
        "loss": loss_sum / seen,
        "training_top1": correct / seen,
        "samples": seen,
        "updates": updates,
        "encoder_frozen_verified": True,
        "train_seconds": seconds,
        "images_per_second": seen / max(seconds, 1e-12),
        "updates_per_second": updates / max(seconds, 1e-12),
        "first_lr": used_lrs[0],
        "last_lr": used_lrs[-1],
        "last_gradient_l2": last_norm,
    }


@torch.inference_mode()
def validate_stage1(model, batches, recipe, device, dtype):
    model.eval()
    first, second, targets = [], [], []
    for batch in batches:
        if any(p != "known_validation" for p in batch["partition"]):
            raise ValueError("Invalid validation partition")
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            z1 = model(batch["view1"].to(device))["projection"]
            z2 = model(batch["view2"].to(device))["projection"]
        first.append(z1.float().cpu())
        second.append(z2.float().cpu())
        targets.append(batch["label"].cpu())
    first, second, targets = torch.cat(first), torch.cat(second), torch.cat(targets)
    sampler = recipe["sampler"]
    size = sampler["classes_per_batch"] * sampler["samples_per_class"]
    order = torch.randperm(len(targets), generator=torch.Generator().manual_seed(42))
    groups = list(order.split(size))
    if len(groups) > 1 and len(groups[-1]) == 1:
        groups[-2] = torch.cat((groups[-2], groups.pop()))
    # Merge a degenerate fixed validation group with its neighbor to retain negatives.
    i = 0
    while i < len(groups) and len(groups) > 1:
        if targets[groups[i]].unique().numel() < 2:
            neighbor = 1 if i == 0 else i - 1
            groups[neighbor] = torch.cat((groups[neighbor], groups[i]))
            groups.pop(i)
            i = max(0, i - 1)
        else:
            i += 1
    total = 0.
    for indices in groups:
        loss, _ = supcon_loss(first[indices], second[indices], targets[indices], temperature=recipe["temperature"])
        total += float(loss) * len(indices)
    return total / len(targets)


def fit_stage1(
    model: ViTSupConEncoder,
    training_dataset,
    recipe: dict,
    device: torch.device,
    run: dict,
    stage1_dir: Path,
    *,
    validation_dataset=None,
    resume: bool = False,
    check_resources=None,
) -> list[dict]:
    stage1_dir = Path(stage1_dir)
    with exclusive_writer(stage1_dir / "writer.lock"):
        return _fit_stage1(model, training_dataset, recipe, device, run, stage1_dir, resume, check_resources, validation_dataset)


def _fit_stage1(model, training_dataset, recipe, device, run, stage1_dir, resume, check_resources, validation_dataset):
    s1 = recipe["stage1"]
    sampler_cfg = recipe["sampler"]
    run_id = run["paired_run"]
    torch_gen = torch.Generator().manual_seed(seed("supcon_stage1_loader", run=run_id, stream="train"))
    batch_sampler = None
    has_dynamic_shapes = hasattr(training_dataset, "shapes") and len(set(getattr(training_dataset, "shapes", ()))) > 1
    use_bucketed = hasattr(training_dataset, "shapes") and getattr(training_dataset, "operation", "E1") != "E1"
    if sampler_cfg["mode"] == "class_balanced":
        if use_bucketed:
            batch_sampler = ClassBalancedBucketBatchSampler(
                training_dataset.rows,
                training_dataset.shapes,
                classes_per_batch=sampler_cfg["classes_per_batch"],
                samples_per_class=sampler_cfg["samples_per_class"],
                run=run_id,
                prefer_distinct_sources=sampler_cfg["prefer_distinct_sources"],
                rare_class_policy=sampler_cfg["rare_class_policy"],
                drop_last=sampler_cfg["drop_last"],
            )
        else:
            batch_sampler = ClassBalancedBatchSampler(
                training_dataset.rows,
                classes_per_batch=sampler_cfg["classes_per_batch"],
                samples_per_class=sampler_cfg["samples_per_class"],
                run=run_id,
                prefer_distinct_sources=sampler_cfg["prefer_distinct_sources"],
                rare_class_policy=sampler_cfg["rare_class_policy"],
                drop_last=sampler_cfg["drop_last"],
            )
        first_epoch_batches = len(batch_sampler)
    elif use_bucketed:
        bsz = sampler_cfg["classes_per_batch"] * sampler_cfg["samples_per_class"]
        batch_sampler = training_dataset.batch_sampler(bsz)
        first_epoch_batches = len(batch_sampler)
    else:
        bsz = sampler_cfg["classes_per_batch"] * sampler_cfg["samples_per_class"]
        first_epoch_batches = len(
            DataLoader(training_dataset, batch_size=bsz, drop_last=sampler_cfg["drop_last"])
        )

    updates_per_epoch = math.ceil(first_epoch_batches / s1["accumulation"])
    optimizer, scheduler = optimizer_and_scheduler(model, s1, updates_per_epoch * horizon(s1, "epochs"))
    dtype, scaler = precision(device, s1["precision"])
    progress_path = stage1_dir / "progress.json"
    history: list[dict] = []
    status: dict = {}
    monitor = stage_monitor("vit:supcon_stage1", s1, warmup=math.ceil(s1["warmup_updates"] / updates_per_epoch))
    if any(r.partition != "known_train" for r in training_dataset.rows):
        raise ValueError("Stage 1 requires known training")
    if validation_dataset is None or any(r.partition != "known_validation" for r in validation_dataset.rows):
        raise ValueError("Stage 1 requires known validation")
    validation_dataset.epoch = 1
    validation_size = sampler_cfg["classes_per_batch"] * sampler_cfg["samples_per_class"]
    validation_loader = (DataLoader(validation_dataset, batch_sampler=validation_dataset.batch_sampler(validation_size), num_workers=s1["workers"]) if hasattr(validation_dataset, "batch_sampler") else DataLoader(validation_dataset, batch_size=validation_size, shuffle=False, num_workers=s1["workers"]))

    if resume:
        status = json.loads(progress_path.read_text(encoding="utf-8"))
        monitor.load_state(status["selection"])
        recover_best(stage_epoch_path(progress_path.parent, status["best_epoch"]),
                     progress_path.parent / "best.pt", status["best_sha256"])
        state = read_checkpoint(stage_epoch_path(stage1_dir, status["epoch"]), status["latest_sha256"])
        history = restore_stage1_checkpoint(
            state, model, optimizer, scheduler, scaler, batch_sampler, torch_gen, device, run
        )
        if state["selection"] != monitor.state:
            raise ValueError("Stage selection state disagrees with checkpoint")
        del state
        if history != status["history"]:
            raise ValueError("Stage 1 progress history disagrees with checkpoint")
    elif progress_path.exists():
        raise FileExistsError("Existing Stage 1 run requires explicit resume")

    for index in epochs(s1, len(history)):
        epoch = index + 1
        if monitor.stopped:
            break
        epoch_started = time.perf_counter()
        if check_resources is not None:
            check_resources()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training_dataset.epoch = epoch
        sampler_telemetry = None
        s1_opts = worker_loader_kwargs(
            s1["workers"], pin_memory=s1["pin_memory"], device_type=device.type,
            prefetch_factor=resolve_prefetch_factor(s1), persistent_workers=s1.get("persistent_workers"),
        )
        if batch_sampler is not None:
            if hasattr(batch_sampler, "plan_epoch"):
                sampler_telemetry = batch_sampler.plan_epoch(epoch)
            else:
                batch_sampler.set_epoch(epoch)
                sampler_telemetry = batch_sampler.utilization_report()
            loader = DataLoader(
                training_dataset,
                batch_sampler=batch_sampler,
                worker_init_fn=make_worker_init_fn(run_id, epoch),
                **s1_opts,
            )
        else:
            bsz = sampler_cfg["classes_per_batch"] * sampler_cfg["samples_per_class"]
            loader = DataLoader(
                training_dataset,
                batch_size=bsz,
                shuffle=True,
                generator=torch_gen,
                worker_init_fn=make_worker_init_fn(run_id, epoch),
                drop_last=sampler_cfg["drop_last"],
                **s1_opts,
            )
        row = train_stage1_epoch(model, loader, optimizer, scheduler, recipe, device, dtype, scaler)
        if row["updates"] != updates_per_epoch:
            raise ValueError(
                f"Stage 1 actual updates ({row['updates']}) differ from scheduled ({updates_per_epoch})"
            )
        validation_loss = validate_stage1(model, validation_loader, recipe, device, dtype)
        row.update(epoch_seconds=time.perf_counter() - epoch_started, accumulation=s1["accumulation"], effective_batch_size=validation_size * s1["accumulation"])
        improved = monitor.observe(epoch, {**row, "validation_loss": validation_loss}, limit=at_limit(s1, epoch, "epochs"))
        entry = {
            "validation_loss": validation_loss,
            "accumulation": s1["accumulation"],
            "selection": {k: v for k, v in monitor.state.items() if k != "history"},
            **row,
            "epoch": epoch,
            "global_step": epoch * updates_per_epoch,
            "sampler": sampler_telemetry,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        }
        history.append(entry)
        previous = status
        ckpt = stage_epoch_path(stage1_dir, epoch)
        sampler_state = batch_sampler.state_dict() if batch_sampler is not None else {"mode": "standard_shuffle", "epoch": epoch}
        save_stage1_checkpoint(ckpt, model, optimizer, scheduler, scaler, sampler_state, torch_gen, device, run, history, selection=monitor.state)
        actual_sha = digest(ckpt)
        previous_best = status.get("best_epoch")
        previous_best_sha = status.get("best_sha256")
        status = {
            "selection": monitor.state,
            "best_epoch": epoch if improved else previous_best,
            "best_sha256": actual_sha if improved else previous_best_sha,
            "stage": "stage1_supcon",
            "epoch": epoch,
            "latest_sha256": actual_sha,
            "encoder_tensor_sha256": state_dict_digest(model.encoder.state_dict()),
            "history": history,
        }
        write_json(progress_path, status)
        publish_checkpoint(ckpt, stage1_dir / "last.pt")
        if improved:
            publish_checkpoint(ckpt, stage1_dir / "best.pt")
        stale = previous.get("epoch")
        for obsolete in {stale, previous_best} - {None, epoch, status["best_epoch"]}:
            stage_epoch_path(stage1_dir, obsolete).unlink(missing_ok=True)
        print(json.dumps(entry, allow_nan=False), flush=True)
    recover_best(stage_epoch_path(stage1_dir, status["best_epoch"]), stage1_dir / "best.pt", status["best_sha256"])
    best_state = read_checkpoint(stage1_dir / "best.pt", status["best_sha256"])
    model.encoder.load_state_dict(best_state["encoder"], strict=True)
    model.projection_head.load_state_dict(best_state["projection_head"], strict=True)
    return history


def fit_stage2(
    probe: ViTLinearProbe,
    training_dataset,
    validation_dataset,
    recipe: dict,
    device: torch.device,
    run: dict,
    parent_stage1: dict,
    stage2_dir: Path,
    *,
    resume: bool = False,
    check_resources=None,
) -> list[dict]:
    stage2_dir = Path(stage2_dir)
    with exclusive_writer(stage2_dir / "writer.lock"):
        return _fit_stage2(
            probe, training_dataset, validation_dataset, recipe, device, run, parent_stage1, stage2_dir, resume, check_resources
        )


def _fit_stage2(probe, training_dataset, validation_dataset, recipe, device, run, parent_stage1, stage2_dir, resume, check_resources):
    s2 = recipe["stage2"]
    run_id = run["paired_run"]
    torch_gen = torch.Generator().manual_seed(seed("supcon_stage2_sampler", run=run_id, stream="train"))
    val_gen = torch.Generator().manual_seed(seed("supcon_stage2_sampler", run=run_id, stream="known_validation"))
    s2_opts = worker_loader_kwargs(
        s2["workers"], pin_memory=s2["pin_memory"], device_type=device.type,
        prefetch_factor=resolve_prefetch_factor(s2), persistent_workers=s2.get("persistent_workers"),
    )
    options = {
        "batch_size": s2["micro_batch_size"],
        "drop_last": False,
        **s2_opts,
    }
    use_bucketed_s2 = hasattr(training_dataset, "shapes") and getattr(training_dataset, "operation", "E1") != "E1"
    if use_bucketed_s2:
        train_bs = training_dataset.batch_sampler(s2["micro_batch_size"])
        val_bs = validation_dataset.batch_sampler(s2["micro_batch_size"]) if hasattr(validation_dataset, "batch_sampler") else None
        train_loader = DataLoader(
            training_dataset, batch_sampler=train_bs,
            worker_init_fn=make_worker_init_fn(run_id), **s2_opts,
        )
        val_loader = (
            DataLoader(validation_dataset, batch_sampler=val_bs,
                       worker_init_fn=make_worker_init_fn(run_id), **s2_opts)
            if val_bs is not None else DataLoader(validation_dataset, shuffle=False, generator=val_gen,
                                                  worker_init_fn=make_worker_init_fn(run_id), **options)
        )
    else:
        train_loader = DataLoader(training_dataset, shuffle=True, generator=torch_gen,
                                  worker_init_fn=make_worker_init_fn(run_id), **options)
        val_loader = DataLoader(validation_dataset, shuffle=False, generator=val_gen,
                                worker_init_fn=make_worker_init_fn(run_id), **options)

    probe.freeze_encoder()
    expected_encoder_sha = state_dict_digest(probe.encoder.state_dict())
    updates_per_epoch = math.ceil(len(train_loader) / s2["accumulation"])

    # Pass ONLY head parameters to the optimizer; encoder and projection head are excluded.
    head_module = probe.head
    optimizer, scheduler = optimizer_and_scheduler(head_module, s2, updates_per_epoch * horizon(s2, "epochs"))
    dtype, scaler = precision(device, s2["precision"])

    progress_path = stage2_dir / "progress.json"
    history: list[dict] = []
    status: dict = {}
    monitor = stage_monitor("vit:linear_probe", s2, warmup=math.ceil(s2["warmup_updates"] / updates_per_epoch))
    if resume:
        status = json.loads(progress_path.read_text(encoding="utf-8"))
        state = read_checkpoint(stage_epoch_path(stage2_dir, status["epoch"]), status["latest_sha256"])
        history = restore_stage2_checkpoint(
            state, probe, optimizer, scheduler, scaler, torch_gen, device, run, parent_stage1
        )
        if state["selection"] != status["selection"]:
            raise ValueError("Stage 2 selection state disagrees with checkpoint")
        del state
        monitor.load_state(status["selection"])
        recover_best(stage_epoch_path(progress_path.parent, status["best_epoch"]),
                     progress_path.parent / "best.pt", status["best_sha256"])
        selected = monitor.state["best_epoch"]
        if (
            history != status["history"]
            or selected != status["best_epoch"]
            or digest(stage_epoch_path(stage2_dir, selected)) != status["best_sha256"]
        ):
            raise ValueError("Stage 2 progress or best checkpoint integrity differs")
    elif progress_path.exists():
        raise FileExistsError("Existing Stage 2 run requires explicit resume")

    for index in epochs(s2, len(history)):
        epoch = index + 1
        if monitor.stopped:
            break
        epoch_started = time.perf_counter()
        if check_resources is not None:
            check_resources()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training_dataset.epoch = epoch
        row = train_stage2_epoch(
            probe, train_loader, optimizer, scheduler, recipe, device, dtype, scaler, expected_encoder_sha
        )
        if row["updates"] != updates_per_epoch:
            raise ValueError("Stage 2 actual optimizer update count differs from schedule")
        metrics = classification_validation(probe, val_loader, device)
        row.update(epoch_seconds=time.perf_counter() - epoch_started, accumulation=s2["accumulation"], effective_batch_size=s2["micro_batch_size"] * s2["accumulation"])
        previous = status
        improved = monitor.observe(epoch, {**row, **metrics}, limit=at_limit(s2, epoch, "epochs"))
        entry = {
            **row,
            "epoch": epoch,
            "global_step": epoch * updates_per_epoch,
            **metrics,
            "known_validation_top1": metrics["validation_top1"],
            "accumulation": s2["accumulation"],
            "effective_batch_size": s2["micro_batch_size"] * s2["accumulation"],
            "selection": {k: v for k, v in monitor.state.items() if k != "history"},
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        }
        history.append(entry)
        ckpt = stage_epoch_path(stage2_dir, epoch)
        save_stage2_checkpoint(ckpt, probe, optimizer, scheduler, scaler, torch_gen, device, run, parent_stage1, history, selection=monitor.state)
        actual_sha = digest(ckpt)
        status = {
            "stage": "stage2_linear_probe",
            "epoch": epoch,
            "latest_sha256": actual_sha,
            "parent_stage1": parent_stage1,
            "history": history,
            "selection": monitor.state,
            "best_epoch": epoch if improved else previous["best_epoch"],
            "best_sha256": actual_sha if improved else previous["best_sha256"],
        }
        write_json(progress_path, status)
        publish_checkpoint(ckpt, stage2_dir / "last.pt")
        if improved:
            publish_checkpoint(ckpt, stage2_dir / "best.pt")
        stale = {previous.get("epoch"), previous.get("best_epoch")} - {None, epoch, status["best_epoch"]}
        for obsolete in stale:
            stage_epoch_path(stage2_dir, obsolete).unlink(missing_ok=True)
        print(json.dumps(entry, allow_nan=False), flush=True)
    recover_best(stage_epoch_path(stage2_dir, status["best_epoch"]), stage2_dir / "best.pt", status["best_sha256"])
    best_state = read_checkpoint(stage2_dir / "best.pt", status["best_sha256"])
    probe.load_state_dict(best_state["model"], strict=True)
    return history
