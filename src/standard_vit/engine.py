"""Known-only supervised optimization with recoverable epoch boundaries."""

import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from optimization import warmup_cosine_lr_multiplier
from .repro import atomic_write, capture_rng, digest, exclusive_writer, make_worker_init_fn, restore_rng, seed, write_json


def optimizer_and_scheduler(model, recipe, total_updates):
    warmup = recipe["warmup_updates"]
    if not 0 <= warmup < total_updates:
        raise ValueError("Warmup must precede the end of the optimizer schedule")
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], betas=tuple(recipe["betas"]),
                                  weight_decay=recipe["weight_decay"])
    floor = recipe["min_lr"] / recipe["lr"]

    def multiplier(update):
        return warmup_cosine_lr_multiplier(
            update,
            total_updates,
            warmup_updates=warmup,
            min_lr_ratio=floor,
            endpoint_mode="inclusive_minus_one",
        )

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def precision(device, value):
    if value == "fp32":
        return None, None
    if value == "bf16":
        if device.type == "cpu":
            return torch.bfloat16, None
        if device.type == "cuda":
            with torch.cuda.device(device):
                if torch.cuda.is_bf16_supported(including_emulation=False):
                    return torch.bfloat16, None
    if value == "fp16" and device.type == "cuda":
        return torch.float16, torch.amp.GradScaler("cuda")
    raise ValueError(f"{value} is unavailable on {device}")


def train_epoch(model, batches, optimizer, scheduler, recipe, device, dtype, scaler, *, batch_scheduler=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    pending = pending_steps = seen = correct = updates = 0
    loss_sum = 0.0
    started = time.perf_counter()
    used_lrs = []
    effective_batches = []
    for step, batch in enumerate(batches, 1):
        labels = batch["label"].to(device, non_blocking=recipe["pin_memory"])
        images = batch["image"].to(device, non_blocking=recipe["pin_memory"])
        if labels.dtype != torch.long or labels.ndim != 1 or len(labels) == 0 or (labels < 0).any():
            raise ValueError("Training requires nonempty hard labels from the known classes")
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits = model(images)
            if logits.ndim != 2 or logits.shape[0] != len(labels) or (labels >= logits.shape[1]).any():
                raise ValueError("Training labels and logits must agree with the known class mapping")
            loss = F.cross_entropy(logits.float(), labels, reduction="sum",
                                   label_smoothing=recipe["label_smoothing"])
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite training loss")
        (loss if scaler is None else scaler.scale(loss)).backward()
        pending += len(labels)
        pending_steps += 1
        seen += len(labels)
        correct += int((logits.detach().argmax(1) == labels).sum())
        loss_sum += loss.item()
        target_accum = batch_scheduler.current_phase()["accumulation"] if batch_scheduler is not None else recipe["accumulation"]
        if pending_steps < target_accum and step != len(batches):
            continue
        if scaler is not None:
            scaler.unscale_(optimizer)
        parameters = [param for param in model.parameters() if param.grad is not None]
        if len(parameters) != sum(1 for _ in model.parameters()):
            raise ValueError("Missing gradients in the fully trainable model")
        for param in parameters:
            param.grad.div_(pending)
        norm = torch.nn.utils.clip_grad_norm_(
            parameters, recipe["gradient_clip"] or float("inf"), error_if_nonfinite=True)
        if batch_scheduler is not None:
            lr_info = batch_scheduler.apply_current_lr()
            used_lrs.append(lr_info["applied_lr"])
            effective_batches.append(lr_info["effective_batch_size"])
        else:
            used_lrs.append(optimizer.param_groups[0]["lr"])
            effective_batches.append(pending)
        if scaler is None:
            optimizer.step()
        else:
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                if batch_scheduler is not None:
                    batch_scheduler.step(pending, succeeded=False)
                raise FloatingPointError("AMP overflow interrupted the optimizer update")
        optimizer.zero_grad(set_to_none=True)
        if batch_scheduler is not None:
            batch_scheduler.step(pending, succeeded=True)
        else:
            scheduler.step()
        updates += 1
        pending = pending_steps = 0
    if not seen:
        raise ValueError("The known training cohort is empty")
    seconds = time.perf_counter() - started
    metrics = {"loss": loss_sum / seen, "training_top1": correct / seen, "samples": seen,
               "updates": updates, "train_seconds": seconds, "images_per_second": seen / seconds,
               "updates_per_second": updates / seconds, "first_lr": used_lrs[0], "last_lr": used_lrs[-1],
               "last_gradient_l2": float(norm)}
    if batch_scheduler is not None:
        metrics["effective_batch_sizes"] = sorted(set(effective_batches))
        metrics["progressive_phase_index"] = batch_scheduler.current_phase_index
    return metrics


@torch.inference_mode()
def validation_top1(model, batches, device):
    model.eval()
    correct = count = 0
    for batch in batches:
        labels = batch["label"].to(device)
        if (labels < 0).any() or any(p != "known_validation" for p in batch["partition"]):
            raise ValueError("Checkpoint selection requires known validation data")
        logits = model(batch["image"].to(device))
        if (logits.ndim != 2 or logits.shape[0] != len(labels) or (labels >= logits.shape[1]).any()
                or not logits.isfinite().all()):
            raise ValueError("Checkpoint selection requires valid class IDs and finite logits")
        correct += int((logits.argmax(-1) == labels).sum())
        count += len(labels)
    if not count:
        raise ValueError("Known validation cohort is empty")
    return correct / count


def save_checkpoint(path, model, optimizer, scheduler, scaler, sampler, device, run, history):
    state = {
        "schema": 1, "run": run, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng(device, sampler), "epoch": history[-1]["epoch"],
        "step": history[-1]["global_step"], "history": history,
    }
    atomic_write(path, lambda target: torch.save(state, target))


def read_checkpoint(path, sha256):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("Checkpoint SHA-256 mismatch")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


def restore_checkpoint(state, model, optimizer, scheduler, scaler, sampler, device, run):
    if (state["schema"] != 1 or state["run"] != run or state["epoch"] != len(state["history"])
            or state["step"] != state["history"][-1]["global_step"]):
        raise ValueError("Checkpoint provenance, progress or inputs differ")
    if (state["scaler"] is None) != (scaler is None):
        raise ValueError("Checkpoint precision differs")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"], sampler, device)
    return state["history"]


def epoch_path(output, epoch):
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Invalid checkpoint epoch")
    return Path(output) / f"epoch-{epoch:06}.pt"


def fit(model, training, validation, recipe, device, run, output, *, resume=False, check_resources=None):
    output = Path(output)
    with exclusive_writer(output / "writer.lock"):
        return _fit(model, training, validation, recipe, device, run, output, resume, check_resources)


def _fit(model, training, validation, recipe, device, run, output, resume, check_resources):
    run_id = run["paired_run"]
    sampler = torch.Generator().manual_seed(seed("sampler", run=run_id, stream="train"))
    validation_rng = torch.Generator().manual_seed(seed("sampler", run=run_id, stream="known_validation"))
    from experiments.dataloader import resolve_prefetch_factor, worker_loader_kwargs

    loader_opts = worker_loader_kwargs(
        recipe["workers"], pin_memory=recipe["pin_memory"], device_type=device.type,
        prefetch_factor=resolve_prefetch_factor(recipe), persistent_workers=recipe.get("persistent_workers"),
    )
    options = {"batch_size": recipe["micro_batch_size"], "drop_last": False, **loader_opts}
    train = DataLoader(training, shuffle=True, generator=sampler,
                       worker_init_fn=make_worker_init_fn(run_id), **options)
    val = DataLoader(validation, shuffle=False, generator=validation_rng,
                     worker_init_fn=make_worker_init_fn(run_id), **options)
    updates = math.ceil(len(train) / recipe["accumulation"])
    optimizer, scheduler = optimizer_and_scheduler(model, recipe, updates * recipe["epochs"])
    dtype, scaler = precision(device, recipe["precision"])
    progress = output / "progress.json"
    history = []
    status = {}
    if resume:
        status = json.loads(progress.read_text(encoding="utf-8"))
        state = read_checkpoint(epoch_path(output, status["epoch"]), status["latest_sha256"])
        history = restore_checkpoint(state, model, optimizer, scheduler, scaler, sampler, device, run)
        del state
        selected = max(history, key=lambda row: row["known_validation_top1"])["epoch"]
        if (history != status["history"] or selected != status["best_epoch"]
                or digest(epoch_path(output, selected)) != status["best_sha256"]):
            raise ValueError("Run progress or best checkpoint integrity differs")
    elif progress.exists():
        raise FileExistsError("Existing run requires explicit resume")

    for epoch in range(len(history) + 1, recipe["epochs"] + 1):
        if check_resources is not None:
            check_resources()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training.epoch = epoch
        row = train_epoch(model, train, optimizer, scheduler, recipe, device, dtype, scaler)
        if row["updates"] != updates:
            raise ValueError("Actual optimizer update count differs from the schedule")
        score = validation_top1(model, val, device)
        previous = status
        improved = score > max((row["known_validation_top1"] for row in history), default=-1.0)
        history.append({**row, "epoch": epoch, "global_step": epoch * updates, "known_validation_top1": score,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})
        checkpoint = epoch_path(output, epoch)
        save_checkpoint(checkpoint, model, optimizer, scheduler, scaler, sampler, device, run, history)
        actual = digest(checkpoint)
        status = {"epoch": epoch, "latest_sha256": actual, "history": history,
                  "best_epoch": epoch if improved else previous["best_epoch"],
                  "best_sha256": actual if improved else previous["best_sha256"]}
        write_json(progress, status)
        # Retain both durable checkpoints until the new progress record is committed.
        stale = {previous.get("epoch"), previous.get("best_epoch")} - {None, epoch, status["best_epoch"]}
        for obsolete in stale:
            epoch_path(output, obsolete).unlink(missing_ok=True)
        print(json.dumps(history[-1], allow_nan=False), flush=True)
    return history
