"""Single-device FCMAE and cross-entropy stages with restartable AdamW."""

from collections import Counter
from contextlib import nullcontext
from collections.abc import Iterator
import math
from pathlib import Path
import subprocess
import time

import timm
from timm.optim import param_groups_weight_decay
import torch
from torch.nn import functional as F

from experiments.q8 import at_limit, completed, early_only, horizon
from experiments.checkpointing import recover_best, stage_monitor, classification_validation, publish_checkpoint
from dinov3.trainer import environment, precision
from models import build_convnextv2_base
from optimization import warmup_cosine_lr_multiplier
from standard_vit.model import tensor_digest
from standard_vit.repro import (
    atomic_write, bind_initialization, capture_rng, digest, initialize_rng, restore_rng, seed, write_json,
)

from .config import loss_settings, require_budget
from .data import epoch_groups, evaluation_batches, loader
from .fcmae import (
    FCMAE, patch_grid, patchify, random_mask, reconstruction_loss_terms, spatial_mask,
    transfer_encoder, weighted_reconstruction_terms,
)

CHECKPOINT_FORMAT = "osr-convnextv2-v2"


def recipe_checkpoint_format(recipe):
    return CHECKPOINT_FORMAT


def latest(directory, *, record=None):
    import json

    pointer = directory / "latest.json"
    if record is None:
        record = json.loads(pointer.read_text(encoding="utf-8"))
    slot = record["slot"]
    if type(slot) is not int or slot not in (0, 1):
        raise ValueError(f"Invalid checkpoint pointer: {pointer}")
    path = directory / f"state-{slot}.pt"
    if digest(path) != record["sha256"]:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
    return path, record


def read_checkpoint(directory, identity, *, complete=False, checkpoint_format=CHECKPOINT_FORMAT, record=None):
    path, record = latest(directory, record=record)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] != checkpoint_format or state["identity"] != identity:
        raise ValueError(f"Checkpoint condition, data, recipe or stage mismatch: {path}")
    if complete and not completed(identity["recipe"][identity["stage"]], state, state["progress"]["optimizer_steps"], "steps"):
        raise ValueError(f"Complete {identity['stage']} before using its checkpoint")
    return state, record


def read_best(directory, identity):
    state, _ = read_checkpoint(directory, identity, complete=True)
    record = state["best_checkpoint"]
    if digest(directory / "best.pt") != record["sha256"]:
        raise ValueError("Missing or corrupt best checkpoint")
    return read_checkpoint(directory / "best", identity, record=record)


def save_checkpoint(directory, identity, step, previous, *, checkpoint_format=CHECKPOINT_FORMAT, **state):
    slot = 0 if previous is None else 1 - previous["slot"]
    path = directory / f"state-{slot}.pt"
    atomic_write(path, lambda stream: torch.save(
        {"format": checkpoint_format, "identity": identity, **state}, stream))
    publish_checkpoint(path, directory / "last.pt")
    record = {"slot": slot, "path": path.name, "sha256": digest(path), "optimizer_steps": step}
    write_json(directory / "latest.json", record)
    return record


def stage_identity(base, stage, *, parent=None):
    return {**base, "stage": stage, "pretrain_sha256": parent}


def build_model(config, classes, stage):
    classifier = build_convnextv2_base(classes, drop_path_rate=config[stage]["drop_path"])
    if stage == "pretrain":
        return FCMAE(classifier.encoder, mask_ratio=config["fcmae"]["mask_ratio"],
                     norm_pix_loss=config["fcmae"]["norm_pix_loss"])
    return classifier


def setup_model(root, base, stage, *, resume=False):
    checkpoint = transfer = None
    classes = len(base["class_to_index"])
    model = build_model(base["recipe"], classes, stage)
    initialization = tensor_digest(model)
    if stage == "finetune":
        identity = stage_identity(base, "pretrain")
        checkpoint, record = read_best(root / "pretrain", identity)
        if not resume:
            transfer = transfer_encoder(model, checkpoint["model"])
        return model, stage_identity(base, stage, parent=record["sha256"]), transfer, initialization
    return model, stage_identity(base, stage), transfer, initialization


def mask_batch(batch, ratio, *, epoch=None):
    valid = batch["valid"]
    grid = patch_grid(*valid.shape[-2:])
    eligible = patchify(valid).any(-1).reshape(len(valid), *grid)
    hidden = torch.cat([
        random_mask(eligible[i:i + 1], ratio, generator=torch.Generator().manual_seed(seed(
            "convnextv2_mask", source=source, instance=instance, epoch=epoch,
            stream="train" if epoch is not None else "validation",
        )))
        for i, (source, instance) in enumerate(zip(batch["source_image_id"], batch["instance_id"], strict=True))
    ])
    return hidden, int((eligible & hidden).sum())


def mask_coverage(batch, hidden):
    valid = batch["valid"]
    hidden_pixels = spatial_mask(hidden, 32)
    scored = valid & hidden_pixels
    stats = {
        "sample_exposures": len(valid),
        "eligible_patches": int(patchify(valid).any(-1).sum()),
        "masked_eligible_patches": int(patchify(scored).any(-1).sum()),
        "masked_valid_pixels": int(scored.sum()),
        "artificial_padding_pixels": int((~valid).sum()),
        "hidden_artificial_padding_pixels": int((hidden_pixels & ~valid).sum()),
        "input_pixels": valid.numel(),
    }
    if "foreground_mask" in batch:
        covered = scored & batch["has_segment"][:, None, None, None]
        foreground = covered & batch["foreground_mask"]
        stats.update(
            samples_with_masks=int(batch["has_segment"].sum()),
            masked_pixels_with_masks=int(covered.sum()),
            masked_foreground_pixels=int(foreground.sum()),
            masked_background_pixels=int((covered & ~batch["foreground_mask"]).sum()),
            samples_without_masked_foreground=int((batch["has_segment"] & ~foreground.flatten(1).any(1)).sum()),
        )
    return stats


def summarize_coverage(stats):
    covered = stats.get("masked_pixels_with_masks", 0)
    return {
        **stats, "foreground_coverage_among_masked_pixels": stats["masked_foreground_pixels"] / covered
        if covered else None,
        "artificial_padding_fraction": stats["artificial_padding_pixels"] / stats["input_pixels"],
    }


def batch_terms(model, batch, device, stage, hidden=None, *, objective=None):
    images = batch["image"].to(device, non_blocking=True)
    if stage == "pretrain":
        valid = batch["valid"].to(device, non_blocking=True)
        prediction, hidden = model(images, hidden=hidden.to(device), valid=valid)
        if objective and objective["reconstruction_loss"] == "foreground_weighted":
            if not bool(batch["has_segment"].all()):
                raise ValueError("Foreground reconstruction requires a verified mask for each sample")
            foreground = batch["foreground_mask"].to(device, non_blocking=True)
            numerator, count = weighted_reconstruction_terms(
                images, prediction, hidden, valid, foreground, model.norm_pix_loss,
                background_weight=objective["background_weight"], target_normalization=objective["target_normalization"],
            )
            return numerator, count, None
        numerator, count = reconstruction_loss_terms(images, prediction, hidden, valid, model.norm_pix_loss)
        return numerator, count, None
    labels = batch["label"].to(device, non_blocking=True)
    logits = model(images).float()
    return F.cross_entropy(logits, labels, reduction="sum"), len(labels), (logits.argmax(1) == labels).sum()


@torch.inference_mode()
def validate(model, dataset, runtime, device, stage, amp_dtype, *, objective=None):
    if stage == "finetune":
        return classification_validation(model, loader(dataset, evaluation_batches(dataset, runtime["micro_batch_size"]), runtime, device), device, dtype=amp_dtype)
    model.eval()
    total = numerator = hits = 0
    coverage = Counter()
    batches = evaluation_batches(dataset, runtime["micro_batch_size"])
    for batch in loader(dataset, batches, runtime, device):
        hidden = mask_batch(batch, model.mask_ratio)[0] if stage == "pretrain" else None
        if hidden is not None:
            coverage.update(mask_coverage(batch, hidden))
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            value, count, correct = batch_terms(model, batch, device, stage, hidden, objective=objective)
        numerator += float(value)
        total += float(count) if stage == "pretrain" else count
        if correct is not None:
            hits += int(correct)
    if not total or not math.isfinite(numerator):
        raise ValueError(f"Known validation must produce a nonempty, finite objective. Mask coverage: {dict(coverage)}")
    return {"validation_loss": numerator / total, "validation_units": total, **(
        {"validation_top1": hits / total} if stage == "finetune" else {
            "validation_mask_coverage": summarize_coverage(coverage), "validation_reconstruction_denominator": total,
        }
    )}


def learning_rate_multiplier(step, opts):
    return warmup_cosine_lr_multiplier(
        step,
        horizon(opts, "steps"),
        warmup_updates=opts["warmup_steps"],
        min_lr_ratio=opts["min_lr"] / opts["lr"],
        endpoint_mode="inclusive_minus_one",
    )


def optimizer_update(model, batches, optimizer, scaler, device, stage, amp_dtype, clip, epoch,
                     *, restore_buffers_on_overflow=False, objective=None, coverage=None,
                     batch_context=None, loss_denominator=None, stats_out=None):
    count = sum(len(batch["image"]) for batch in batches)
    if stage == "pretrain":
        masks = [mask_batch(batch, model.mask_ratio, epoch=epoch)[0] for batch in batches]
        stats = Counter()
        for batch, mask in zip(batches, masks, strict=True):
            stats.update(mask_coverage(batch, mask))
        if objective and objective["reconstruction_loss"] == "foreground_weighted":
            if stats["samples_with_masks"] != stats["sample_exposures"]:
                raise ValueError("Foreground reconstruction requires a verified mask for each sample")
            count = (stats["masked_foreground_pixels"]
                     + objective["background_weight"] * stats["masked_background_pixels"])
        else:
            count = stats["masked_eligible_patches"]
    else:
        masks = [None] * len(batches)
        if not count:
            raise ValueError("Training update requires at least one sample")
    if not count:
        ids = [iid for batch in batches for iid in batch["instance_id"]]
        raise ValueError(f"Zero effective reconstruction weight at epoch {epoch} for instances {ids}. "
                         f"Mask coverage: {dict(stats)}. No update was performed. Review mask coverage and batch budget.")
    buffers = []
    if restore_buffers_on_overflow and scaler.is_enabled():
        buffers = [(buffer, buffer.detach().clone()) for buffer in model.buffers()]
    # Replay the same gradient accumulation group if FP16 gradients overflow.
    retries = 0
    for _ in range(16):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        correct = 0
        for batch, mask in zip(batches, masks, strict=True):
            with (batch_context(model, batch) if batch_context else nullcontext(),
                  torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None)):
                numerator, _, hits = batch_terms(model, batch, device, stage, mask, objective=objective)
            if hits is not None:
                correct += int(hits)
            value = float(numerator.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite {stage} objective")
            total += value
            scaler.scale(numerator / (count if loss_denominator is None else loss_denominator)).backward()
        scale = scaler.get_scale()
        grad_norm = None
        if clip:
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=not scaler.is_enabled())
            if not bool(norm.isfinite()):
                retries += 1
                scaler.update(new_scale=scaler.get_scale() * 0.5)
                for buffer, initial in buffers:
                    buffer.copy_(initial)
                continue
            grad_norm = float(norm.detach())
        elif not scaler.is_enabled():
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            norm = torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
            grad_norm = float(norm.detach())
        elif stats_out is not None:
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            scaled_norm = float(torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=False).detach())
            if scale > 0 and math.isfinite(scaled_norm):
                grad_norm = scaled_norm / scale
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            optimizer.zero_grad(set_to_none=True)
            if coverage is not None and stage == "pretrain":
                coverage.update(stats)
            if stats_out is not None:
                stats_out["correct"] = correct
                stats_out["overflow_retries"] = retries
                stats_out["attempts"] = retries + 1
                stats_out["grad_norm"] = grad_norm if grad_norm is not None and math.isfinite(grad_norm) else None
            return total / count, count
        retries += 1
        for buffer, initial in buffers:
            buffer.copy_(initial)
    raise FloatingPointError(f"{stage} exceeded the retry budget for nonfinite FP16 updates")


def git_head():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
    ).strip()


def fit(train, validation, root, base, stage, device, *, resume=False, report=print):
    config = base["recipe"]
    require_budget(config, stage)
    objective = loss_settings(config)
    checkpoint_format = recipe_checkpoint_format(config)
    runtime, opts = config["runtime"], config[stage]
    if (not len(validation) or not len(train)
            or any(row.partition != "known_train" or row.label < 0 for row in train.rows)
            or any(row.partition not in ({"known_validation"} if stage == "pretrain" else {"known_validation", "unknown_validation"}) or (row.partition == "known_validation") != (row.label >= 0) for row in validation.rows)):
        raise ValueError("Require exclusively known training and known validation data in each respective loader")
    directory = root / stage
    if resume != (directory / "latest.json").is_file():
        raise ValueError("An existing stage requires --resume, and --resume requires latest.json")
    initialize_rng(f"convnextv2:{stage}", device)
    model, identity, transfer, initialization = setup_model(root, base, stage, resume=resume)
    model.to(device)
    amp_dtype = precision(device, runtime["precision"])
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    groups = param_groups_weight_decay(model, weight_decay=opts["weight_decay"])
    optimizer = torch.optim.AdamW(groups, lr=opts["lr"], betas=(0.9, 0.95 if stage == "pretrain" else 0.999),
                                  foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_multiplier(step, opts))
    sampler = torch.Generator()
    effective = runtime["micro_batch_size"] * runtime["accumulation"]
    per_epoch = len(train) // effective
    if not per_epoch:
        raise ValueError("Known training sample count is below the effective batch size")
    budget = {
        "updates_per_epoch": per_epoch, "effective_batch_size": effective,
        "dropped_tail_per_epoch": len(train) % effective,
    }
    if early_only(opts):
        budget.update(stopping_mode=opts["stopping_mode"], schedule_steps=opts["schedule_steps"])
    else:
        budget.update(optimizer_steps=opts["steps"], full_epochs=opts["steps"] // per_epoch,
                      additional_updates=opts["steps"] % per_epoch, planned_sample_exposures=opts["steps"] * effective)
    current_environment = {**environment(device), "timm": timm.__version__}
    provenance = {"git_commit": git_head(), "environment": current_environment,
                  "scratch_initialization_sha256": initialization}
    progress = {"optimizer_steps": 0, "epoch": 0, "update_in_epoch": 0, "sample_exposures": 0}
    record = best_record = None
    monitor = stage_monitor(
        "convnextv2:finetune" if stage == "finetune" else "convnextv2:fcmae_pretrain", opts,
        warmup=math.ceil(opts["warmup_steps"] / per_epoch),
    )
    if resume:
        state, record = read_checkpoint(directory, identity, checkpoint_format=checkpoint_format)
        saved_environment = state["provenance"]["environment"]
        keys = ("device", "python", "torch", "torchvision", "timm", "cuda_runtime", "gpu")
        saved = state["provenance"]
        if (any(current_environment.get(key) != saved_environment.get(key) for key in keys)
                or saved["git_commit"] != provenance["git_commit"]
                or saved.get("scratch_initialization_sha256") != initialization):
            raise ValueError("For deterministic resume use the original code, software, device and scratch initialization")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], sampler, device)
        progress, transfer, provenance = state["progress"], state["encoder_transfer"], state["provenance"]
        monitor.load_state(state["selection"])
        best_record = state["best_checkpoint"]
        if best_record is not None:
            recover_best(directory / "best" / best_record["path"], directory / "best.pt", best_record["sha256"])
        del state
    bind_initialization(root.parent / f"{directory.name}-initialization", initialization)
    report({"stage": stage, "budget": budget, "environment": current_environment, "encoder_transfer": transfer})
    train_numerator = train_units = train_correct = epoch_seconds = 0
    train_coverage = Counter()
    if resume:
        saved, _ = read_checkpoint(directory, identity, checkpoint_format=checkpoint_format)
        train_numerator, train_units, train_correct, epoch_seconds, coverage = saved["epoch_accumulators"]
        train_coverage.update(coverage)
        del saved
    while not monitor.stopped and not at_limit(opts, progress["optimizer_steps"], "steps"):
        epoch = progress["epoch"]
        train.epoch = epoch
        epoch_plan = epoch_groups(train, runtime, epoch, sampler)[progress["update_in_epoch"]:]
        batches: Iterator = iter(loader(train, [batch for group in epoch_plan for batch in group], runtime, device))
        for group in epoch_plan:
            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            lr = scheduler.get_last_lr()[0]
            update_stats = {}
            loss, units = optimizer_update(model, [next(batches) for _ in group], optimizer, scaler,
                                           device, stage, amp_dtype, opts["gradient_clip"], epoch,
                                           objective=objective, coverage=train_coverage, stats_out=update_stats)
            train_correct += update_stats["correct"]
            train_numerator += loss * units
            train_units += units
            scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            epoch_seconds += elapsed
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            progress["optimizer_steps"] += 1
            progress["sample_exposures"] += effective
            progress["update_in_epoch"] += 1
            end_epoch = progress["update_in_epoch"] == per_epoch
            step = progress["optimizer_steps"]
            if end_epoch:
                progress.update(epoch=epoch + 1, update_in_epoch=0)
            if end_epoch or at_limit(opts, step, "steps") or step % runtime["checkpoint_every"] == 0:
                boundary = end_epoch or at_limit(opts, step, "steps")
                metrics = validate(model, validation, runtime, device, stage, amp_dtype, objective=objective) if boundary else {}
                if stage == "pretrain":
                    metrics.update(**objective, train_reconstruction_denominator=train_units,
                                   train_mask_coverage=summarize_coverage(train_coverage))
                metrics.update(train_loss=train_numerator / train_units, train_units=train_units, learning_rate=lr,
                               train_images_per_second=effective / elapsed, peak_gpu_allocated_bytes=peak,
                               train_top1=train_correct / train_units if stage == "finetune" else None,
                               effective_batch_size=effective, accumulation=runtime["accumulation"], epoch_seconds=epoch_seconds)
                if boundary:
                    if monitor.observe(epoch + 1, metrics, limit=at_limit(opts, step, "steps")):
                        best_record = save_checkpoint(directory / "best", identity, step, best_record,
                            model=model.state_dict(), metrics=metrics, selection=monitor.state,
                            progress=progress, checkpoint_format=checkpoint_format)
                        publish_checkpoint(directory / "best" / f"state-{best_record['slot']}.pt", directory / "best.pt")
                record = save_checkpoint(
                    directory, identity, step, record, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), progress=progress,
                    rng=capture_rng(device, sampler), provenance=provenance, budget=budget,
                    encoder_transfer=transfer, metrics=metrics, checkpoint_format=checkpoint_format,
                    selection=monitor.state, best_checkpoint=best_record,
                    epoch_accumulators=(0, 0, 0, 0, {}) if boundary else (train_numerator, train_units, train_correct, epoch_seconds, dict(train_coverage)),
                )
                report({**progress, **metrics, "checkpoint_sha256": record["sha256"]})
                if boundary:
                    train_numerator = train_units = train_correct = epoch_seconds = 0
                    train_coverage.clear()
            if at_limit(opts, step, "steps") or monitor.stopped:
                break
    best_state, _ = read_best(directory, identity)
    model.load_state_dict(best_state["model"], strict=True)
    return record
