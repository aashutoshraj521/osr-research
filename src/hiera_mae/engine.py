"""Two-stage Hiera-Base MAE pretraining and end-to-end fine-tuning engine.

Separate checkpoint namespaces:
- `<output>/stage1/epoch-XXXXXX.pt` + `progress.json`
- `<output>/stage2/epoch-XXXXXX.pt` + `progress.json`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.hiera import HieraBase224Classifier
from experiments.q8 import at_limit, completed, epochs, horizon
from experiments.checkpointing import recover_best, stage_monitor, classification_validation, publish_checkpoint
from experiments.dataloader import SharedEpoch, resolve_prefetch_factor, worker_loader_kwargs
from standard_vit.engine import optimizer_and_scheduler, precision, read_checkpoint, validation_top1
from standard_vit.repro import atomic_write, capture_rng, digest, exclusive_writer, make_worker_init_fn, restore_rng, seed, write_json

from .masking import compute_padding_aware_mae_loss
from .model import HieraSparseMAE, state_dict_digest


def stage_epoch_path(stage_dir: Path, epoch: int) -> Path:
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Invalid checkpoint epoch")
    return Path(stage_dir) / f"epoch-{epoch:06}.pt"


def save_stage1_checkpoint(
    path: Path,
    model: HieraSparseMAE,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler,
    sampler_rng: torch.Generator,
    device: torch.device,
    run: dict,
    history: list[dict],
    *, selection=None,
) -> None:
    enc_state = model.encoder_state_dict()
    dec_state = model.decoder_state_dict()
    enc_norm = {
        f"encoder_norm.{suffix}": getattr(model.encoder_norm, suffix).detach().cpu()
        for suffix in ("weight", "bias")
    }
    state = {
        "schema": 1,
        "stage": "stage1_mae",
        "run": run,
        "encoder": enc_state,
        "encoder_norm": enc_norm,
        "decoder": dec_state,
        "encoder_tensor_sha256": state_dict_digest(enc_state),
        "decoder_tensor_sha256": state_dict_digest(dec_state),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng(device, sampler_rng),
        "epoch": history[-1]["epoch"],
        "step": history[-1]["global_step"],
        "history": history,
        "selection": selection,
    }
    atomic_write(path, lambda target: torch.save(state, target))


def restore_stage1_checkpoint(
    state: dict,
    model: HieraSparseMAE,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler,
    sampler_rng: torch.Generator,
    device: torch.device,
    run: dict,
) -> list[dict]:
    if (
        state.get("schema") != 1
        or state.get("stage") != "stage1_mae"
        or state.get("run") != run
        or state.get("epoch") != len(state.get("history", []))
        or state.get("step") != state["history"][-1]["global_step"]
    ):
        raise ValueError("Stage 1 MAE checkpoint provenance or progress mismatch")
    if (state.get("scaler") is None) != (scaler is None):
        raise ValueError("Stage 1 MAE checkpoint precision differs")
    model.load_state_dict(
        {**{f"encoder.{k}": v for k, v in state["encoder"].items()}, **state["decoder"]},
        strict=True,
    )
    if state_dict_digest(model.encoder.state_dict()) != state.get("encoder_tensor_sha256"):
        raise ValueError("Stage 1 encoder tensor digest mismatch")
    if state_dict_digest(model.decoder_state_dict()) != state.get("decoder_tensor_sha256"):
        raise ValueError("Stage 1 decoder tensor digest mismatch")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"], sampler_rng, device)
    return state["history"]


def verify_stage1_artifact(stage1_dir: Path, expected_run: dict, *, require_complete: bool = True) -> tuple[Path, str, dict]:
    stage1_dir = Path(stage1_dir)
    progress_path = stage1_dir / "progress.json"
    if not progress_path.is_file():
        raise FileNotFoundError(f"Missing Stage 1 MAE progress record: {progress_path}")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    history = progress.get("history", [])
    stage = expected_run["recipe"]["stage1"]
    expected_epochs = horizon(stage, "epochs")
    if not history or [row["epoch"] for row in history] != list(range(1, progress["epoch"] + 1)):
        raise ValueError("Stage 1 MAE progress history is incomplete or malformed")
    if require_complete and not completed(stage, progress, progress["epoch"], "epochs"):
        raise ValueError(
            f"Stage 1 MAE is incomplete ({progress['epoch']}/{expected_epochs} epochs); "
            "Stage 2 fine-tuning requires a completed Stage 1 run"
        )
    if progress.get("selection") and progress["best_epoch"] != progress["selection"]["best_epoch"]:
        raise ValueError("Stage 1 best epoch disagrees with selection")
    ckpt_path = stage1_dir / "best.pt"
    ckpt_sha = progress["best_sha256"]
    state = read_checkpoint(ckpt_path, ckpt_sha)
    if (
        state.get("schema") != 1
        or state.get("stage") != "stage1_mae"
        or state.get("run") != expected_run
        or state.get("epoch") != progress["best_epoch"]
        or state.get("history") != history[:progress["best_epoch"]]
    ):
        raise ValueError("Stage 1 MAE checkpoint identity differs from expected Stage 2 parent")
    if state_dict_digest(state["encoder"]) != state.get("encoder_tensor_sha256"):
        raise ValueError("Stage 1 MAE encoder tensor digest failed verification")
    return ckpt_path, ckpt_sha, state


def train_stage1_epoch(
    model: HieraSparseMAE,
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
    """Run one sparse Hiera MAE epoch with padding-aware FP32 reconstruction loss."""
    s1 = recipe["stage1"]
    accumulation = int(s1["accumulation"])
    pin = bool(s1["pin_memory"])
    pred_stride = int(recipe["pred_stride"])
    norm_targets = bool(recipe["normalize_targets"])
    var_eps = float(recipe["target_var_eps"])

    model.train()
    optimizer.zero_grad(set_to_none=True)

    pending_units = 0
    pending_exposures = 0
    pending_steps = 0
    total_samples = 0
    total_eligible_units = 0
    total_skipped_empty = 0
    total_zero_var = 0
    loss_weighted_sum = 0.0
    fg_mse_sum = 0.0
    fg_mse_cnt = 0
    bg_mse_sum = 0.0
    bg_mse_cnt = 0
    fg_frac_sum = 0.0
    fg_frac_cnt = 0
    bg_only_units_total = 0
    updates = 0
    used_lrs: list[float] = []
    last_norm = 0.0
    started = time.perf_counter()

    all_params = list(model.parameters())
    total_batches = len(batches)
    if total_batches == 0:
        raise ValueError("Stage 1 MAE training batch schedule is empty")

    for step, batch in enumerate(batches, 1):
        images = batch["image"].to(device, non_blocking=pin)
        valid_mask = batch["valid_mask"].to(device, non_blocking=pin)
        keep_mask = batch["keep_mask"].to(device, non_blocking=pin)
        fg_mask = batch["fg_mask"].to(device, non_blocking=pin) if "fg_mask" in batch else None
        bsz = int(images.shape[0])

        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            out = model(images, keep_mask)
            pred = out["pred"]
            pred_keep_mask = out["pred_keep_mask"]

        loss, diag = compute_padding_aware_mae_loss(
            images,
            pred,
            pred_keep_mask,
            valid_mask,
            pred_stride=pred_stride,
            normalize_targets=norm_targets,
            var_eps=var_eps,
            fg_mask=fg_mask,
        )
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite Stage 1 MAE loss")

        elig = int(diag["eligible_hidden_units"])
        weighted = loss * elig
        (weighted if scaler is None else scaler.scale(weighted)).backward()

        pending_units += elig
        pending_exposures += bsz
        pending_steps += 1
        total_samples += bsz
        total_eligible_units += elig
        total_skipped_empty += int(diag["skipped_empty_padded_units"])
        total_zero_var += int(diag["zero_variance_units"])
        loss_weighted_sum += float(diag["loss"]) * elig
        if diag["fg_only_mse"] is not None:
            fg_mse_sum += float(diag["fg_only_mse"]) * elig
            fg_mse_cnt += elig
        if diag["bg_only_mse"] is not None:
            bg_mse_sum += float(diag["bg_only_mse"]) * elig
            bg_mse_cnt += elig
        if diag["masked_fg_fraction"] is not None:
            fg_frac_sum += float(diag["masked_fg_fraction"]) * elig
            fg_frac_cnt += elig
            bg_only_units_total += int(diag["bg_only_masked_units"])

        target_accum = batch_scheduler.current_phase()["accumulation"] if batch_scheduler is not None else accumulation
        if pending_steps < target_accum and step != total_batches:
            continue

        if scaler is not None:
            scaler.unscale_(optimizer)
        grads = [p for p in all_params if p.grad is not None]
        if len(grads) != len(all_params):
            raise ValueError(f"Missing gradients in Stage 1 MAE model ({len(grads)}/{len(all_params)})")
        for p in grads:
            p.grad.div_(pending_units)
        norm = torch.nn.utils.clip_grad_norm_(
            grads,
            s1["gradient_clip"] or float("inf"),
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
                    batch_scheduler.step(pending_exposures, succeeded=False)
                raise FloatingPointError("AMP overflow interrupted Stage 1 MAE update")
        optimizer.zero_grad(set_to_none=True)
        if batch_scheduler is not None:
            batch_scheduler.step(pending_exposures, succeeded=True)
        else:
            scheduler.step()
        updates += 1
        pending_units = 0
        pending_exposures = 0
        pending_steps = 0

    seconds = time.perf_counter() - started
    return {
        "loss": loss_weighted_sum / total_eligible_units,
        "samples": total_samples,
        "updates": updates,
        "eligible_hidden_units": total_eligible_units,
        "skipped_empty_padded_units": total_skipped_empty,
        "zero_variance_units": total_zero_var,
        "fg_only_mse": (fg_mse_sum / fg_mse_cnt) if fg_mse_cnt else None,
        "bg_only_mse": (bg_mse_sum / bg_mse_cnt) if bg_mse_cnt else None,
        "masked_fg_fraction": (fg_frac_sum / fg_frac_cnt) if fg_frac_cnt else None,
        "bg_only_masked_units": bg_only_units_total if fg_frac_cnt else None,
        "train_seconds": seconds,
        "images_per_second": total_samples / max(seconds, 1e-12),
        "updates_per_second": updates / max(seconds, 1e-12),
        "first_lr": used_lrs[0],
        "last_lr": used_lrs[-1],
        "last_gradient_l2": last_norm,
    }


def save_stage2_checkpoint(
    path: Path,
    classifier: HieraBase224Classifier,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler,
    sampler_rng: torch.Generator,
    device: torch.device,
    run: dict,
    parent_stage1: dict,
    history: list[dict],
    *, selection=None,
) -> None:
    model_state = {k: v.detach().cpu() for k, v in classifier.state_dict().items()}
    state = {
        "schema": 1,
        "stage": "stage2_finetune",
        "run": run,
        "parent_stage1": parent_stage1,
        "model": model_state,
        "model_tensor_sha256": state_dict_digest(model_state),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng(device, sampler_rng),
        "epoch": history[-1]["epoch"],
        "step": history[-1]["global_step"],
        "history": history,
        "selection": selection,
    }
    atomic_write(path, lambda target: torch.save(state, target))


def restore_stage2_checkpoint(
    state: dict,
    classifier: HieraBase224Classifier,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler,
    sampler_rng: torch.Generator,
    device: torch.device,
    run: dict,
    parent_stage1: dict,
) -> list[dict]:
    if (
        state.get("schema") != 1
        or state.get("stage") != "stage2_finetune"
        or state.get("run") != run
        or state.get("parent_stage1") != parent_stage1
        or state.get("epoch") != len(state.get("history", []))
        or state.get("step") != state["history"][-1]["global_step"]
    ):
        raise ValueError("Stage 2 Hiera fine-tune checkpoint provenance or parent Stage 1 link differs")
    if (state.get("scaler") is None) != (scaler is None):
        raise ValueError("Stage 2 checkpoint precision differs")
    classifier.load_state_dict(state["model"], strict=True)
    if state_dict_digest(classifier.state_dict()) != state.get("model_tensor_sha256"):
        raise ValueError("Stage 2 model tensor digest mismatch")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"], sampler_rng, device)
    return state["history"]


def train_stage2_epoch(
    classifier: HieraBase224Classifier,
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
    """End-to-end supervised fine-tuning of ALL Hiera stages + classification head."""
    s2 = recipe["stage2"]
    accumulation = int(s2["accumulation"])
    pin = bool(s2["pin_memory"])

    classifier.train()
    classifier.requires_grad_(True)
    optimizer.zero_grad(set_to_none=True)

    all_params = list(classifier.parameters())
    pending = pending_steps = seen = correct = updates = 0
    loss_sum = 0.0
    used_lrs: list[float] = []
    last_norm = 0.0
    started = time.perf_counter()

    total_batches = len(batches)
    if total_batches == 0:
        raise ValueError("Stage 2 fine-tuning batch schedule is empty")

    for step, batch in enumerate(batches, 1):
        images = batch["image"].to(device, non_blocking=pin)
        labels = batch["label"].to(device, non_blocking=pin)
        if labels.dtype != torch.long or labels.ndim != 1 or len(labels) == 0 or (labels < 0).any():
            raise ValueError("Stage 2 requires nonempty hard known-class labels")
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits = classifier(images)
            if logits.ndim != 2 or logits.shape[0] != len(labels) or (labels >= logits.shape[1]).any():
                raise ValueError("Stage 2 logits and labels disagree with known-class mapping K")
            loss = F.cross_entropy(
                logits.float(),
                labels,
                reduction="sum",
                label_smoothing=float(s2["label_smoothing"]),
            )
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite Stage 2 fine-tuning loss")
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
        grads = [p for p in all_params if p.grad is not None]
        if len(grads) != len(all_params):
            raise ValueError(f"Missing gradients in end-to-end Hiera fine-tuning ({len(grads)}/{len(all_params)})")
        for p in grads:
            p.grad.div_(pending)
        norm = torch.nn.utils.clip_grad_norm_(
            grads,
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
                raise FloatingPointError("AMP overflow interrupted Stage 2 fine-tuning update")
        optimizer.zero_grad(set_to_none=True)
        if batch_scheduler is not None:
            batch_scheduler.step(pending, succeeded=True)
        else:
            scheduler.step()
        updates += 1
        pending = 0
        pending_steps = 0

    seconds = time.perf_counter() - started
    return {
        "loss": loss_sum / seen,
        "training_top1": correct / seen,
        "samples": seen,
        "updates": updates,
        "all_parameters_trainable": all(p.requires_grad for p in all_params),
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
    total = units = 0
    for batch in batches:
        if any(p != "known_validation" for p in batch["partition"]):
            raise ValueError("Invalid validation partition")
        images = batch["image"].to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            out = model(images, batch["keep_mask"].to(device))
        loss, diag = compute_padding_aware_mae_loss(images, out["pred"], out["pred_keep_mask"],
            batch["valid_mask"].to(device), pred_stride=recipe["pred_stride"],
            normalize_targets=recipe["normalize_targets"], var_eps=recipe["target_var_eps"])
        count = diag["eligible_hidden_units"]
        total += float(loss) * count
        units += count
    return total / units


def fit_stage1(
    model: HieraSparseMAE,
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
        s1 = recipe["stage1"]
        sampler_rng = torch.Generator().manual_seed(seed("hiera_mae_stage1_sampler", run=run["paired_run"], stream="train"))
        use_bucketed = hasattr(training_dataset, "shapes") and getattr(training_dataset, "operation", "E1") != "E1"
        batch_sampler = training_dataset.batch_sampler(s1["micro_batch_size"]) if use_bucketed else None
        s1_loader_opts = worker_loader_kwargs(
            s1["workers"],
            pin_memory=s1["pin_memory"],
            device_type=device.type,
            prefetch_factor=resolve_prefetch_factor(s1),
            persistent_workers=s1.get("persistent_workers"),
        )
        if batch_sampler is not None:
            loader = DataLoader(
                training_dataset,
                batch_sampler=batch_sampler,
                worker_init_fn=make_worker_init_fn(run["paired_run"]),
                **s1_loader_opts,
            )
        else:
            loader = DataLoader(
                training_dataset,
                batch_size=s1["micro_batch_size"],
                shuffle=True,
                generator=sampler_rng,
                worker_init_fn=make_worker_init_fn(run["paired_run"]),
                drop_last=False,
                **s1_loader_opts,
            )
        updates_per_epoch = math.ceil(len(loader) / s1["accumulation"])
        optimizer, scheduler = optimizer_and_scheduler(model, s1, updates_per_epoch * horizon(s1, "epochs"))
        dtype, scaler = precision(device, s1["precision"])
        progress_path = stage1_dir / "progress.json"
        history: list[dict] = []
        status: dict = {}
        monitor = stage_monitor("hiera:mae_pretrain", s1, warmup=math.ceil(s1["warmup_updates"] / updates_per_epoch))
        if any(r.partition != "known_train" for r in training_dataset.rows):
            raise ValueError("Stage 1 requires known training")
        if validation_dataset is None or any(r.partition != "known_validation" for r in validation_dataset.rows):
            raise ValueError("Stage 1 requires known validation")
        validation_dataset.epoch = 1
        validation_size = s1["micro_batch_size"]
        validation_loader = (DataLoader(validation_dataset, batch_sampler=validation_dataset.batch_sampler(validation_size), num_workers=s1["workers"]) if hasattr(validation_dataset, "batch_sampler") else DataLoader(validation_dataset, batch_size=validation_size, shuffle=False, num_workers=s1["workers"]))

        if resume:
            status = json.loads(progress_path.read_text(encoding="utf-8"))
            monitor.load_state(status["selection"])
            recover_best(stage_epoch_path(progress_path.parent, status["best_epoch"]),
                         progress_path.parent / "best.pt", status["best_sha256"])
            state = read_checkpoint(stage_epoch_path(stage1_dir, status["epoch"]), status["latest_sha256"])
            history = restore_stage1_checkpoint(state, model, optimizer, scheduler, scaler, sampler_rng, device, run)
            if state["selection"] != monitor.state:
                raise ValueError("Stage selection state disagrees with checkpoint")
            del state
            if history != status["history"]:
                raise ValueError("Stage 1 MAE progress disagrees with checkpoint")
        elif progress_path.exists():
            raise FileExistsError("Existing Stage 1 MAE run requires explicit resume")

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
            row = train_stage1_epoch(model, loader, optimizer, scheduler, recipe, device, dtype, scaler)
            if row["updates"] != updates_per_epoch:
                raise ValueError("Stage 1 MAE actual update count differs from schedule")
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
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            }
            history.append(entry)
            prev_epoch = status.get("epoch")
            ckpt = stage_epoch_path(stage1_dir, epoch)
            save_stage1_checkpoint(ckpt, model, optimizer, scheduler, scaler, sampler_rng, device, run, history, selection=monitor.state)
            actual_sha = digest(ckpt)
            previous_best = status.get("best_epoch")
            previous_best_sha = status.get("best_sha256")
            status = {
                "selection": monitor.state,
                "best_epoch": epoch if improved else previous_best,
                "best_sha256": actual_sha if improved else previous_best_sha,
                "stage": "stage1_mae",
                "epoch": epoch,
                "latest_sha256": actual_sha,
                "encoder_tensor_sha256": state_dict_digest(model.encoder.state_dict()),
                "history": history,
            }
            write_json(progress_path, status)
            publish_checkpoint(ckpt, stage1_dir / "last.pt")
            if improved:
                publish_checkpoint(ckpt, stage1_dir / "best.pt")
            for obsolete in {prev_epoch, previous_best} - {None, epoch, status["best_epoch"]}:
                stage_epoch_path(stage1_dir, obsolete).unlink(missing_ok=True)
            print(json.dumps(entry, allow_nan=False), flush=True)
        recover_best(stage_epoch_path(stage1_dir, status["best_epoch"]), stage1_dir / "best.pt", status["best_sha256"])
        best_state = read_checkpoint(stage1_dir / "best.pt", status["best_sha256"])
        model.load_state_dict({**{f"encoder.{k}": v for k, v in best_state["encoder"].items()}, **best_state["decoder"]}, strict=True)
        return history


def fit_stage2(
    classifier: HieraBase224Classifier,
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
        s2 = recipe["stage2"]
        sampler_rng = torch.Generator().manual_seed(seed("hiera_mae_stage2_sampler", run=run["paired_run"], stream="train"))
        val_rng = torch.Generator().manual_seed(seed("hiera_mae_stage2_sampler", run=run["paired_run"], stream="known_validation"))
        s2_loader_opts = worker_loader_kwargs(
            s2["workers"],
            pin_memory=s2["pin_memory"],
            device_type=device.type,
            prefetch_factor=resolve_prefetch_factor(s2),
            persistent_workers=s2.get("persistent_workers"),
        )
        opts = {"batch_size": s2["micro_batch_size"], "drop_last": False, **s2_loader_opts}
        use_bucketed_s2 = hasattr(training_dataset, "shapes") and getattr(training_dataset, "operation", "E1") != "E1"
        if use_bucketed_s2:
            train_bs = training_dataset.batch_sampler(s2["micro_batch_size"])
            val_bs = validation_dataset.batch_sampler(s2["micro_batch_size"]) if hasattr(validation_dataset, "batch_sampler") else None
            train_loader = DataLoader(
                training_dataset, batch_sampler=train_bs,
                worker_init_fn=make_worker_init_fn(run["paired_run"]), **s2_loader_opts,
            )
            val_loader = (
                DataLoader(validation_dataset, batch_sampler=val_bs,
                           worker_init_fn=make_worker_init_fn(run["paired_run"]), **s2_loader_opts)
                if val_bs is not None else DataLoader(validation_dataset, shuffle=False, generator=val_rng,
                                                      worker_init_fn=make_worker_init_fn(run["paired_run"]), **opts)
            )
        else:
            train_loader = DataLoader(training_dataset, shuffle=True, generator=sampler_rng,
                                      worker_init_fn=make_worker_init_fn(run["paired_run"]), **opts)
            val_loader = DataLoader(validation_dataset, shuffle=False, generator=val_rng,
                                    worker_init_fn=make_worker_init_fn(run["paired_run"]), **opts)
        updates_per_epoch = math.ceil(len(train_loader) / s2["accumulation"])
        optimizer, scheduler = optimizer_and_scheduler(classifier, s2, updates_per_epoch * horizon(s2, "epochs"))
        dtype, scaler = precision(device, s2["precision"])
        progress_path = stage2_dir / "progress.json"
        history: list[dict] = []
        status: dict = {}
        monitor = stage_monitor("hiera:finetune", s2, warmup=math.ceil(s2["warmup_updates"] / updates_per_epoch))

        if resume:
            status = json.loads(progress_path.read_text(encoding="utf-8"))
            state = read_checkpoint(stage_epoch_path(stage2_dir, status["epoch"]), status["latest_sha256"])
            history = restore_stage2_checkpoint(
                state, classifier, optimizer, scheduler, scaler, sampler_rng, device, run, parent_stage1
            )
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
            row = train_stage2_epoch(classifier, train_loader, optimizer, scheduler, recipe, device, dtype, scaler)
            if row["updates"] != updates_per_epoch:
                raise ValueError("Stage 2 actual update count differs from schedule")
            metrics = classification_validation(classifier, val_loader, device)
            row.update(epoch_seconds=time.perf_counter() - epoch_started, accumulation=s2["accumulation"], effective_batch_size=s2["micro_batch_size"] * s2["accumulation"])
            prev = status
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
            save_stage2_checkpoint(ckpt, classifier, optimizer, scheduler, scaler, sampler_rng, device, run, parent_stage1, history, selection=monitor.state)
            actual_sha = digest(ckpt)
            status = {
                "stage": "stage2_finetune",
                "epoch": epoch,
                "latest_sha256": actual_sha,
                "parent_stage1": parent_stage1,
                "history": history,
                "selection": monitor.state,
                "best_epoch": epoch if improved else prev["best_epoch"],
                "best_sha256": actual_sha if improved else prev["best_sha256"],
            }
            write_json(progress_path, status)
            publish_checkpoint(ckpt, stage2_dir / "last.pt")
            if improved:
                publish_checkpoint(ckpt, stage2_dir / "best.pt")
            stale = {prev.get("epoch"), prev.get("best_epoch")} - {None, epoch, status["best_epoch"]}
            for obs in stale:
                stage_epoch_path(stage2_dir, obs).unlink(missing_ok=True)
            print(json.dumps(entry, allow_nan=False), flush=True)
        recover_best(stage_epoch_path(stage2_dir, status["best_epoch"]), stage2_dir / "best.pt", status["best_sha256"])
        best_state = read_checkpoint(stage2_dir / "best.pt", status["best_sha256"])
        classifier.load_state_dict(best_state["model"], strict=True)
        return history
