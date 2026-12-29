"""Successful-update schedules and deterministic, atomic SSL recovery."""

from collections import defaultdict
import math
from pathlib import Path
from zipfile import BadZipFile, ZipFile
import platform
import time

import torch
from experiments.checkpointing import publish_checkpoint, recover_best, stage_monitor
from experiments.q8 import at_limit, completed, early_only, horizon
import torchvision

from models import build_dinov3
from models.dinov3 import PATCH_SIZE
from optimization import scale_batch_lr
from standard_vit.evidence import git_commit
from standard_vit.repro import atomic_write, bind_initialization, capture_rng, digest, initialize_rng, json_digest, restore_rng, seed

from .data import loader, make_masks
from .ssl import DinoSSL


CHECKPOINT_FORMAT = "osr-dinov3-v1"


def select_device(name):
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose a CPU or one CUDA device")
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f"Unavailable CUDA device: {name}")
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    return device


def precision(device, mode):
    if mode == "fp32":
        return None
    if device.type != "cuda":
        raise ValueError("Use fp32 for CPU execution")
    if mode == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("This CUDA device does not support native BF16")
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[mode]


def environment(device):
    data = {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "cuda_runtime": torch.version.cuda, "gpu_count": torch.cuda.device_count(), "device": str(device)}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        data.update(gpu=torch.cuda.get_device_name(device), total_bytes=total, free_bytes=free,
                    bf16=torch.cuda.is_bf16_supported(including_emulation=False))
    return data


def make_model(config, *, gram=False):
    return DinoSSL(build_dinov3(**config["model"]), config["dino_head"], config["ibot_head"],
                   config["loss"], config["gram"] if gram else None)


def parameter_counts(model):
    student, teacher = (sum(p.numel() for p in network.parameters()) for network in
                        (model.student, model.teacher))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"student": student, "teacher": teacher, "trainable": trainable,
            "backbone": sum(p.numel() for p in model.student["backbone"].parameters()),
            "anchor": sum(p.numel() for p in model.anchor.parameters()) if model.anchor is not None else 0}


def build_optimizer(model, config):
    settings = config["optimizer"]
    groups = defaultdict(list)
    depth = len(model.student["backbone"].blocks)
    token_names = {"cls_token", "mask_token", "storage_tokens"}
    for name, param in model.student.named_parameters():
        scale, wd = 1.0, 1.0
        if name.startswith("backbone."):
            backbone_name = name.removeprefix("backbone.")
            layer_id = depth + 1
            if backbone_name.startswith("blocks."):
                layer_id = int(backbone_name.split(".")[1]) + 1
            elif backbone_name in token_names or backbone_name.startswith("patch_embed."):
                layer_id = 0
            scale = settings["layer_decay"] ** (depth + 1 - layer_id)
            if backbone_name.startswith("patch_embed."):
                scale *= settings["patch_lr_multiplier"]
        if name.endswith("bias") or "norm" in name or "gamma" in name:
            wd = 0.0
        groups[(scale, wd, ".last_layer." in name)].append(param)
    return torch.optim.AdamW([
        {"params": values, "lr_multiplier": scale, "wd_multiplier": wd, "last_layer": last}
        for (scale, wd, last), values in groups.items()
    ], lr=settings["lr"], betas=tuple(settings["betas"]), foreach=False)


def cosine(start, end, step, length):
    return end + (start - end) * (1 + math.cos(math.pi * step / length)) / 2


def warmup(start, end, step, length):
    return start + (end - start) * (step / (length - 1) if length > 1 else 0)


def reference_lr_scaling_info(config):
    """Expose DINOv3 SSL/Gram reference scaling without activating progressive batching."""
    opt, runtime = config["optimizer"], config["runtime"]
    effective = runtime["micro_batch_size"] * runtime["accumulation"]
    actual_scaled = scale_batch_lr(
        opt["lr"],
        effective,
        1024,
        opt["lr_scaling"],
    )
    return {
        "effective_batch_size": effective,
        "reference_batch_size": 1024,
        "scaling_rule": opt["lr_scaling"],
        "configured_lr": opt["lr"],
        "scaling_factor": actual_scaled / opt["lr"],
        "actual_scaled_lr": actual_scaled,
        "progressive_batch_enabled": False,
        "preserved_schedules": [
            "ema_teacher_momentum",
            "teacher_temperature_warmup",
            "cosine_weight_decay",
            "prototype_last_layer_freeze",
            "layer_decay",
            "patch_lr_multiplier",
            "koleo_loss_micro_batch_ge_2",
        ],
    }


def schedules(config, step, total):
    opt = config["optimizer"]
    scaling = reference_lr_scaling_info(config)["scaling_factor"]
    if early_only(opt):
        step = min(step, total)
    n_warmup = min(opt["warmup_steps"], total - 1)
    lr = (warmup(0, opt["lr"], step, n_warmup) if step < n_warmup else
          cosine(opt["lr"], opt["min_lr"], step - n_warmup, total - n_warmup)) * scaling
    n_temperature = opt["temperature_warmup_steps"]
    temp = (warmup(opt["initial_teacher_temperature"], opt["teacher_temperature"], step, n_temperature)
            if step < n_temperature else opt["teacher_temperature"])
    return {"lr": lr, "temperature": temp,
            "weight_decay": cosine(opt["weight_decay"], opt["final_weight_decay"], step, total),
            "momentum": min(opt.get("teacher_momentum_cap", 1.0),
                            cosine(opt["teacher_momentum"], opt["final_momentum"], step, total))}


def apply_schedule(optimizer, scheduled, step, freeze_last_steps):
    for group in optimizer.param_groups:
        frozen = group["last_layer"] and step < freeze_last_steps
        group["lr"] = 0.0 if frozen else scheduled["lr"] * group["lr_multiplier"]
        group["weight_decay"] = scheduled["weight_decay"] * group["wd_multiplier"]


def optimizer_step(networks, optimizer, scaler, clip, loss_is_finite=True):
    """Return whether AdamW ran. Grads exist only for the supplied student modules."""
    if not loss_is_finite:
        if not scaler.is_enabled():
            raise FloatingPointError("Nonfinite self-supervised loss")
        scaler.update(new_scale=scaler.get_scale() * 0.5)
        optimizer.zero_grad(set_to_none=True)
        return False
    scaler.unscale_(optimizer)
    if clip:
        norms = [torch.nn.utils.clip_grad_norm_(module.parameters(), clip) for module in networks]
        finite = bool(torch.stack(norms).isfinite().all())
    else:
        checks = [param.grad.isfinite().all() for group in optimizer.param_groups
                  for param in group["params"] if param.grad is not None]
        finite = bool(torch.stack(checks).all())
    if not finite:
        if not scaler.is_enabled():
            raise FloatingPointError("Nonfinite gradients in self-supervised training")
        # Also handles a nonfinite aggregate norm when individual gradients are finite.
        scaler.update(new_scale=scaler.get_scale() * 0.5)
        optimizer.zero_grad(set_to_none=True)
        return False
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return scaler.get_scale() >= scale


def checkpoint_state(path, identity, **contents):
    atomic_write(path, lambda stream: torch.save(
        {"format": CHECKPOINT_FORMAT, "identity": identity, **contents}, stream))


def read_checkpoint(path, identity):
    with Path(path).open("rb") as stream:
        try:
            with ZipFile(stream) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"DINOv3 checkpoint failed its ZIP integrity check: {path}")
        except BadZipFile as exc:
            raise ValueError(f"DINOv3 checkpoint failed its ZIP integrity check: {path}") from exc
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if state.get("format") != CHECKPOINT_FORMAT or state.get("identity") != identity:
        raise ValueError(f"Checkpoint belongs to a different condition, dataset, recipe or stage: {path}")
    return state


def resume_provenance(device):
    current = environment(device)
    current.pop("free_bytes", None)
    return {"revision": git_commit(), "environment": current}


def check_resume(state, provenance):
    if state.get("resume_provenance") != provenance:
        raise ValueError("DINOv3 resume requires the original code revision and software/device environment")


def stage_identity(base, stage, parent=None):
    return {**base, "stage": stage, "parent_sha256": digest(parent) if parent is not None else None}


def base_identity(config, data_identity, profile, condition):
    return {"recipe": config, "config_sha256": json_digest(config), "data": data_identity,
            "profile": profile, "condition": condition, "seed": config["seed"]}


def ssl_stage(directory, base, *, gram):
    parent = directory / "ssl" / "best.pt" if gram else None
    return directory / ("gram" if gram else "ssl") / "latest.pt", stage_identity(
        base, "gram" if gram else "ssl", parent)


def completed_ssl(directory, base, stage):
    is_gram = stage == "gram"
    path, identity = ssl_stage(directory, base, gram=is_gram)
    state = read_checkpoint(path, identity)
    options = base["recipe"]["gram" if is_gram else "optimizer"]
    if not completed(options, state, state["progress"]["step"], "steps"):
        raise ValueError(f"Complete {stage} before using its teacher")
    best_sha = state.get("best_sha256")
    best_path = path.with_name("best.pt")
    if not best_sha or not best_path.is_file() or digest(best_path) != best_sha:
        raise ValueError(f"Missing or corrupt {stage} best checkpoint: {best_path}")
    best_interval = state.get("best_interval")
    if best_interval is not None:
        numbered = path.with_name(f"best-{int(best_interval):06}.pt")
        if numbered.is_file() and digest(numbered) != best_sha:
            raise ValueError(f"Numbered best checkpoint disagrees with best.pt for {stage}: {numbered}")
    best_state = read_checkpoint(best_path, identity)
    if best_state.get("best_marker_interval") not in (None, best_interval):
        raise ValueError(f"Best checkpoint interval disagrees with resume state for {stage}")
    return best_path, best_state


def _ssl_grace_schedule(config, interval_steps, total, *, gram):
    opt = config["optimizer"]
    lr_end = math.ceil(opt["warmup_steps"] / interval_steps) if opt["warmup_steps"] > 0 else 0
    temp_end = math.ceil(opt["temperature_warmup_steps"] / interval_steps) if opt["temperature_warmup_steps"] > 0 else 0
    freeze_end = math.ceil(opt["freeze_last_steps"] / interval_steps) if opt["freeze_last_steps"] > 0 else 0
    warmup_intervals = max(lr_end, temp_end, freeze_end)
    windows = []
    if gram:
        gcfg = config["gram"]
        grace_extra = int(config.get("validation", {}).get("refresh_grace_intervals", 1))
        if gcfg["refresh_every"] and gcfg["max_refreshes"] > 0:
            refreshes = 0
            for step in range(max(1, int(gcfg["refresh_from_step"])), int(total) + 1):
                if step % int(gcfg["refresh_every"]) == 0:
                    start_iv = math.ceil(step / interval_steps)
                    windows.append((start_iv, start_iv + grace_extra))
                    refreshes += 1
                    if refreshes >= int(gcfg["max_refreshes"]):
                        break
    return warmup_intervals, tuple(windows)


def batch_order(n_samples, micro, accumulation, run, epoch, start, sampler):
    """Expose whole accumulation groups and reconstruct the next unconsumed batch."""
    sampler.manual_seed(seed("dinov3_order", run=run, epoch=epoch, stream="shuffle"))
    used = n_samples // (micro * accumulation) * micro * accumulation
    order = torch.randperm(n_samples, generator=sampler)[:used].tolist()
    return [order[pos:pos + micro] for pos in range(start * micro, used, micro)]


def bucket_batch_order(dataset, micro, accumulation, start, *, koleo):
    """Keep complete accumulation groups and avoid singleton KoLeo batches."""
    batches = [list(batch) for batch in dataset.batch_sampler(micro)]
    if koleo:
        donors = {}
        for batch in batches:
            if len(batch) >= 3:
                donors[dataset.shapes[batch[0]]] = batch
        for batch in batches:
            if len(batch) == 1:
                donor = donors.get(dataset.shapes[batch[0]])
                if donor is None:
                    raise ValueError("KoLeo singleton has no same-shape batch to rebalance")
                batch.append(donor.pop())
    end = len(batches) - len(batches) % accumulation
    if start % accumulation or not 0 <= start < end:
        raise ValueError("Invalid DINOv3 bucket resume offset")
    return batches[start:end]


def tensor_state_digest(module):
    import hashlib

    sha = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        sha.update(name.encode("utf-8"))
        sha.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def fit_ssl(dataset, directory, base, device, *, gram=False, resume=False, report=print, pair_root=None, knn_evaluator=None):
    if knn_evaluator is None:
        raise ValueError("DINOv3 SSL/Gram requires deterministic EMA-teacher knn_evaluator (Q8 early-stopping policy)")
    directory = Path(directory)
    path, identity = ssl_stage(directory, base, gram=gram)
    config = base["recipe"]
    runtime, opt = config["runtime"], config["optimizer"]
    val_cfg = config["validation"]
    micro, accumulation = runtime["micro_batch_size"], runtime["accumulation"]
    options = config["gram"] if gram else opt
    total = horizon(options, "steps")
    if len(dataset) < micro * accumulation:
        raise ValueError("The approved training cohort needs at least one full accumulation group")
    if resume != path.is_file():
        raise ValueError("Resume requires latest.pt. An existing checkpoint requires --resume")
    equiv_epoch_steps = max(1, len(dataset) // (micro * accumulation))
    interval_steps = int(val_cfg["interval_steps"]) if int(val_cfg["interval_steps"]) > 0 else equiv_epoch_steps
    warmup_intervals, transition_windows = _ssl_grace_schedule(config, interval_steps, total, gram=gram)
    monitor = stage_monitor(
        "dinov3:gram" if gram else "dinov3:ssl", options, interval_steps=interval_steps,
        warmup=warmup_intervals,
        transition_windows=transition_windows,
    )
    dtype = precision(device, runtime["precision"])
    run = str(config["seed"])
    initialize_rng(run, device)
    model = make_model(config, gram=gram)
    fingerprint = tensor_state_digest(model.student)
    if gram:
        _, parent = completed_ssl(directory, base, "ssl")
    if gram and not resume:
        model.student.load_state_dict(parent["student"])
        model.teacher.load_state_dict(parent["teacher"])
        model.refresh_anchor()
        fingerprint = parent["initial_weights_sha256"]
    if gram:
        del parent
    model.to(device).train()
    optimizer = build_optimizer(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    sampler = torch.Generator().manual_seed(0)
    topology = environment(device)
    provenance = resume_provenance(device)
    progress = {
        "step": 0, "epoch": 0, "batch": 0, "skipped": 0, "anchor_refreshes": 0,
        "interval": 0, "interval_steps_count": 0, "interval_loss_sums": {},
    }
    best_sha = None
    best_interval = None
    best_step = None
    if resume:
        state = read_checkpoint(path, identity)
        check_resume(state, provenance)
        if state.get("knn_config_sha256") != knn_evaluator.config_sha256:
            raise ValueError("DINOv3 k-NN validation configuration changed during resume")
        if int(state.get("interval_steps", -1)) != interval_steps:
            raise ValueError("DINOv3 validation interval_steps changed during resume")
        model.student.load_state_dict(state["student"])
        model.teacher.load_state_dict(state["teacher"])
        if gram:
            model.anchor.load_state_dict(state["anchor"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], sampler, device)
        progress = state["progress"]
        monitor.load_state(state["selection"])
        best_sha = state.get("best_sha256")
        best_interval = state.get("best_interval")
        best_step = state.get("best_step")
        if best_interval is not None:
            if best_interval != monitor.state["best_epoch"]:
                raise ValueError("DINOv3 best interval disagrees with selection")
            recover_best(path.with_name(f"best-{best_interval:06}.pt"), path.with_name("best.pt"), best_sha)
        fingerprint = state["initial_weights_sha256"]
        del state
    if pair_root is not None:
        bind_initialization(pair_root, fingerprint)
    if not resume:
        checkpoint_state(path.with_name("initial.pt"), identity, student=model.student.state_dict(),
                         initial_weights_sha256=fingerprint)

    def save():
        checkpoint_state(
            path, identity, progress=progress, student=model.student.state_dict(),
            teacher=model.teacher.state_dict(), optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(), rng=capture_rng(device, sampler),
            anchor=model.anchor.state_dict() if gram else None,
            selection=monitor.state, best_sha256=best_sha, best_interval=best_interval, best_step=best_step,
            interval_steps=interval_steps, knn_config_sha256=knn_evaluator.config_sha256,
            knn_metadata=knn_evaluator.metadata,
            initial_weights_sha256=fingerprint, environment=topology, resume_provenance=provenance,
        )
        publish_checkpoint(path, path.with_name("last.pt"))

    def restore_selected_best():
        best_path = path.with_name("best.pt")
        if not best_sha or not best_path.is_file() or digest(best_path) != best_sha:
            raise ValueError(f"Missing or corrupt DINOv3 best checkpoint: {best_path}")
        bstate = read_checkpoint(best_path, identity)
        model.student.load_state_dict(bstate["student"], strict=True)
        model.teacher.load_state_dict(bstate["teacher"], strict=True)
        if gram and bstate.get("anchor") is not None:
            model.anchor.load_state_dict(bstate["anchor"], strict=True)

    if not resume:
        save()
    report({"parameters": parameter_counts(model), "environment": topology, "profile": base["profile"],
            "micro_batch": micro, "optimizer_batch": micro * accumulation, "initial_weights_sha256": fingerprint,
            "config_sha256": base["config_sha256"], "exposures_per_epoch": equiv_epoch_steps * micro * accumulation,
            "cohort_training_rows": len(dataset), "interval_steps": interval_steps,
            "warmup_intervals": warmup_intervals, "transition_windows": [list(w) for w in transition_windows],
            "knn_config_sha256": knn_evaluator.config_sha256, "knn_metadata": knn_evaluator.metadata})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    loss_config = config["loss"]
    while not monitor.stopped and not at_limit(options, progress["step"], "steps"):
        epoch, start = progress["epoch"], progress["batch"]
        dataset.epoch = epoch
        if hasattr(dataset, "shapes") and getattr(dataset, "operation", "E1") != "E1":
            batches = bucket_batch_order(dataset, micro, accumulation, start,
                                         koleo=bool(loss_config["koleo_weight"]))
        else:
            batches = batch_order(len(dataset), micro, accumulation, run, epoch, start, sampler)
        if not batches:
            raise ValueError("No complete DINOv3 accumulation group at the saved batch offset")
        running_loss = defaultdict(float)
        diagnostic = torch.zeros(4)
        started = time.perf_counter()
        for offset, batch in enumerate(loader(dataset, runtime, device, batch_sampler=batches)):
            step, index = progress["step"], start + offset
            scheduled = schedules(config, step, total)
            apply_schedule(optimizer, scheduled, step, opt["freeze_last_steps"])
            images, local, anchor = (batch[key].transpose(0, 1).to(device, non_blocking=True)
                                     for key in ("global", "local", "anchor"))
            grid = tuple(side // PATCH_SIZE for side in images.shape[-2:])
            mask_seed = seed("dinov3_mask", run=run, epoch=epoch, stream=str(index))
            masks = make_masks(images.shape[0] * images.shape[1], grid, loss_config["mask_probability"],
                               loss_config["mask_ratio"], mask_seed).to(device)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                losses = model(images, local, masks, scheduled["temperature"], anchor_views=anchor)
            scaler.scale(losses["total"] / accumulation).backward()
            for name, value in losses.items():
                running_loss[name] += value.detach().float() / accumulation
            diagnostic += batch["foreground_diagnostic"].sum(0)
            if (index + 1) % accumulation:
                continue
            values = {key: value.item() for key, value in running_loss.items()}
            finite = all(math.isfinite(value) for value in values.values())
            did_step = optimizer_step(model.student.values(), optimizer, scaler, opt["gradient_clip"], finite)
            progress["batch"] = index + 1
            if offset + 1 == len(batches):
                progress["epoch"], progress["batch"] = epoch + 1, 0
            if did_step:
                model.update_teacher(scheduled["momentum"])
                progress["step"] += 1
                progress["interval_steps_count"] += 1
                sums = progress["interval_loss_sums"]
                for k, v in values.items():
                    sums[k] = float(sums.get(k, 0.0)) + float(v)
                if gram:
                    settings = config["gram"]
                    n = progress["step"]
                    if (settings["refresh_every"] and n >= settings["refresh_from_step"]
                            and n % settings["refresh_every"] == 0
                            and progress["anchor_refreshes"] < settings["max_refreshes"]):
                        model.refresh_anchor()
                        progress["anchor_refreshes"] += 1
            else:
                progress["skipped"] += 1
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            duration = time.perf_counter() - started
            count, empty, nearly_empty, foreground_fraction = diagnostic.tolist()
            val_report = None
            is_val_boundary = did_step and (progress["step"] % interval_steps == 0 or at_limit(options, progress["step"], "steps"))
            if is_val_boundary:
                progress["interval"] += 1
                iv = int(progress["interval"])
                n_iv = max(1, int(progress["interval_steps_count"]))
                mean_losses = {f"mean_{k}_loss": v / n_iv for k, v in progress["interval_loss_sums"].items()}
                val_start = time.perf_counter()
                knn_metrics = knn_evaluator.evaluate(model.teacher["backbone"], dtype=dtype)
                val_seconds = time.perf_counter() - val_start
                val_report = {
                    **knn_metrics,
                    **mean_losses,
                    "validation_loss": float(mean_losses.get("mean_total_loss", values["total"])),
                    "validation_interval": iv,
                    "validation_step": int(progress["step"]),
                    "validation_seconds": val_seconds,
                    "anchor_refreshes": int(progress["anchor_refreshes"]),
                }
                prev_best_iv = best_interval
                improved = monitor.observe(iv, val_report, limit=at_limit(options, progress["step"], "steps"))
                if improved:
                    best_interval = iv
                    best_step = int(progress["step"])
                    best_numbered = path.with_name(f"best-{iv:06}.pt")
                    checkpoint_state(
                        best_numbered, identity, progress=progress, student=model.student.state_dict(),
                        teacher=model.teacher.state_dict(),
                        anchor=model.anchor.state_dict() if gram else None,
                        best_marker_interval=iv, best_marker_step=best_step,
                        knn_config_sha256=knn_evaluator.config_sha256, knn_metadata=knn_evaluator.metadata,
                        metrics=val_report, selection=monitor.state,
                        initial_weights_sha256=fingerprint, environment=topology,
                    )
                    best_sha = digest(best_numbered)
                progress["interval_steps_count"] = 0
                progress["interval_loss_sums"] = {}
            report({
                **{k: v for k, v in progress.items() if k != "interval_loss_sums"},
                **scheduled, "loss": values if finite else None, "updated": did_step,
                "fp16_loss_scale": scaler.get_scale() if scaler.is_enabled() else None,
                "seconds": duration, "images_per_second": micro * accumulation / duration,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                "foreground_local_crops": ({"count": int(count), "empty": int(empty),
                                             "nearly_empty_including_empty": int(nearly_empty),
                                             "mean_mask_fraction": foreground_fraction / count} if count else None),
                **({"validation": val_report, "best_interval": best_interval, "best_step": best_step,
                    "stopping_reason": monitor.state["stopping_reason"]} if val_report is not None else {}),
            })
            if (did_step and progress["step"] % runtime["checkpoint_every"] == 0) or is_val_boundary or monitor.stopped:
                save()
                if is_val_boundary and improved:
                    publish_checkpoint(best_numbered, path.with_name("best.pt"))
                    if prev_best_iv is not None and prev_best_iv != iv:
                        path.with_name(f"best-{prev_best_iv:06}.pt").unlink(missing_ok=True)
            if at_limit(options, progress["step"], "steps") or monitor.stopped:
                restore_selected_best()
                return
            if not did_step and scaler.get_scale() <= torch.finfo(torch.float32).tiny:
                save()
                raise FloatingPointError("FP16 loss scale reached the smallest normal FP32 value")
            started = time.perf_counter()
            running_loss.clear()
            diagnostic.zero_()
    restore_selected_best()
