"""Paired initialization and restartable, single-device cross-entropy training."""

from collections import Counter
from contextlib import contextmanager
import hashlib
import math

import torch

from convnextv2.data import epoch_groups, loader
from convnextv2.trainer import (
    git_head, learning_rate_multiplier, optimizer_update, read_checkpoint, save_checkpoint, validate,
)
from dinov3.trainer import environment, precision
from models import build_resnet50
from standard_vit.repro import bind_initialization, capture_rng, initialize_rng, restore_rng, seed
from .buckets import update_groups

CHECKPOINT_FORMAT = "osr-resnet50-v1"


def initialize_model(base, device):
    run = base["seed_run"]
    initialize_rng(run, device)
    model = build_resnet50(len(base["class_to_index"]))
    fingerprint = hashlib.sha256()
    for name, value in model.state_dict().items():
        array = value.detach().contiguous().numpy()
        fingerprint.update(f"{name}:{array.dtype}:{array.shape}\n".encode())
        fingerprint.update(array.tobytes())
    return model, fingerprint.hexdigest()


def amp_precision(device, mode):
    if mode == "auto":
        if device.type != "cuda":
            return None
        with torch.cuda.device(device):
            mode = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    return precision(device, mode)


@contextmanager
def tail_batchnorm(model, batch):
    """Keep singleton exposures and use frozen running statistics for that forward."""
    layers = [layer for layer in model.modules()
              if layer.training and isinstance(layer, torch.nn.BatchNorm2d)] if len(batch["image"]) == 1 else []
    try:
        for layer in layers:
            layer.eval()
        yield
    finally:
        for layer in layers:
            layer.train()


def fit(train, validation, root, base, device, *, resume=False, report=print):
    cfg = base["recipe"]
    runtime, options = cfg["runtime"], cfg["training"]
    for dataset, partition in ((train, "known_train"), (validation, "known_validation")):
        if not len(dataset) or any(row.partition != partition or row.label < 0 for row in dataset.rows):
            raise ValueError(f"Require exclusively labeled {partition} exposures")
    if resume != (root / "latest.json").is_file():
        raise ValueError("An existing run requires --resume, and --resume requires latest.json")

    model, fingerprint = initialize_model(base, device)
    bind_initialization(root.parent, fingerprint)
    model.to(device)
    dtype = amp_precision(device, runtime["precision"])
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    effective = runtime["micro_batch_size"] * runtime["accumulation"]
    dynamic = "dynamic" in cfg
    updates, dropped = divmod(len(train), effective)
    if dynamic:
        updates, dropped = math.ceil(len(train) / effective), 0
    if not updates:
        raise ValueError("Known training sample count is below the effective batch size")
    lr = options["reference_lr"]
    if options["scale_lr"]:
        lr *= effective / options["reference_batch_size"]
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=options["momentum"],
                                weight_decay=options["weight_decay"], foreach=False)
    schedule = {"steps": updates * options["epochs"], "warmup_steps": updates * options["warmup_epochs"],
                "min_lr": 0.0, "lr": lr}
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_multiplier(step, schedule))
    sampler = torch.Generator()
    observed_environment = environment(device)
    provenance = {
        "git_commit": git_head(), "environment": observed_environment, "initialization_sha256": fingerprint,
        "master_seed": cfg["seed"], "seed_run": base["seed_run"],
        "global_seed": seed("training", run=base["seed_run"], stream="global"),
        "precision": str(dtype or torch.float32),
    }
    budget = {**schedule, "updates_per_epoch": updates, "effective_batch_size": effective,
              "training_samples": len(train), "known_validation_samples": len(validation),
              "dropped_tail_per_epoch": dropped,
              "planned_sample_exposures": options["epochs"] * (len(train) - dropped)}
    record = best_record = best_metric = None
    completed = 0
    if resume:
        state, record = read_checkpoint(root, base, checkpoint_format=CHECKPOINT_FORMAT)
        saved = state["provenance"]
        keys = ("python", "device", "torch", "torchvision", "cuda_runtime", "gpu", "gpu_count")
        if (any(observed_environment.get(key) != saved["environment"].get(key) for key in keys)
                or saved["precision"] != provenance["precision"] or saved["git_commit"] != provenance["git_commit"]
                or saved["initialization_sha256"] != fingerprint):
            raise ValueError("Resume requires the same code, environment and initialization")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], sampler, device)
        completed, best_record, best_metric = state["epoch"], state["best_checkpoint"], state["best_metric"]
        del state
    report({"budget": budget, "provenance": provenance})
    for epoch in range(completed, options["epochs"]):
        train.epoch = epoch
        plan = (list(update_groups(train.batch_sampler(runtime["micro_batch_size"]), effective)) if dynamic
                else epoch_groups(train, runtime, epoch, sampler))
        physical_batches = Counter(len(batch) for group in plan for batch in group)
        if len(plan) != updates or sum(n * count for n, count in physical_batches.items()) != len(train) - dropped:
            raise ValueError("Training batch plan disagrees with the checkpointed exposure budget")
        batches = iter(loader(train, [batch for group in plan for batch in group], runtime, device))
        model.train()
        loss = 0.0
        for group in plan:
            value, count = optimizer_update(
                model, [next(batches) for _ in group], optimizer, scaler, device, "finetune", dtype, 0, epoch,
                restore_buffers_on_overflow=True, batch_context=tail_batchnorm if dynamic else None,
                loss_denominator=effective if dynamic else None)
            scheduler.step()
            loss += value * count
        metrics = validate(model, validation, runtime, device, "finetune", dtype)
        step = (epoch + 1) * updates
        if best_metric is None or metrics["validation_top1"] > best_metric:
            best_metric = metrics["validation_top1"]
            best_record = save_checkpoint(root / "best", base, step, best_record,
                                          checkpoint_format=CHECKPOINT_FORMAT, model=model.state_dict(),
                                          epoch=epoch + 1, provenance=provenance)
        metrics.update(train_loss=loss / (len(train) - dropped), physical_batch_counts=dict(physical_batches),
                       sample_exposures=(epoch + 1) * (len(train) - dropped))
        if dynamic:
            metrics["singleton_running_statistics_batches"] = physical_batches[1]
        record = save_checkpoint(root, base, step, record, checkpoint_format=CHECKPOINT_FORMAT,
                                 model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                                 rng=capture_rng(device, sampler), epoch=epoch + 1, global_step=step,
                                 best_metric=best_metric, best_checkpoint=best_record, metrics=metrics,
                                 budget=budget, provenance=provenance)
        report({"epoch": epoch + 1, "global_step": step, **metrics, "checkpoint_sha256": record["sha256"]})
    return record


def load_best(root, base, device):
    final, _ = read_checkpoint(root, base, checkpoint_format=CHECKPOINT_FORMAT)
    if final["epoch"] != base["recipe"]["training"]["epochs"]:
        raise ValueError("Complete the configured training budget before using its best checkpoint")
    best_record = final["best_checkpoint"]
    del final
    state, record = read_checkpoint(root / "best", base, checkpoint_format=CHECKPOINT_FORMAT, record=best_record)
    model = build_resnet50(len(base["class_to_index"]))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), {**record, "epoch": state["epoch"], "provenance": state["provenance"]}
