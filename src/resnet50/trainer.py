"""Paired initialization and restartable, single-device cross-entropy training."""

from collections import Counter
from contextlib import contextmanager
import hashlib
import math
import time

import torch
from experiments.checkpointing import CheckpointManager, publish_checkpoint, recover_best, stage_monitor
from experiments.q8 import at_limit, completed as stage_completed, early_only, epochs, horizon

from convnextv2.data import epoch_groups, loader
from convnextv2.trainer import (
    git_head, learning_rate_multiplier, optimizer_update, read_checkpoint, save_checkpoint, validate,
)
from dinov3.trainer import environment, precision
from models import build_resnet50
from standard_vit.repro import bind_initialization, capture_rng, digest, initialize_rng, restore_rng, seed
from .buckets import update_groups
from .schedule import (
    adaptive_lr_values, advance_scheduler_state, build_adaptive_plan,
    epoch_plan, initial_scheduler_state, schedule_identity, validate_batch_schedule,
)

CHECKPOINT_FORMAT = "osr-resnet50-v1"
ADAPTIVE_CHECKPOINT_FORMAT = "osr-resnet50-adaptive-v1"


def checkpoint_format_for(recipe):
    return ADAPTIVE_CHECKPOINT_FORMAT if "batch_schedule" in recipe else CHECKPOINT_FORMAT


def _host_memory_snapshot():
    try:
        import psutil
    except ImportError:
        return {"host_rss_bytes": None, "host_peak_rss_bytes": None, "host_available_bytes": None}
    info = psutil.Process().memory_info()
    return {
        "host_rss_bytes": int(info.rss),
        "host_peak_rss_bytes": int(info.peak_wset) if hasattr(info, "peak_wset") else None,
        "host_available_bytes": int(psutil.virtual_memory().available),
    }


def _group_tensor_bytes(group_batches):
    total = 0
    for batch in group_batches:
        for value in batch.values():
            if isinstance(value, torch.Tensor):
                total += value.numel() * value.element_size()
    return total


def _summarize_grad_norms(values):
    if not values:
        return None
    ordered = sorted(values)
    count = len(ordered)
    mean = sum(ordered) / count
    variance = sum((x - mean) ** 2 for x in ordered) / count

    def quantile(q):
        pos = (count - 1) * q
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return ordered[lo]
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

    return {
        "count": count,
        "min": ordered[0],
        "mean": mean,
        "max": ordered[-1],
        "std": math.sqrt(variance),
        "p50": quantile(0.5),
        "p95": quantile(0.95),
    }


def _phase_metadata(epoch_spec):
    return {
        "phase_index": epoch_spec["phase_index"],
        "start_epoch": epoch_spec["start_epoch"],
        "end_epoch": epoch_spec["end_epoch"],
        "physical_batch_size": epoch_spec["physical_batch_size"],
        "accumulation": epoch_spec["accumulation"],
        "effective_batch_size": epoch_spec["effective_batch_size"],
    }


def _validate_epoch_plan(plan, train, expected_updates, expected_exposures, *, dynamic):
    physical_batches = Counter(len(batch) for group in plan for batch in group)
    group_sizes = [sum(len(batch) for batch in group) for group in plan]
    flat_indices = [idx for group in plan for batch in group for idx in batch]
    if len(plan) != expected_updates or sum(group_sizes) != expected_exposures:
        raise ValueError("Training batch plan disagrees with the checkpointed exposure budget")
    if len(flat_indices) != expected_exposures or len(set(flat_indices)) != expected_exposures:
        raise ValueError("Training batch plan contains duplicate or omitted sample exposures")
    if dynamic:
        if len(flat_indices) != len(train):
            raise ValueError("Dynamic training batch plan must cover every approved training sample")
        if hasattr(train, "shapes") and any(
                len({train.shapes[idx] for idx in batch}) != 1 for group in plan for batch in group):
            raise ValueError("Dynamic training batch plan mixes incompatible tensor dimensions")
    return physical_batches, group_sizes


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


def _fit_adaptive(train, validation, root, base, device, model, fingerprint, dtype, scaler,
                  sampler, observed_environment, *, resume, report):
    cfg = base["recipe"]
    runtime, options = cfg["runtime"], cfg["training"]
    dynamic = "dynamic" in cfg
    if options["scale_lr"]:
        raise ValueError(
            "Adaptive batch_schedule applies linear_noise_scale_v1 directly; "
            "set training.scale_lr to false to avoid double scaling"
        )
    batch_schedule = validate_batch_schedule(
        cfg["batch_schedule"],
        epochs=horizon(options, "epochs"),
        micro_batch_size=runtime["micro_batch_size"],
        reference_batch_size=options["reference_batch_size"],
        accumulation=runtime["accumulation"],
    )
    adaptive_plan = build_adaptive_plan(
        len(train), batch_schedule, epochs=horizon(options, "epochs"),
        warmup_epochs=options["warmup_epochs"], reference_lr=options["reference_lr"], dynamic=dynamic,
    )
    ref_schedule = {
        "epochs": horizon(options, "epochs"),
        "warmup_epochs": options["warmup_epochs"],
        "updates_per_epoch": adaptive_plan["reference_updates_per_epoch"],
        "steps": adaptive_plan["reference_steps"],
        "warmup_steps": adaptive_plan["reference_warmup_steps"],
        "min_lr": 0.0,
        "lr": options["reference_lr"],
        "reference_batch_size": batch_schedule["reference_batch_size"],
    }
    if early_only(options):
        ref_schedule.update(extend=True, min_lr=options["reference_lr"] * options["lr_floor_ratio"])
    dyn_identity = None
    if dynamic and {"bucket_bank_sha256", "noise_atlas_sha256"} <= set(cfg["dynamic"]):
        dyn_identity = cfg["dynamic"]
    sched_identity = schedule_identity(batch_schedule, dynamic=dyn_identity)
    sched_state = initial_scheduler_state(batch_schedule, adaptive_plan, ref_schedule, learning_rate_multiplier)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=sched_state["next_actual_lr"], momentum=options["momentum"],
        weight_decay=options["weight_decay"], foreach=False,
    )
    provenance = {
        "git_commit": git_head(), "environment": observed_environment, "initialization_sha256": fingerprint,
        "master_seed": cfg["seed"], "seed_run": base["seed_run"],
        "global_seed": seed("training", run=base["seed_run"], stream="global"),
        "precision": str(dtype or torch.float32),
        "checkpoint_format": ADAPTIVE_CHECKPOINT_FORMAT,
        "recipe_kind": "adaptive",
    }
    budget = {
        **adaptive_plan,
        "policy": batch_schedule["policy"],
        "version": batch_schedule["version"],
        "max_effective_batch_size": batch_schedule["max_effective_batch_size"],
        "physical_batch_size": runtime["micro_batch_size"],
        "training_samples": len(train),
        "known_validation_samples": sum(row.partition == "known_validation" for row in validation.rows), "unknown_validation_samples": sum(row.partition == "unknown_validation" for row in validation.rows),
        "dynamic": dynamic,
    }
    if early_only(options):
        budget.update(stopping_mode=options["stopping_mode"], schedule_epochs=options["schedule_epochs"])
        budget["schedule_updates"] = budget.pop("planned_total_updates")
        budget["schedule_exposures"] = budget.pop("planned_sample_exposures")
    transitions = [phase["start_epoch"] for phase in batch_schedule["phases"]]
    monitor = stage_monitor("resnet50:train", options, warmup=max(options["warmup_epochs"], max(transitions)))
    record = best_record = best_metric = None
    completed = 0
    cumulative_updates = 0
    cumulative_exposures = 0
    if resume:
        state, record = read_checkpoint(root, base, checkpoint_format=ADAPTIVE_CHECKPOINT_FORMAT)
        saved = state["provenance"]
        keys = ("python", "device", "torch", "torchvision", "cuda_runtime", "gpu", "gpu_count")
        if (any(observed_environment.get(key) != saved["environment"].get(key) for key in keys)
                or saved["precision"] != provenance["precision"] or saved["git_commit"] != provenance["git_commit"]
                or saved["initialization_sha256"] != fingerprint):
            raise ValueError("Resume requires the same code, environment and initialization")
        if state.get("schedule_identity") != sched_identity or state.get("budget") != budget:
            raise ValueError("Resume requires the same adaptive schedule and exposure budget")
        saved_sched = state["scheduler"]
        if (saved_sched.get("policy") != batch_schedule["policy"]
                or saved_sched.get("version") != batch_schedule["version"]
                or saved_sched.get("completed_epochs") != state["epoch"]
                or saved_sched.get("cumulative_updates") != state["global_step"]):
            raise ValueError("Checkpoint scheduler state disagrees with recorded epoch or optimizer updates")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], sampler, device)
        sched_state = saved_sched
        completed = state["epoch"]
        cumulative_updates = state["global_step"]
        cumulative_exposures = state["sample_exposures_total"]
        best_record = state["best_checkpoint"]
        best_metric = state["best_metric"]
        monitor.load_state(state["selection"])
        recover_best(root / "best" / best_record["path"], root / "best.pt", best_record["sha256"])
        del state

    report({"budget": budget, "schedule_identity": sched_identity, "provenance": provenance})
    for epoch in epochs(options, completed):
        if monitor.stopped:
            break
        epoch_spec = epoch_plan(adaptive_plan, epoch, extend=early_only(options))
        effective = epoch_spec["effective_batch_size"]
        expected_updates = epoch_spec["planned_updates"]
        expected_exposures = epoch_spec["planned_exposures"]
        train.epoch = epoch
        epoch_runtime = {
            **runtime,
            "micro_batch_size": epoch_spec["physical_batch_size"],
            "accumulation": epoch_spec["accumulation"],
        }
        plan = (list(update_groups(train.batch_sampler(epoch_spec["physical_batch_size"]), effective)) if dynamic
                else epoch_groups(train, epoch_runtime, epoch, sampler))
        physical_batches, group_sizes = _validate_epoch_plan(
            plan, train, expected_updates, expected_exposures, dynamic=dynamic
        )
        batches = iter(loader(train, [batch for group in plan for batch in group], epoch_runtime, device))

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        epoch_started = time.perf_counter()
        train_started = epoch_started
        model.train()
        loss = 0.0
        train_correct = 0
        exposures_before = 0
        epoch_overflow_retries = 0
        grad_norms = []
        max_retained_group_bytes = 0
        ref_step_start = ref_lr_start = actual_lr_start = None
        ref_step_end = ref_lr_end = actual_lr_end = None

        for group_index, group in enumerate(plan):
            ref_step, ref_lr, actual_lr = adaptive_lr_values(
                epoch_spec, ref_schedule, exposures_before, learning_rate_multiplier
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = actual_lr
            group_batches = [next(batches) for _ in group]
            retained = _group_tensor_bytes(group_batches)
            if retained > max_retained_group_bytes:
                max_retained_group_bytes = retained
            update_stats = {}
            value, count = optimizer_update(
                model, group_batches, optimizer, scaler, device, "finetune", dtype, 0, epoch,
                restore_buffers_on_overflow=True, batch_context=tail_batchnorm if dynamic else None,
                loss_denominator=effective if dynamic else None, stats_out=update_stats,
            )
            del group_batches
            exposures_before += count
            cumulative_updates += 1
            loss += value * count
            train_correct += update_stats["correct"]
            epoch_overflow_retries += update_stats["overflow_retries"]
            if update_stats["grad_norm"] is not None:
                grad_norms.append(update_stats["grad_norm"])
            if group_index == 0:
                ref_step_start, ref_lr_start, actual_lr_start = ref_step, ref_lr, actual_lr
            ref_step_end, ref_lr_end, actual_lr_end = ref_step, ref_lr, actual_lr

        if exposures_before != expected_exposures or cumulative_updates != epoch_spec["cumulative_updates_end"]:
            raise ValueError("Completed epoch exposures or optimizer updates disagree with the adaptive plan")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - train_started

        sched_state = advance_scheduler_state(
            sched_state, epoch_spec, adaptive_plan, ref_schedule, learning_rate_multiplier,
            last_ref_step=ref_step_end, last_ref_lr=ref_lr_end, last_actual_lr=actual_lr_end,
            cumulative_updates=cumulative_updates, epoch_completed=True,
        )
        metrics = validate(model, validation, epoch_runtime, device, "finetune", dtype)
        epoch_seconds = time.perf_counter() - epoch_started
        peak_gpu_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        host_memory = _host_memory_snapshot()
        cumulative_exposures += exposures_before

        if monitor.observe(epoch + 1, metrics, limit=at_limit(options, epoch + 1, "epochs")):
            best_metric = monitor.state["best_metric"]
            best_record = save_checkpoint(
                root / "best", base, cumulative_updates, best_record,
                checkpoint_format=ADAPTIVE_CHECKPOINT_FORMAT, model=model.state_dict(),
                epoch=epoch + 1, provenance=provenance, schedule_identity=sched_identity, metrics=metrics, selection=monitor.state,
            )

        partial_group_sizes = [size for size in group_sizes if size < effective]
        momentum_buffers = sum(1 for st in optimizer.state.values() if "momentum_buffer" in st)
        metrics.update(
            train_loss=loss / exposures_before,
            train_top1=train_correct / exposures_before,
            train_loss_weighting="sample_weighted",
            physical_batch_counts=dict(physical_batches),
            physical_batch_size=epoch_spec["physical_batch_size"],
            accumulation=epoch_spec["accumulation"],
            effective_batch_size=effective,
            loss_denominator=effective if dynamic else None,
            phase_index=epoch_spec["phase_index"],
            phase_epoch_range=[epoch_spec["start_epoch"], epoch_spec["end_epoch"]],
            is_batch_size_transition=epoch_spec["is_batch_size_transition"],
            planned_optimizer_updates=expected_updates,
            actual_optimizer_updates=len(plan),
            cumulative_optimizer_updates=cumulative_updates,
            planned_epoch_exposures=expected_exposures,
            actual_epoch_exposures=exposures_before,
            sample_exposures=cumulative_exposures,
            final_group_size=group_sizes[-1],
            partial_group_sizes=partial_group_sizes,
            mean_group_size=exposures_before / len(plan),
            reference_step_start=ref_step_start,
            reference_step_end=ref_step_end,
            reference_lr_start=ref_lr_start,
            reference_lr_end=ref_lr_end,
            actual_lr_start=actual_lr_start,
            actual_lr_end=actual_lr_end,
            amp_overflow_retries=epoch_overflow_retries,
            grad_norm_stats=_summarize_grad_norms(grad_norms),
            optimizer_state_preserved=True,
            momentum_buffer_count=momentum_buffers,
            train_seconds=train_seconds,
            epoch_seconds=epoch_seconds,
            images_per_second=(exposures_before / train_seconds) if train_seconds > 0 else None,
            peak_gpu_allocated_bytes=peak_gpu_bytes,
            max_retained_group_bytes=max_retained_group_bytes,
            **host_memory,
        )
        if dynamic:
            metrics["singleton_running_statistics_batches"] = physical_batches[1]

        next_phase = None
        if not monitor.stopped and not at_limit(options, epoch + 1, "epochs"):
            next_phase = _phase_metadata(epoch_plan(adaptive_plan, epoch + 1, extend=early_only(options)))
        monitor.state["history"][-1].update(metrics)
        publish_checkpoint(root / "best" / f"state-{best_record['slot']}.pt", root / "best.pt")
        record = save_checkpoint(
            root, base, cumulative_updates, record,
            checkpoint_format=ADAPTIVE_CHECKPOINT_FORMAT,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=sched_state,
            scaler=scaler.state_dict(),
            rng=capture_rng(device, sampler),
            epoch=epoch + 1,
            global_step=cumulative_updates,
            cumulative_optimizer_updates=cumulative_updates,
            schedule_identity=sched_identity,
            accumulation_phase=_phase_metadata(epoch_spec),
            next_accumulation_phase=next_phase,
            target_effective_batch_size=effective,
            current_lr=actual_lr_end,
            reference_lr=ref_lr_end,
            reference_step=ref_step_end,
            sample_exposures_total=cumulative_exposures,
            best_metric=best_metric,
            best_checkpoint=best_record,
            selection=monitor.state,
            metrics=metrics,
            budget=budget,
            provenance=provenance,
        )
        report({"epoch": epoch + 1, "global_step": cumulative_updates, **metrics,
                "checkpoint_sha256": record["sha256"]})
    state, _ = read_checkpoint(root / "best", base, checkpoint_format=checkpoint_format_for(base["recipe"]), record=best_record)
    model.load_state_dict(state["model"], strict=True)
    publish_checkpoint(root / "best" / f"state-{best_record['slot']}.pt", root / "best.pt")
    return record


def fit(train, validation, root, base, device, *, resume=False, report=print):
    cfg = base["recipe"]
    runtime, options = cfg["runtime"], cfg["training"]
    for dataset, partition in ((train, "known_train"), (validation, "known_validation")):
        if not len(dataset) or any((row.partition != "known_train" or row.label < 0) if partition == "known_train" else (row.partition not in {"known_validation", "unknown_validation"} or (row.partition == "known_validation") != (row.label >= 0)) for row in dataset.rows):
            raise ValueError(f"Require exclusively labeled {partition} exposures")
    if resume != (root / "latest.json").is_file():
        raise ValueError("An existing run requires --resume, and --resume requires latest.json")

    model, fingerprint = initialize_model(base, device)
    bind_initialization(root.parent, fingerprint)
    model.to(device)
    dtype = amp_precision(device, runtime["precision"])
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    sampler = torch.Generator()
    observed_environment = environment(device)
    if "batch_schedule" in cfg:
        return _fit_adaptive(
            train, validation, root, base, device, model, fingerprint, dtype, scaler,
            sampler, observed_environment, resume=resume, report=report,
        )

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
    provenance = {
        "git_commit": git_head(), "environment": observed_environment, "initialization_sha256": fingerprint,
        "master_seed": cfg["seed"], "seed_run": base["seed_run"],
        "global_seed": seed("training", run=base["seed_run"], stream="global"),
        "precision": str(dtype or torch.float32),
    }
    budget = {**schedule, "updates_per_epoch": updates, "effective_batch_size": effective,
              "training_samples": len(train), "known_validation_samples": sum(row.partition == "known_validation" for row in validation.rows), "unknown_validation_samples": sum(row.partition == "unknown_validation" for row in validation.rows),
              "dropped_tail_per_epoch": dropped,
              "planned_sample_exposures": options["epochs"] * (len(train) - dropped)}
    monitor = CheckpointManager(warmup=options["warmup_epochs"])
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
        monitor.load_state(state["selection"])
        del state
    report({"budget": budget, "provenance": provenance})
    for epoch in range(completed, options["epochs"]):
        if monitor.stopped:
            break
        train.epoch = epoch
        plan = (list(update_groups(train.batch_sampler(runtime["micro_batch_size"]), effective)) if dynamic
                else epoch_groups(train, runtime, epoch, sampler))
        physical_batches = Counter(len(batch) for group in plan for batch in group)
        if len(plan) != updates or sum(n * count for n, count in physical_batches.items()) != len(train) - dropped:
            raise ValueError("Training batch plan disagrees with the checkpointed exposure budget")
        batches = iter(loader(train, [batch for group in plan for batch in group], runtime, device))
        model.train()
        loss = 0.0
        train_correct = 0
        epoch_started = time.perf_counter()
        for group in plan:
            update_stats = {}
            value, count = optimizer_update(
                model, [next(batches) for _ in group], optimizer, scaler, device, "finetune", dtype, 0, epoch,
                restore_buffers_on_overflow=True, batch_context=tail_batchnorm if dynamic else None,
                loss_denominator=effective if dynamic else None, stats_out=update_stats)
            train_correct += update_stats["correct"]
            scheduler.step()
            loss += value * count
        metrics = validate(model, validation, runtime, device, "finetune", dtype)
        step = (epoch + 1) * updates
        if monitor.observe(epoch + 1, metrics, limit=epoch + 1 == options["epochs"]):
            best_metric = monitor.state["best_metric"]
            best_record = save_checkpoint(root / "best", base, step, best_record,
                                          checkpoint_format=CHECKPOINT_FORMAT, model=model.state_dict(),
                                          epoch=epoch + 1, provenance=provenance, metrics=metrics, selection=monitor.state)
        metrics.update(train_loss=loss / (len(train) - dropped), train_top1=train_correct / (len(train) - dropped),
                       effective_batch_size=effective, accumulation=runtime["accumulation"],
                       learning_rate=scheduler.get_last_lr()[0], epoch_seconds=time.perf_counter() - epoch_started,
                       physical_batch_counts=dict(physical_batches),
                       sample_exposures=(epoch + 1) * (len(train) - dropped))
        if dynamic:
            metrics["singleton_running_statistics_batches"] = physical_batches[1]
        monitor.state["history"][-1].update(metrics)
        publish_checkpoint(root / "best" / f"state-{best_record['slot']}.pt", root / "best.pt")
        record = save_checkpoint(root, base, step, record, checkpoint_format=CHECKPOINT_FORMAT,
                                 model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                                 rng=capture_rng(device, sampler), epoch=epoch + 1, global_step=step,
                                 best_metric=best_metric, best_checkpoint=best_record, metrics=metrics, selection=monitor.state,
                                 budget=budget, provenance=provenance)
        report({"epoch": epoch + 1, "global_step": step, **metrics, "checkpoint_sha256": record["sha256"]})
    state, _ = read_checkpoint(root / "best", base, checkpoint_format=checkpoint_format_for(base["recipe"]), record=best_record)
    model.load_state_dict(state["model"], strict=True)
    publish_checkpoint(root / "best" / f"state-{best_record['slot']}.pt", root / "best.pt")
    return record


def load_best(root, base, device):
    fmt = checkpoint_format_for(base["recipe"])
    final, _ = read_checkpoint(root, base, checkpoint_format=fmt)
    if not stage_completed(base["recipe"]["training"], final, final["epoch"], "epochs"):
        raise ValueError("Complete the configured training budget before using its best checkpoint")
    best_record = final["best_checkpoint"]
    if digest(root / "best.pt") != best_record["sha256"]:
        raise ValueError("Missing or corrupt best checkpoint")
    del final
    state, record = read_checkpoint(root / "best", base, checkpoint_format=fmt, record=best_record)
    model = build_resnet50(len(base["class_to_index"]))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), {**record, "epoch": state["epoch"], "provenance": state["provenance"]}
