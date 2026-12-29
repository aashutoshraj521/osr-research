"""Paired full visual fine-tuning with class-aware sigmoid loss and epoch resume."""

from collections import Counter
import time
from hashlib import sha256
from pathlib import Path

import torch
from experiments.q8 import at_limit, completed as stage_completed, early_only, epochs, horizon
from experiments.checkpointing import recover_best, stage_monitor, classification_validation, publish_checkpoint
from timm.optim import param_groups_weight_decay

from convnextv2.data import epoch_groups, loader
from convnextv2.evaluate import batches_for
from convnextv2.trainer import git_head, learning_rate_multiplier, read_checkpoint, save_checkpoint
from dinov3.trainer import environment
from models.siglip2 import class_aware_loss
from resnet50.trainer import amp_precision
from standard_vit.repro import bind_initialization, capture_rng, digest, initialize_rng, restore_rng, seed

CHECKPOINT_FORMAT = "osr-siglip2-v1"
LOSS_KEYS = ("loss", "positive_pair_mean", "negative_pair_mean")


def update(model, batches, optimizer, scaler, device, dtype, clip):
    count = sum(len(batch["image"]) for batch in batches)
    for _ in range(16):
        optimizer.zero_grad(set_to_none=True)
        totals = [0., 0., 0.]
        correct = 0
        for batch in batches:
            nb = device.type == "cuda"
            images = batch["image"].to(device, non_blocking=nb)
            labels = batch["label"].to(device, non_blocking=nb)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits = model(images)
            correct += int((logits.argmax(1) == labels).sum())
            terms = class_aware_loss(logits, labels)
            scaler.scale(terms[0] * (len(images) / count)).backward()
            for i, value in enumerate(terms):
                totals[i] += float(value.detach()) * len(images)
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=not scaler.is_enabled())
        if not norm.isfinite():
            scaler.update(new_scale=scaler.get_scale() * 0.5)
            continue
        scaler.step(optimizer)
        scaler.update()
        return {**dict(zip(LOSS_KEYS, totals, strict=True)), "correct": correct}
    raise FloatingPointError("SigLIP 2 exceeded the retry budget for nonfinite FP16 gradients")


@torch.inference_mode()
def validate(model, validation, base, device):
    return classification_validation(model, batches_for(validation, base, device), device,
                                     loss_fn=lambda logits, labels: class_aware_loss(logits, labels)[0])


def run_provenance(base, device, dtype):
    sources = sorted(Path(__file__).resolve().parent.glob("*.py"))
    source_root = sources[0].parents[1]
    sources.extend(source_root / file for file in (
        "models/siglip2.py", "models/classification.py", "convnextv2/data.py", "convnextv2/evaluate.py",
        "convnextv2/trainer.py", "dinov3/data.py", "dinov3/trainer.py", "resnet50/trainer.py",
        "standard_vit/repro.py", "standard_vit/data.py", "ablation.py",
    ))
    observed_environment = environment(device)
    observed_environment.pop("free_bytes", None)
    observed_environment["torch_threads"] = torch.get_num_threads()
    return {
        "git_commit": git_head(), "code_sha256": sha256("".join(map(digest, sources)).encode()).hexdigest(),
        "environment": observed_environment, "precision": str(dtype or torch.float32),
        "initialization_sha256": base["text"]["metadata"]["weights_sha256"],
        "master_seed": base["recipe"]["seed"], "seed_run": base["seed_run"],
        "global_seed": seed("training", run=base["seed_run"], stream="global"),
    }


def fit(model, train, validation, root, base, device, *, resume=False, report=print):
    runtime, training = (base["recipe"][key] for key in ("runtime", "training"))
    for dataset, partition in ((train, "known_train"), (validation, "known_validation")):
        if not len(dataset) or any((row.partition != "known_train" or row.label < 0) if partition == "known_train" else (row.partition not in {"known_validation", "unknown_validation"} or (row.partition == "known_validation") != (row.label >= 0)) for row in dataset.rows):
            raise ValueError(f"Require exclusively labeled {partition} exposures")
    if resume != (root / "latest.json").is_file():
        raise ValueError("An existing run requires --resume, and --resume requires latest.json")

    initialize_rng(base["seed_run"], device)
    model.to(device)
    dtype = amp_precision(device, runtime["precision"])
    provenance = run_provenance(base, device, dtype)
    bind_initialization(root.parent, provenance["initialization_sha256"])
    effective = runtime["micro_batch_size"] * runtime["accumulation"]
    updates, dropped = divmod(len(train), effective)
    if not updates:
        raise ValueError("Known training sample count is below the effective batch size")
    schedule = {**training, "schedule_steps" if early_only(training) else "steps": updates * horizon(training, "epochs"),
                "warmup_steps": updates * training["warmup_epochs"]}
    optimizer = torch.optim.AdamW(param_groups_weight_decay(model, training["weight_decay"]),
                                  lr=training["lr"], foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate_multiplier(step, schedule))
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    sampler = torch.Generator()
    budget = {"effective_batch_size": effective, "updates_per_epoch": updates,
              "training_samples": len(train), "known_validation_samples": sum(row.partition == "known_validation" for row in validation.rows), "unknown_validation_samples": sum(row.partition == "unknown_validation" for row in validation.rows),
              "dropped_tail_per_epoch": dropped}
    if early_only(training):
        budget.update(stopping_mode=training["stopping_mode"], schedule_epochs=training["schedule_epochs"],
                      schedule_steps=schedule["schedule_steps"])
    else:
        budget.update(epochs=training["epochs"], planned_optimizer_steps=schedule["steps"],
                      planned_sample_exposures=schedule["steps"] * effective)
    monitor = stage_monitor("siglip2:finetune", training, warmup=training["warmup_epochs"])
    record = best_record = best_metric = None
    completed = 0
    if resume:
        state, record = read_checkpoint(root, base, checkpoint_format=CHECKPOINT_FORMAT)
        # A documentation-only commit may change Git HEAD without changing the training source.
        if any(state["provenance"][key] != value for key, value in provenance.items() if key != "git_commit"):
            raise ValueError("Resume requires the same implementation, environment and initialization")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], sampler, device)
        completed, best_record, best_metric = state["epoch"], state["best_checkpoint"], state["best_metric"]
        if record["optimizer_steps"] != completed * updates or state["global_step"] != completed * updates:
            raise ValueError("Stored optimizer progress disagrees with the epoch boundary")
        monitor.load_state(state["selection"])
        recover_best(root / "best" / best_record["path"], root / "best.pt", best_record["sha256"])
        del state
    report({"budget": budget, "provenance": provenance})
    for epoch in epochs(training, completed):
        if monitor.stopped:
            break
        started = time.perf_counter()
        train.epoch = epoch
        plan = epoch_groups(train, runtime, epoch, sampler)
        batches = iter(loader(train, [batch for group in plan for batch in group], runtime, device))
        totals = Counter()
        model.train()
        for group in plan:
            totals.update(update(model, [next(batches) for _ in group], optimizer, scaler, device,
                                 dtype, training["clip_grad_norm"]))
            scheduler.step()
        metrics = validate(model, validation, base, device)
        step = (epoch + 1) * updates
        if monitor.observe(epoch + 1, metrics, limit=at_limit(training, epoch + 1, "epochs")):
            best_metric = monitor.state["best_metric"]
            best_record = save_checkpoint(root / "best", base, step, best_record,
                                          checkpoint_format=CHECKPOINT_FORMAT, model=model.state_dict(),
                                          epoch=epoch + 1, provenance=provenance, metrics=metrics, selection=monitor.state)
        metrics.update({f"train_{key}": totals[key] / (updates * effective) for key in LOSS_KEYS},
                       sample_exposures=step * effective, train_top1=totals["correct"] / (updates * effective),
                       effective_batch_size=effective, accumulation=runtime["accumulation"],
                       learning_rate=scheduler.get_last_lr()[0], epoch_seconds=time.perf_counter() - started,
                       physical_batch_counts=dict(Counter(len(batch) for group in plan for batch in group)),
                       log_similarity_scale=float(model.logit_scale.detach().item()),
                       similarity_bias=float(model.logit_bias.detach().item()))
        monitor.state["history"][-1].update(metrics)
        publish_checkpoint(root / "best" / f"state-{best_record['slot']}.pt", root / "best.pt")
        record = save_checkpoint(root, base, step, record, checkpoint_format=CHECKPOINT_FORMAT,
                                 model=model.state_dict(), optimizer=optimizer.state_dict(),
                                 scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                                 rng=capture_rng(device, sampler), epoch=epoch + 1, global_step=step,
                                 best_metric=best_metric, best_checkpoint=best_record, metrics=metrics, selection=monitor.state,
                                 budget=budget, provenance=provenance)
        report({"epoch": epoch + 1, "global_step": step, **metrics, "checkpoint_sha256": record["sha256"]})
    state, _ = read_checkpoint(root / "best", base, checkpoint_format=CHECKPOINT_FORMAT, record=best_record)
    model.load_state_dict(state["model"], strict=True)
    publish_checkpoint(root / "best" / f"state-{best_record['slot']}.pt", root / "best.pt")
    return record


def restore_best(model, root, base):
    final, _ = read_checkpoint(root, base, checkpoint_format=CHECKPOINT_FORMAT)
    if not stage_completed(base["recipe"]["training"], final, final["epoch"], "epochs"):
        raise ValueError("Complete the configured run before evaluating its best checkpoint")
    best_record = final["best_checkpoint"]
    if digest(root / "best.pt") != best_record["sha256"]:
        raise ValueError("Missing or corrupt best checkpoint")
    del final
    state, record = read_checkpoint(root / "best", base, checkpoint_format=CHECKPOINT_FORMAT, record=best_record)
    model.load_state_dict(state["model"], strict=True)
    return {**record, "epoch": state["epoch"], "provenance": state["provenance"]}
