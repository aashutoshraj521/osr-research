"""Known-label linear probe and shared OSR evaluation on a frozen EMA teacher."""

from pathlib import Path

import torch
from torch.nn import functional as F

from models import DinoLinearClassifier, build_dinov3
from standard_vit.data import PairedDataset
from standard_vit.metrics import calibration_threshold, evaluate_test_rows, predict_rows
from standard_vit.repro import capture_rng, digest, initialize_rng, restore_rng, seed

from .data import loader
from .trainer import checkpoint_state, completed_ssl, read_checkpoint, stage_identity


def make_dataset(samples, partitions, condition, base, *, train=False):
    config = base["recipe"]
    settings = {
        "flip_probability": config["crops"]["flip_probability"],
        "mean": config["crops"]["mean"], "std": config["crops"]["std"],
        "resampling": config["linear"]["resampling"],
    }
    return PairedDataset(samples, partitions, condition, settings, run=str(config["seed"]), training=train)


def classifier_from_ssl(directory, base, source_stage, num_classes):
    parent, source = completed_ssl(directory, base, source_stage)
    backbone = build_dinov3(**base["recipe"]["model"])
    prefix = "backbone."
    backbone.load_state_dict({
        key.removeprefix(prefix): val for key, val in source["teacher"].items() if key.startswith(prefix)
    })
    return DinoLinearClassifier(backbone, num_classes), stage_identity(base, "linear", parent)


@torch.no_grad()
def top1(model, batches, device):
    model.eval()
    hits, total = 0, 0
    for batch in batches:
        logits = model(batch["image"].to(device, non_blocking=True))
        targets = batch["label"].to(device, non_blocking=True)
        hits += (logits.argmax(1) == targets).sum().item()
        total += len(targets)
    if not total:
        raise ValueError("Linear checkpoint selection needs known validation examples")
    return hits / total


def fit_linear(samples, num_classes, directory, base, source_stage, device, *, resume=False, report=print):
    directory = Path(directory)
    settings = base["recipe"]
    opts = settings["linear"]
    runtime = settings["runtime"]
    path = directory / "linear" / source_stage / "latest.pt"
    if resume != path.is_file():
        raise ValueError("Linear resume requires latest.pt. An existing checkpoint requires --resume")
    initialize_rng(str(settings["seed"]), device)
    model, identity = classifier_from_ssl(directory, base, source_stage, num_classes)
    model.to(device)
    fit = make_dataset(samples, {"known_train"}, base["condition"], base, train=True)
    validation = make_dataset(samples, {"known_validation"}, base["data"]["selection_condition"], base)
    if not len(fit) or not len(validation):
        raise ValueError("Linear training requires nonempty known training and validation partitions")
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=opts["lr"], weight_decay=0, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opts["epochs"])
    generator = torch.Generator()
    progress = {"epoch": 0, "best_epoch": 0, "best_top1": -1.0}
    best = None
    if resume:
        state = read_checkpoint(path, identity)
        model.head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], generator, device)
        progress, best = state["progress"], state["best"]
    for epoch in range(progress["epoch"], opts["epochs"]):
        model.train()
        fit.epoch = epoch
        generator.manual_seed(seed("dinov3_linear_order", run=str(settings["seed"]), epoch=epoch, stream="shuffle"))
        order = torch.randperm(len(fit), generator=generator).tolist()
        batches = loader(fit, runtime, device, sampler=order, batch_size=opts["batch_size"])
        train_loss = 0.0
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["image"].to(device, non_blocking=True))
            targets = batch["label"].to(device, non_blocking=True)
            loss = F.cross_entropy(logits, targets)
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite linear probe loss")
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(targets)
        scheduler.step()
        accuracy = top1(model, loader(validation, runtime, device, batch_size=opts["batch_size"]), device)
        progress["epoch"] = epoch + 1
        if accuracy > progress["best_top1"]:
            progress.update(best_top1=accuracy, best_epoch=epoch + 1)
            best = {key: value.detach().cpu().clone() for key, value in model.head.state_dict().items()}
        checkpoint_state(path, identity, progress=progress, head=model.head.state_dict(), best=best,
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         rng=capture_rng(device, generator))
        report({**progress, "known_validation_top1": accuracy, "train_cross_entropy": train_loss / len(fit)})


def evaluate(samples, num_classes, directory, base, source_stage, device, *,
             test_condition, score="mls"):
    model, identity = classifier_from_ssl(Path(directory), base, source_stage, num_classes)
    model.to(device)
    path = Path(directory) / "linear" / source_stage / "latest.pt"
    state = read_checkpoint(path, identity)
    settings = base["recipe"]
    if state["progress"]["epoch"] != settings["linear"]["epochs"]:
        raise ValueError("Complete the linear probe before final test evaluation")
    model.head.load_state_dict(state["best"])
    runtime = settings["runtime"]
    batch_size = settings["linear"]["batch_size"]
    validation = make_dataset(samples, {"known_validation"}, base["condition"], base)
    test = make_dataset(samples, {"known_test", "unknown_test"}, test_condition, base)
    val_rows = predict_rows(model, loader(validation, runtime, device, batch_size=batch_size), device,
                            score=score, temperature=1.0)
    threshold = calibration_threshold(val_rows, target=settings["linear"]["known_acceptance"])
    rows = predict_rows(model, loader(test, runtime, device, batch_size=batch_size), device,
                        score=score, temperature=1.0)
    metrics = evaluate_test_rows(rows, num_classes, threshold)
    known = [row for row in rows if row["partition"] == "known_test"]
    by_difficulty = {}
    for difficulty in sorted({row["difficulty"] for row in rows if row["difficulty"]}):
        unknown = [row for row in rows if row["partition"] == "unknown_test" and row["difficulty"] == difficulty]
        by_difficulty[difficulty] = evaluate_test_rows(known + unknown, num_classes, threshold)["unknown_detection"]
    return {
        "profile": base["profile"], "training_condition": base["condition"], "test_condition": test_condition,
        "calibration_condition": base["condition"], "calibration_size": len(val_rows),
        "knownness_score": score, "greater_is_known": True, "threshold": threshold,
        "test_size": len(rows), "teacher_stage": source_stage, "teacher_sha256": identity["parent_sha256"],
        "config_sha256": base["config_sha256"], "data": base["data"],
        "linear_checkpoint": state["progress"], "linear_checkpoint_sha256": digest(path),
        **metrics, "by_difficulty": by_difficulty,
    }
