"""Known-label linear probe, evaluation and feature export on a frozen EMA teacher."""

import json
import time
from pathlib import Path

import torch
from experiments.checkpointing import classification_validation, publish_checkpoint, recover_best, stage_monitor
from experiments.q8 import at_limit, completed, early_only, epochs, horizon
from optimization import warmup_cosine_lr_multiplier
from torch.nn import functional as F

from models import DinoLinearClassifier, build_dinov3
from standard_vit.data import PairedDataset
from standard_vit.features import feature_contract
from standard_vit.metrics import calibration_threshold, evaluate_test_rows, predict_rows
from standard_vit.repro import atomic_write, capture_rng, digest, initialize_rng, restore_rng, seed
from standard_vit.semantic import study_diagnostics

from .data import loader
from .trainer import check_resume, checkpoint_state, completed_ssl, read_checkpoint, resume_provenance, stage_identity


def linear_input(config):
    return {
        "flip_probability": config["crops"]["flip_probability"],
        "mean": config["crops"]["mean"], "std": config["crops"]["std"],
        "resampling": config["linear"]["resampling"],
    }


def make_dataset(samples, partitions, condition, base, *, train=False,
                 manifest=None, geometry=None, bank=None, atlas=None, known=()):
    config = base["recipe"]
    if bank is not None and manifest is not None and geometry is not None:
        from experiments.adapters import SharedDynamicDataset

        return SharedDynamicDataset(
            samples, partitions, condition, manifest, geometry, bank,
            arch_key="dinov3", mean=config["crops"]["mean"], std=config["crops"]["std"],
            flip_probability=float(config["crops"]["flip_probability"]) if train else 0.0,
            training=train, seed_run=str(config["seed"]), atlas=atlas, known=known,
        )
    return PairedDataset(samples, partitions, condition, linear_input(config), run=str(config["seed"]), training=train)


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


def fit_linear(samples, num_classes, directory, base, source_stage, device, *, resume=False, report=print,
               manifest=None, geometry=None, bank=None, atlas=None, known=()):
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
    fit = make_dataset(samples, {"known_train"}, base["condition"], base, train=True,
                       manifest=manifest, geometry=geometry, bank=bank, atlas=atlas, known=known)
    validation = make_dataset(samples, {"known_validation", "unknown_validation"}, base["data"]["selection_condition"], base,
                              manifest=manifest, geometry=geometry, bank=bank)
    if not len(fit) or not len(validation):
        raise ValueError("Linear training requires nonempty known training and validation partitions")
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=opts["lr"], weight_decay=0, foreach=False)
    if early_only(opts):
        # The probe advances once per epoch. Preserve T_max's inclusive endpoint.
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda epoch: warmup_cosine_lr_multiplier(
                epoch, horizon(opts, "epochs") + 1, warmup_updates=0, min_lr_ratio=opts["lr_floor_ratio"]))
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opts["epochs"])
    generator = torch.Generator()
    progress = {"epoch": 0, "best_epoch": 0, "best_top1": -1.0}
    monitor = stage_monitor("dinov3:linear_probe", opts)
    best = None
    best_sha = None
    global_step = 0
    provenance = resume_provenance(device)
    if resume:
        state = read_checkpoint(path, identity)
        check_resume(state, provenance)
        model.head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], generator, device)
        progress, best = state["progress"], state["best"]
        monitor.load_state(state["selection"])
        best_sha = state["best_sha256"]
        recover_best(path.with_name(f"best-{progress['best_epoch']:06}.pt"), path.with_name("best.pt"), best_sha)
        global_step = state["global_step"]
    for epoch in epochs(opts, progress["epoch"]):
        if monitor.stopped:
            break
        model.train()
        fit.epoch = epoch
        if hasattr(fit, "batch_sampler") and getattr(fit, "operation", "E1") != "E1":
            batches = loader(fit, runtime, device, batch_sampler=fit.batch_sampler(opts["batch_size"]))
            val_batches = loader(validation, runtime, device, batch_sampler=validation.batch_sampler(opts["batch_size"]))
        else:
            generator.manual_seed(seed("dinov3_linear_order", run=str(settings["seed"]), epoch=epoch, stream="shuffle"))
            order = torch.randperm(len(fit), generator=generator).tolist()
            batches = loader(fit, runtime, device, sampler=order, batch_size=opts["batch_size"])
            val_batches = loader(validation, runtime, device, batch_size=opts["batch_size"])
        started = time.perf_counter()
        train_loss = 0.0
        train_correct = 0
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["image"].to(device, non_blocking=True))
            targets = batch["label"].to(device, non_blocking=True)
            train_correct += int((logits.argmax(1) == targets).sum())
            loss = F.cross_entropy(logits, targets)
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite linear probe loss")
            loss.backward()
            optimizer.step()
            global_step += 1
            train_loss += loss.item() * len(targets)
        scheduler.step()
        metrics = classification_validation(model, val_batches, device)
        metrics.update(train_top1=train_correct / len(fit), train_loss=train_loss / len(fit),
                       learning_rate=scheduler.get_last_lr()[0], effective_batch_size=opts["batch_size"],
                       accumulation=1, epoch_seconds=time.perf_counter() - started)
        accuracy = metrics["validation_top1"]
        progress["epoch"] = epoch + 1
        previous_best_epoch = progress["best_epoch"]
        if monitor.observe(epoch + 1, {**metrics, "train_loss": train_loss / len(fit)}, limit=at_limit(opts, epoch + 1, "epochs")):
            progress.update(best_top1=accuracy, best_epoch=epoch + 1)
            best = {key: value.detach().cpu().clone() for key, value in model.head.state_dict().items()}
            selected = path.with_name(f"best-{epoch + 1:06}.pt")
            checkpoint_state(selected, identity, progress=progress, model=model.state_dict(), head=best, metrics=metrics)
            best_sha = digest(selected)
        checkpoint_state(path, identity, selection=monitor.state, progress=progress, best_sha256=best_sha, global_step=global_step, model=model.state_dict(), head=model.head.state_dict(), best=best,
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         rng=capture_rng(device, generator), resume_provenance=provenance)
        publish_checkpoint(path, path.with_name("last.pt"))
        selected = path.with_name(f"best-{progress['best_epoch']:06}.pt")
        publish_checkpoint(selected, path.with_name("best.pt"))
        if previous_best_epoch and previous_best_epoch != progress["best_epoch"]:
            path.with_name(f"best-{previous_best_epoch:06}.pt").unlink(missing_ok=True)
        report({**progress, "known_validation_top1": accuracy, "train_cross_entropy": train_loss / len(fit)})

    selected = path.with_name(f"best-{progress['best_epoch']:06}.pt")
    if digest(selected) != best_sha:
        raise ValueError("Best linear checkpoint failed integrity verification")
    model.load_state_dict(read_checkpoint(selected, identity)["model"], strict=True)


def load_probe(num_classes, directory, base, source_stage, device):
    model, identity = classifier_from_ssl(Path(directory), base, source_stage, num_classes)
    path = Path(directory) / "linear" / source_stage / "latest.pt"
    state = read_checkpoint(path, identity)
    if not completed(base["recipe"]["linear"], state, state["progress"]["epoch"], "epochs"):
        raise ValueError("Complete the linear probe before final test evaluation")
    selected = path.with_name(f"best-{state['progress']['best_epoch']:06}.pt")
    if digest(selected) != state["best_sha256"] or digest(path.with_name("best.pt")) != state["best_sha256"]:
        raise ValueError("Missing or corrupt best linear checkpoint")
    best_state = read_checkpoint(selected, identity)
    if best_state["progress"]["best_epoch"] != state["progress"]["best_epoch"]:
        raise ValueError("Best linear checkpoint disagrees with resume state")
    model.load_state_dict(best_state["model"], strict=True)
    provenance = {"teacher_stage": source_stage, "teacher_sha256": identity["parent_sha256"],
                  "linear_checkpoint": state["progress"], "linear_checkpoint_sha256": state["best_sha256"]}
    return model.to(device).eval(), provenance


def _eval_batches(dataset, runtime, device, batch_size):
    if hasattr(dataset, "batch_sampler") and getattr(dataset, "operation", "E1") != "E1":
        return loader(dataset, runtime, device, batch_sampler=dataset.batch_sampler(batch_size))
    return loader(dataset, runtime, device, batch_size=batch_size)


def evaluate(samples, num_classes, directory, base, source_stage, device, *,
             test_condition, score="mls", probes=None, study_path=None, attribution=False,
             overlay_dir=None, osr_calibration=None,
             manifest=None, geometry=None, bank=None):
    model, provenance = load_probe(num_classes, directory, base, source_stage, device)
    settings = base["recipe"]
    runtime = settings["runtime"]
    batch_size = settings["linear"]["batch_size"]
    cal_condition = base["condition"] if base["condition"] in {"original", "foreground"} else base["data"]["selection_condition"]
    validation = make_dataset(samples, {"known_validation"}, cal_condition, base,
                              manifest=manifest, geometry=geometry, bank=bank)
    test = make_dataset(samples, {"known_test", "unknown_test"}, test_condition, base,
                        manifest=manifest, geometry=geometry, bank=bank)
    val_rows = predict_rows(model, _eval_batches(validation, runtime, device, batch_size), device,
                            score=score, temperature=1.0)
    threshold = calibration_threshold(val_rows, target=settings["linear"]["known_acceptance"])
    rows = predict_rows(model, _eval_batches(test, runtime, device, batch_size), device,
                        score=score, temperature=1.0)
    from osr.evaluation import secondary_scores

    metrics = evaluate_test_rows(rows, num_classes, threshold)
    metrics.update(secondary_scores(val_rows, rows, num_classes, threshold, method=score,
                                    identity={**base, "checkpoint_sha256": provenance["linear_checkpoint_sha256"]}))
    known = [row for row in rows if row["partition"] == "known_test"]
    by_difficulty = {}
    for difficulty in sorted({row["difficulty"] for row in rows if row["difficulty"]}):
        unknown = [row for row in rows if row["partition"] == "unknown_test" and row["difficulty"] == difficulty]
        by_difficulty[difficulty] = evaluate_test_rows(known + unknown, num_classes, threshold)["unknown_detection"]
    result = {
        "profile": base["profile"], "training_condition": base["condition"], "test_condition": test_condition,
        "calibration_condition": cal_condition, "calibration_size": len(val_rows),
        "knownness_score": score, "greater_is_known": True, "threshold": threshold,
        "test_size": len(rows), "config_sha256": base["config_sha256"], "data": base["data"], **provenance,
        **metrics, "by_difficulty": by_difficulty,
    }
    if probes is not None:
        result["background_probes"] = study_diagnostics(
            model, samples, study_path, linear_input(settings), device, probes,
            attribution=attribution,
            overlay_dir=overlay_dir,
            osr_calibration=osr_calibration,
            expected_checkpoint_sha256=provenance.get("checkpoint_sha256"),
        )
    return result


@torch.inference_mode()
def export_features(samples, class_to_index, directory, base, source_stage, device, *, condition, partition, output,
                    classifier_parameters=None, manifest=None, geometry=None, bank=None):
    from convnextv2.evaluate import FeatureArtifact
    from osr.export import bind_export, classifier_input

    model, provenance = load_probe(len(class_to_index), directory, base, source_stage, device)
    partitions = {"known_test", "unknown_test"} if partition == "final_test" else {partition}
    dataset = make_dataset(samples, partitions, condition, base,
                           manifest=manifest, geometry=geometry, bank=bank)
    if not len(dataset):
        raise ValueError("Cannot export features for an empty partition")
    settings = base["recipe"]
    metadata = {**base, **provenance, "class_to_index": class_to_index,
                "evaluation_condition": condition, "export_condition": condition, "partition": partition,
                "feature_dimension": model.num_features, "stage": f"linear:{source_stage}",
                "checkpoint_sha256": provenance["linear_checkpoint_sha256"]}
    ref_cond = base["condition"] if base["condition"] in {"original", "foreground"} else base["data"].get("selection_condition", condition)
    metadata["feature_contract"] = feature_contract(metadata, model_id=settings["model"]["model_id"],
                                                    normalization="cls_final_layer_norm",
                                                    reference_condition=ref_cond)
    bind_export(metadata, model, classifier_parameters)

    def write(stream):
        with FeatureArtifact(stream, {"osr": json.dumps(metadata)}) as sink:
            batches = _eval_batches(dataset, settings["runtime"], device, settings["linear"]["batch_size"])
            for batch in batches:
                logits, features = model.forward_with_features(batch["image"].to(device))
                if not logits.isfinite().all() or not features.isfinite().all():
                    raise FloatingPointError("Nonfinite DINOv3 export vectors")
                sink(batch, features, logits.float(), classifier_input=classifier_input(metadata, features))

    atomic_write(output, write)
