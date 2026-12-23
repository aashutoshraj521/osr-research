"""Known-label linear probe, evaluation and feature export on a frozen EMA teacher."""

import json
from pathlib import Path

import torch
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
    validation = make_dataset(samples, {"known_validation"}, base["data"]["selection_condition"], base,
                              manifest=manifest, geometry=geometry, bank=bank)
    if not len(fit) or not len(validation):
        raise ValueError("Linear training requires nonempty known training and validation partitions")
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=opts["lr"], weight_decay=0, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opts["epochs"])
    generator = torch.Generator()
    progress = {"epoch": 0, "best_epoch": 0, "best_top1": -1.0}
    best = None
    provenance = resume_provenance(device)
    if resume:
        state = read_checkpoint(path, identity)
        check_resume(state, provenance)
        model.head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], generator, device)
        progress, best = state["progress"], state["best"]
    for epoch in range(progress["epoch"], opts["epochs"]):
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
        accuracy = top1(model, val_batches, device)
        progress["epoch"] = epoch + 1
        if accuracy > progress["best_top1"]:
            progress.update(best_top1=accuracy, best_epoch=epoch + 1)
            best = {key: value.detach().cpu().clone() for key, value in model.head.state_dict().items()}
        checkpoint_state(path, identity, progress=progress, head=model.head.state_dict(), best=best,
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         rng=capture_rng(device, generator), resume_provenance=provenance)
        report({**progress, "known_validation_top1": accuracy, "train_cross_entropy": train_loss / len(fit)})


def load_probe(num_classes, directory, base, source_stage, device):
    model, identity = classifier_from_ssl(Path(directory), base, source_stage, num_classes)
    path = Path(directory) / "linear" / source_stage / "latest.pt"
    state = read_checkpoint(path, identity)
    if state["progress"]["epoch"] != base["recipe"]["linear"]["epochs"]:
        raise ValueError("Complete the linear probe before final test evaluation")
    model.head.load_state_dict(state["best"], strict=True)
    provenance = {"teacher_stage": source_stage, "teacher_sha256": identity["parent_sha256"],
                  "linear_checkpoint": state["progress"], "linear_checkpoint_sha256": digest(path)}
    return model.to(device).eval(), provenance


def _eval_batches(dataset, runtime, device, batch_size):
    if hasattr(dataset, "batch_sampler") and getattr(dataset, "operation", "E1") != "E1":
        return loader(dataset, runtime, device, batch_sampler=dataset.batch_sampler(batch_size))
    return loader(dataset, runtime, device, batch_size=batch_size)


def evaluate(samples, num_classes, directory, base, source_stage, device, *,
             test_condition, score="mls", probes=None, study_path=None, attribution=False,
             manifest=None, geometry=None, bank=None):
    model, provenance = load_probe(num_classes, directory, base, source_stage, device)
    settings = base["recipe"]
    runtime = settings["runtime"]
    batch_size = settings["linear"]["batch_size"]
    cal_condition = base["data"]["selection_condition"] if base["condition"] == "E5" else base["condition"]
    validation = make_dataset(samples, {"known_validation"}, cal_condition, base,
                              manifest=manifest, geometry=geometry, bank=bank)
    test = make_dataset(samples, {"known_test", "unknown_test"}, test_condition, base,
                        manifest=manifest, geometry=geometry, bank=bank)
    val_rows = predict_rows(model, _eval_batches(validation, runtime, device, batch_size), device,
                            score=score, temperature=1.0)
    threshold = calibration_threshold(val_rows, target=settings["linear"]["known_acceptance"])
    rows = predict_rows(model, _eval_batches(test, runtime, device, batch_size), device,
                        score=score, temperature=1.0)
    metrics = evaluate_test_rows(rows, num_classes, threshold)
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
        result["background_probes"] = study_diagnostics(model, samples, study_path, linear_input(settings), device,
                                                        probes, attribution=attribution)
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
