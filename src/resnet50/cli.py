"""Train and evaluate scratch ResNet-50 on the shared paired cohort."""

import argparse
import json
import math
from pathlib import Path

from convnextv2.cli import bind_pair, report, test_images
from convnextv2.data import BucketDataset
from convnextv2.evaluate import extract_features
from dinov3.data import read_study
from dinov3.trainer import select_device
from models import RESNET50_FEATURE_DIM
from standard_vit.data import PARTITIONS
from standard_vit.features import feature_contract
from standard_vit.production import add_training_evidence, authorize_training, bind_training_approval
from standard_vit.repro import exclusive_writer, json_digest, write_json
from standard_vit.semantic import add_probe_arguments, study_diagnostics

from .config import DEFAULT, EVALUATIONS, PROFILES, load_config
from .evaluate import evaluate
from .trainer import fit, load_best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("validate-config")
    check.add_argument("--config", type=Path, default=DEFAULT)
    for action in ("train", "evaluate", "features"):
        command = actions.add_parser(action)
        command.add_argument("--config", type=Path, default=DEFAULT)
        command.add_argument("--profile", choices=PROFILES, required=True)
        command.add_argument("--repeat", type=int, default=1)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--device", default="cuda:0")
        if action == "train":
            command.add_argument("--resume", action="store_true")
            command.add_argument("--authorize-training", action="store_true", required=True)
            add_training_evidence(command)
        else:
            command.add_argument("--condition", choices=tuple(PROFILES.values()))
            command.add_argument("--output", type=Path, required=True)
        if action == "features":
            command.add_argument("--partition", choices=PARTITIONS, required=True)
            command.add_argument("--classifier-parameters", type=Path)
        if action == "evaluate":
            command.add_argument("--artifacts", type=Path, required=True)
            command.add_argument("--energy-temperature", type=float, default=1.0)
            command.add_argument("--test-images", type=Path)
            add_probe_arguments(command)

    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.action == "validate-config":
        report({"model": config["model"], "variant": config["variant"], "profiles": PROFILES,
                "repeats": config["repeats"], "config_sha256": json_digest(config)})
        return
    if not 1 <= args.repeat <= config["repeats"]:
        parser.error("--repeat must select one of the configured paired seeds")
    if args.action == "evaluate" and not 0 < args.energy_temperature < math.inf:
        parser.error("--energy-temperature must be positive and finite")
    if args.action == "evaluate" and args.attribution and not args.probes:
        parser.error("--attribution requires --probes")
    outputs = []
    if args.action == "evaluate":
        outputs = [(args.output, ".json"), (args.artifacts, ".parquet")]
    if args.action == "features":
        outputs = [(args.output, ".parquet")]
    if any(path.exists() or path.suffix.lower() != suffix for path, suffix in outputs):
        parser.error("Use new .json metrics and .parquet artifact paths")

    verified = approval = None
    if args.action == "train":
        cohort, receipt, approval = authorize_training(args, config, config["model"], "train", "scratch")
        verified = (cohort, receipt)
    device = select_device(args.device)
    condition = PROFILES[args.profile]
    seed_run = f"resnet50:repeat-{args.repeat}"
    root = args.run_dir / f"repeat-{args.repeat}" / args.profile
    with exclusive_writer(root / "writer.lock"):
        samples, classes, _, data, exposure = read_study(args.data, verified=verified)
        if exposure["multi_label_selected_sources"]:
            raise ValueError("Resolve conflicting labels for repeated original images in the reviewed cohort")
        base = {
            "profile": args.profile, "condition": condition, "recipe": config, "seed_run": seed_run,
            "config_sha256": json_digest(config), "data": data, "class_to_index": classes.classes,
            "class_partitions": {name: sorted(values) for name, values in classes.partitions.items()},
        }
        settings = config["input"]
        if args.action == "train":
            bind_pair(args.run_dir, base)
            bind_training_approval(root, approval, resume=args.resume)
            train = BucketDataset(samples, {"known_train"}, condition, settings, training=True, seed_run=seed_run)
            validation = BucketDataset(samples, {"known_validation"}, data["selection_condition"], settings,
                                       seed_run=seed_run)
            report({**base, "exposure": exposure, "training": train.summary(), "validation": validation.summary()})
            fit(train, validation, root, base, device, resume=args.resume, report=report)
            return

        chosen = args.condition or condition
        model, checkpoint = load_best(root, base, device)
        provenance = {**base, "checkpoint_sha256": checkpoint["sha256"], "checkpoint_epoch": checkpoint["epoch"],
                      "training_provenance": checkpoint["provenance"], "feature_dimension": RESNET50_FEATURE_DIM,
                      "logit_dimension": len(classes.classes), "evaluation_condition": chosen}
        provenance["feature_contract"] = feature_contract(provenance, model_id=config["model"],
                                                          normalization="native_adaptive_average_pool")
        if args.action == "features":
            from osr.export import bind_export

            bind_export(provenance, model, args.classifier_parameters)
            dataset = BucketDataset(samples, {args.partition}, chosen, settings, seed_run=seed_run)
            metadata = {"osr": json.dumps({**provenance, "partition": args.partition})}
            extract_features(model, dataset, base, device, "finetune", args.output, metadata)
        else:
            validation = BucketDataset(samples, {"known_validation"}, condition, settings, seed_run=seed_run)
            partitions = {"known_test", "unknown_test"}
            rows = [row for row in samples if row.partition in partitions]
            images = None
            if args.test_images:
                images, provenance["diagnostic_images_sha256"] = test_images(args.test_images, rows)
            test = BucketDataset(rows, partitions, chosen, settings, images=images, seed_run=seed_run)
            provenance.update(evaluation_id=EVALUATIONS[condition, chosen], calibration_condition=condition)
            metadata = {"osr": json.dumps({**provenance, "partitions": sorted(partitions)})}
            probes = {}
            if args.probes:
                probes["background_probes"] = study_diagnostics(model, samples, args.data, settings, device,
                                                                args.probes, attribution=args.attribution)
            result = evaluate(model, validation, test, base, device, args.artifacts, metadata, args.energy_temperature)
            write_json(args.output, {**provenance, **result, **probes})
        report({"profile": args.profile, "checkpoint_sha256": checkpoint["sha256"], "output": str(args.output)})
