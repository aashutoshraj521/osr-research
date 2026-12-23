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
from experiments.atlas import Atlas
from experiments.noise import load_canonical_wnids
from models import RESNET50_FEATURE_DIM
from osr.export import bind_export
from standard_vit.data import PARTITIONS
from standard_vit.features import feature_contract
from standard_vit.production import add_training_evidence, authorize_training, bind_training_approval
from standard_vit.repro import digest, exclusive_writer, json_digest, repeat_policy, write_json
from standard_vit.semantic import add_probe_arguments, study_diagnostics

from .buckets import load_bank, validate_bank_training_budget
from .config import DEFAULT, DYNAMIC_PROFILES, EVALUATIONS, PROFILES, load_config
from .data import DynamicDataset, read_geometry
from .evaluate import evaluate
from .schedule import transition_epochs
from .trainer import checkpoint_format_for, fit, load_best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("validate-config")
    check.add_argument("--config", type=Path, default=DEFAULT)
    for action in ("train", "evaluate", "features"):
        command = actions.add_parser(action)
        command.add_argument("--config", type=Path, default=DEFAULT)
        command.add_argument("--profile", choices=(*PROFILES, *DYNAMIC_PROFILES), required=True)
        command.add_argument("--repeat", type=int, default=1)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--bucket-bank", type=Path)
        command.add_argument("--noise-atlas", type=Path)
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
            command.add_argument("--dynamic-probes", type=Path)
            add_probe_arguments(command)

    args = parser.parse_args(argv)
    config = load_config(args.config)
    max_repeats = config.get("max_supported_repeats", config["repeats"])
    if args.action == "validate-config":
        summary = {"model": config["model"], "variant": config["variant"],
                   "profiles": DYNAMIC_PROFILES if "dynamic" in config else PROFILES,
                   "repeats": config["repeats"], "initial_repeats": config["repeats"],
                   "max_supported_repeats": max_repeats,
                   "reserved_additional_repeat_seeds": config.get("reserved_additional_repeat_seeds"),
                   "seed_policy": repeat_policy(1, run_prefix="resnet50-dynamic-v2" if "dynamic" in config else "resnet50"),
                   "config_sha256": json_digest(config)}
        if "batch_schedule" in config:
            sched = config["batch_schedule"]
            summary.update(
                recipe_kind="adaptive",
                checkpoint_format=checkpoint_format_for(config),
                batch_schedule_policy=sched["policy"],
                batch_schedule_version=sched["version"],
                lr_scaling_policy=sched["lr_scaling_policy"],
                max_effective_batch_size=sched["max_effective_batch_size"],
                transition_epochs=transition_epochs(sched),
            )
        report(summary)
        return
    if not 1 <= args.repeat <= max_repeats:
        parser.error("--repeat must select one of the supported paired seeds")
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

    dynamic = args.profile in DYNAMIC_PROFILES
    if dynamic != ("dynamic" in config) or dynamic != bool(args.bucket_bank) or (args.noise_atlas and not dynamic):
        parser.error("Match the versioned recipe and bucket bank to the dynamic profile")
    if args.action == "evaluate":
        if dynamic and (args.test_images or args.probes):
            parser.error("Dynamic evaluation accepts aligned --dynamic-probes")
        if not dynamic and args.dynamic_probes:
            parser.error("--dynamic-probes requires a dynamic profile")
    condition = (DYNAMIC_PROFILES if dynamic else PROFILES)[args.profile]
    if dynamic and (digest(args.bucket_bank) != config["dynamic"]["bucket_bank_sha256"] or
                    args.noise_atlas and digest(args.noise_atlas) != config["dynamic"]["noise_atlas_sha256"]):
        parser.error("Dynamic manifest checksum differs from the approved recipe")
    if dynamic and args.action == "train" and condition == "E5" and not args.noise_atlas:
        parser.error("E5 training requires the versioned --noise-atlas manifest")

    verified = approval = None
    if args.action == "train":
        stage = f"train:{args.profile}" if dynamic else "train"
        cohort, receipt, approval = authorize_training(args, config, config["model"], stage, "scratch")
        verified = (cohort, receipt)
    device = select_device(args.device)
    seed_run = f"resnet50{'-dynamic-v2' if dynamic else ''}:repeat-{args.repeat}"
    root = args.run_dir / f"repeat-{args.repeat}" / args.profile
    with exclusive_writer(root / "writer.lock"):
        samples, classes, manifest, data, exposure = read_study(
            args.data, verified=verified, include_training_geometry=not dynamic)
        if exposure["multi_label_selected_sources"]:
            raise ValueError("Resolve conflicting labels for repeated original images in the reviewed cohort")
        base = {
            "profile": args.profile, "condition": condition, "recipe": config, "seed_run": seed_run,
            "config_sha256": json_digest(config), "data": data, "class_to_index": classes.classes,
            "class_partitions": {name: sorted(values) for name, values in classes.partitions.items()},
        }
        settings = config["input"]
        atlas = None
        if dynamic:
            bank = load_bank(args.bucket_bank, config["dynamic"]["bucket_bank_sha256"], data)
            if args.action == "train":
                validate_bank_training_budget(bank, config)
            geometry = read_geometry(manifest, samples)
            if args.noise_atlas:
                wnids = load_canonical_wnids(manifest.parent / "class_mapping.json")
                atlas = Atlas(args.noise_atlas, args.bucket_bank, bank, classes.classes, wnids)
                atlas.verify_all()

        def dataset(rows, partitions, view, *, training=False, images=None):
            if dynamic:
                return DynamicDataset(rows, partitions, view, manifest, geometry, bank, training=training,
                                      seed_run=seed_run, atlas=atlas, known=classes.classes)
            return BucketDataset(rows, partitions, view, settings, images=images, training=training, seed_run=seed_run)

        if args.action == "train":
            bind_pair(args.run_dir, base)
            bind_training_approval(root, approval, resume=args.resume)
            train = dataset(samples, {"known_train"}, condition, training=True)
            validation = dataset(samples, {"known_validation"}, data["selection_condition"])
            report({**base, "exposure": exposure, "training": train.summary(), "validation": validation.summary()})
            fit(train, validation, root, base, device, resume=args.resume, report=report)
            return

        chosen = args.condition or (data["selection_condition"] if dynamic else condition)
        model, checkpoint = load_best(root, base, device)
        provenance = {**base, "checkpoint_sha256": checkpoint["sha256"], "checkpoint_epoch": checkpoint["epoch"],
                      "training_provenance": checkpoint["provenance"], "feature_dimension": RESNET50_FEATURE_DIM,
                      "logit_dimension": len(classes.classes), "evaluation_condition": chosen}
        provenance["feature_contract"] = feature_contract(provenance, model_id=config["model"],
                                                          normalization="native_adaptive_average_pool")
        if dynamic:
            provenance["feature_contract"].update(training_condition=args.profile,
                                                  reference_condition=data["selection_condition"])
        bind_export(provenance, model, getattr(args, "classifier_parameters", None))
        if args.action == "features":
            view_data = dataset(samples, {args.partition}, chosen)
            metadata = {"osr": json.dumps({**provenance, "partition": args.partition})}
            extract_features(model, view_data, base, device, "finetune", args.output, metadata)
        else:
            calibration_view = data["selection_condition"] if dynamic else condition
            validation = dataset(samples, {"known_validation"}, calibration_view)
            partitions = {"known_test", "unknown_test"}
            rows = [row for row in samples if row.partition in partitions]
            images = None
            if args.test_images:
                images, provenance["diagnostic_images_sha256"] = test_images(args.test_images, rows)
            test = dataset(rows, partitions, chosen, images=images)
            evaluation_id = f"{args.profile}/{chosen}" if dynamic else EVALUATIONS[condition, chosen]
            provenance.update(evaluation_id=evaluation_id, calibration_condition=calibration_view)
            metadata = {"osr": json.dumps({**provenance, "partitions": sorted(partitions)})}
            probes = {}
            if args.probes:
                probes["background_probes"] = study_diagnostics(model, samples, args.data, settings, device,
                                                                args.probes, attribution=args.attribution)
            if args.dynamic_probes:
                from .evaluate import dynamic_probes

                probes["background_probes"] = dynamic_probes(
                    model, dataset(rows, partitions, "foreground"), args.dynamic_probes, device)
            result = evaluate(model, validation, test, base, device, args.artifacts, metadata, args.energy_temperature)
            write_json(args.output, {**provenance, **result, **probes})
        report({"profile": args.profile, "checkpoint_sha256": checkpoint["sha256"], "output": str(args.output)})
