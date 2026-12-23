"""Run the two paired DINOv3 profiles with a shared explicit recipe."""

import argparse
import json
from pathlib import Path

from standard_vit.data import PARTITIONS
from standard_vit.production import add_training_evidence, authorize_training, bind_training_approval
from standard_vit.repro import exclusive_writer, json_digest, write_json
from standard_vit.semantic import add_probe_arguments

from .config import ALL_CANONICAL_PROFILES, CONDITIONS, DEFAULT, PENDING_ADAPTER_PROFILES, load_config
from .data import MultiCrop, SSLDataset, diagnostic_masks, read_study
from .linear import evaluate, export_features, fit_linear
from .trainer import base_identity, fit_ssl, select_device

TRAINING = {"ssl", "gram", "linear"}


def report(values):
    print(json.dumps(values, allow_nan=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    validate = sub.add_parser("validate-config")
    validate.add_argument("--config", type=Path, default=DEFAULT)
    for name in ("ssl", "gram", "linear", "evaluate", "features"):
        command = sub.add_parser(name)
        command.add_argument("--profile", choices=tuple(ALL_CANONICAL_PROFILES), required=True)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--config", type=Path, default=DEFAULT)
        command.add_argument("--device", default="cuda:0")
        if name in ("linear", "evaluate", "features"):
            command.add_argument("--source-stage", choices=("ssl", "gram"), default="ssl")
        if name in ("evaluate", "features"):
            command.add_argument("--test-condition", choices=("original", "foreground"))
            command.add_argument("--output", type=Path, required=True)
            if name == "evaluate":
                command.add_argument("--score", choices=("mls", "energy", "msp"), default="mls")
                add_probe_arguments(command)
            else:
                command.add_argument("--partition", choices=(*PARTITIONS, "final_test"), required=True)
                command.add_argument("--classifier-parameters", type=Path)
        else:
            command.add_argument("--pair-root", type=Path, help="Shared root of both runs. Defaults to the run directory's parent.")
            command.add_argument("--resume", action="store_true")
            command.add_argument("--authorize-training", action="store_true", required=True)
            add_training_evidence(command)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.action == "validate-config":
        report({"model": config["model"]["model_id"], "config_sha256": json_digest(config)})
        return
    if args.action == "evaluate" and args.output.suffix.lower() != ".json":
        parser.error("--output must be a JSON path")
    if args.action == "evaluate" and args.attribution and not args.probes:
        parser.error("--attribution requires --probes")
    if args.action == "features" and (args.output.suffix.lower() != ".parquet" or args.output.exists()):
        parser.error("--output must be a new Parquet path")
    verified = approval = approval_dir = None
    if args.action in TRAINING:
        stage, initialization = args.action, "scratch"
        approval_dir = args.run_dir / stage
        if stage == "gram":
            initialization = "completed_ssl"
        elif stage == "linear":
            initialization = f"frozen_ema_teacher:{args.source_stage}"
            approval_dir /= args.source_stage
            stage = f"linear:{args.source_stage}"
        cohort, receipt, approval = authorize_training(args, config, config["model"]["model_id"], stage, initialization)
        verified = (cohort, receipt)
    if args.profile in PENDING_ADAPTER_PROFILES:
        raise NotImplementedError(
            f"{args.profile} runtime E1-E5 preprocessing adapter is pending implementation; "
            "refusing to silently substitute original/foreground or square stretching."
        )
    device = select_device(args.device)
    condition = CONDITIONS[args.profile]
    with exclusive_writer(args.run_dir / "writer.lock"):
        samples, classes, manifest, data, exposure = read_study(args.data, verified=verified)
        if exposure["multi_label_selected_sources"]:
            raise ValueError("Resolve conflicting labels for repeated original images in the reviewed cohort")
        base = base_identity(config, data, args.profile, condition)
        if args.action in TRAINING:
            from convnextv2.cli import bind_pair

            pair_root = (args.pair_root or args.run_dir.resolve().parent) / "dinov3-pair"
            bind_pair(pair_root, {**base, "class_to_index": classes.classes})
            bind_training_approval(approval_dir, approval, resume=args.resume)
        report({"profile": args.profile, "condition": condition, "dataset": data, "exposure": exposure})
        if args.action in ("ssl", "gram"):
            gram = args.action == "gram"
            runtime = config["runtime"]
            transform = MultiCrop(config["crops"], anchor_size=config["gram"]["crop_size"] if gram else None,
                                  nearly_empty=runtime["nearly_empty_fraction"])
            train_rows = [row for row in samples if row.partition == "known_train"]
            masks = (diagnostic_masks(manifest, train_rows, runtime["diagnostic_samples"])
                     if condition == "foreground" else {})
            dataset = SSLDataset(train_rows, condition, transform, run_seed=config["seed"], masks=masks)
            fit_ssl(dataset, args.run_dir, base, device, gram=gram, resume=args.resume, report=report,
                    pair_root=pair_root)
        elif args.action == "linear":
            fit_linear(samples, len(classes.classes), args.run_dir, base, args.source_stage, device,
                       resume=args.resume, report=report)
        elif args.action == "features":
            export_features(samples, classes.classes, args.run_dir, base, args.source_stage, device,
                            condition=args.test_condition or condition, partition=args.partition, output=args.output,
                            classifier_parameters=args.classifier_parameters)
            report({"features": str(args.output), "profile": args.profile, "partition": args.partition})
        else:
            result = evaluate(samples, len(classes.classes), args.run_dir, base, args.source_stage, device,
                              test_condition=args.test_condition or condition, score=args.score,
                              probes=args.probes, study_path=args.data, attribution=args.attribution)
            write_json(args.output, result)
            report({"evaluation": str(args.output), "profile": args.profile, "score": args.score})
