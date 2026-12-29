"""Run the two paired DINOv3 profiles with a shared explicit recipe."""

import argparse
import json
from pathlib import Path

from standard_vit.data import PARTITIONS
from standard_vit.production import add_training_evidence, authorize_training, bind_training_approval
from standard_vit.repro import exclusive_writer, json_digest, write_json
from standard_vit.semantic import add_probe_arguments

from .config import ALL_CANONICAL_PROFILES, CONDITIONS, DEFAULT, PENDING_ADAPTER_PROFILES, load_config
from .data import DynamicMultiCrop, DynamicSSLDataset, MultiCrop, SSLDataset, diagnostic_masks, read_study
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
        command.add_argument("--bucket-bank", type=Path, help="Stride-16 bucket bank JSON required for DINOV3-E2/E3/E5.")
        command.add_argument("--noise-atlas", type=Path, help="Verified noise atlas manifest JSON required for DINOV3-E5.")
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
    cond_code = ALL_CANONICAL_PROFILES[args.profile]
    if args.action in TRAINING and cond_code in {"E2", "E3", "E5"} and args.bucket_bank is None:
        parser.error(f"{args.profile} requires --bucket-bank (stride-16 aligned rectangular buckets)")
    if args.action in TRAINING and cond_code == "E5" and args.noise_atlas is None:
        parser.error("DINOV3-E5 requires --noise-atlas bound to the frozen bucket bank")
    device = select_device(args.device)
    condition = CONDITIONS[args.profile]
    dynamic = cond_code in {"E2", "E3", "E5"} or args.bucket_bank is not None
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
        dyn_bank = dyn_geom = dyn_atlas = None
        if dynamic:
            from experiments.adapters import load_atlas_for_bank, load_bucket_bank_dict, load_geometry_for_samples

            dyn_bank = load_bucket_bank_dict(args.bucket_bank, None, "dinov3")
            dyn_geom = load_geometry_for_samples(manifest, samples)
            if args.action in TRAINING and cond_code == "E5":
                dyn_atlas = load_atlas_for_bank(
                    args.noise_atlas, args.bucket_bank, dyn_bank, classes.classes, manifest.parent / "class_mapping.json"
                )
        if args.action in ("ssl", "gram"):
            from .knn import DINOv3KNNEvaluator
            from .linear import make_dataset as make_eval_dataset

            gram = args.action == "gram"
            runtime = config["runtime"]
            train_rows = [row for row in samples if row.partition == "known_train"]
            if dynamic:
                transform = DynamicMultiCrop(
                    config["crops"], anchor_size=config["gram"]["crop_size"] if gram else None,
                    nearly_empty=runtime["nearly_empty_fraction"],
                )
                dataset = DynamicSSLDataset(
                    train_rows, cond_code, transform, manifest, dyn_geom, dyn_bank,
                    run_seed=config["seed"], atlas=dyn_atlas, known=tuple(classes.classes.keys()),
                )
            else:
                transform = MultiCrop(config["crops"], anchor_size=config["gram"]["crop_size"] if gram else None,
                                      nearly_empty=runtime["nearly_empty_fraction"])
                masks = (diagnostic_masks(manifest, train_rows, runtime["diagnostic_samples"])
                         if condition == "foreground" else {})
                dataset = SSLDataset(train_rows, condition, transform, run_seed=config["seed"], masks=masks)
            sel_cond = data.get("selection_condition", "foreground")
            ref_ds = make_eval_dataset(
                samples, {"known_train"}, sel_cond, base, train=False,
                manifest=manifest if dynamic else None, geometry=dyn_geom, bank=dyn_bank,
            )
            val_ds = make_eval_dataset(
                samples, {"known_validation"}, sel_cond, base, train=False,
                manifest=manifest if dynamic else None, geometry=dyn_geom, bank=dyn_bank,
            )
            knn_evaluator = DINOv3KNNEvaluator(
                ref_ds, val_ds, num_classes=len(classes.classes), runtime=runtime,
                knn_config=config["validation"], selection_condition=sel_cond,
                device=device, seed_run=str(config["seed"]),
            )
            fit_ssl(dataset, args.run_dir, base, device, gram=gram, resume=args.resume, report=report,
                    pair_root=pair_root, knn_evaluator=knn_evaluator)
        elif args.action == "linear":
            fit_linear(samples, len(classes.classes), args.run_dir, base, args.source_stage, device,
                       resume=args.resume, report=report, manifest=manifest if dynamic else None,
                       geometry=dyn_geom, bank=dyn_bank, atlas=dyn_atlas, known=tuple(classes.classes.keys()))
        elif args.action == "features":
            export_features(samples, classes.classes, args.run_dir, base, args.source_stage, device,
                            condition=args.test_condition or condition, partition=args.partition, output=args.output,
                            classifier_parameters=args.classifier_parameters,
                            manifest=manifest if dynamic else None, geometry=dyn_geom, bank=dyn_bank)
            report({"features": str(args.output), "profile": args.profile, "partition": args.partition})
        else:
            result = evaluate(samples, len(classes.classes), args.run_dir, base, args.source_stage, device,
                              test_condition=args.test_condition or condition, score=args.score,
                              probes=args.probes, study_path=args.data, attribution=args.attribution,
                              overlay_dir=args.overlay_dir, osr_calibration=args.osr_calibration,
                              manifest=manifest if dynamic else None, geometry=dyn_geom, bank=dyn_bank)
            write_json(args.output, result)
            report({"evaluation": str(args.output), "profile": args.profile, "score": args.score})
