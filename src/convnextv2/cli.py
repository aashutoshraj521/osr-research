"""Run the finalized ConvNeXt V2-Base FG-FCMAE pipeline through shared OSR data and metrics."""

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import time

from dinov3.data import read_study, training_geometry
from dinov3.trainer import select_device
from osr.export import bind_export
from standard_vit.data import PARTITIONS, rooted
from standard_vit.features import feature_contract
from standard_vit.production import add_training_evidence, authorize_training, bind_training_approval
from standard_vit.repro import digest, exclusive_writer, json_digest, write_json
from standard_vit.semantic import add_probe_arguments, study_diagnostics

from .config import ALL_CANONICAL_PROFILES, DEFAULT, PENDING_ADAPTER_PROFILES, PROFILES, load_config, loss_settings, require_budget
from .data import BucketDataset, PackedMaskIndex
from .diagnostics import reconstruct
from .evaluate import evaluate, extract_features, load_model
from .trainer import fit

TRAINING = {"pretrain", "finetune"}


def report(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def test_images(path, rows):
    images = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"instance_id", "image"} <= set(reader.fieldnames or ()):
            raise ValueError("Diagnostic image CSV needs instance_id and image columns")
        for row in reader:
            iid = row["instance_id"]
            if iid in images:
                raise ValueError(f"Duplicate diagnostic instance: {iid}")
            images[iid] = rooted(path.parent, row["image"])
    if images.keys() != {row.instance_id for row in rows}:
        raise ValueError("Diagnostic images must cover exactly the same approved final test instances")
    identity = json_digest({iid: digest(image) for iid, image in images.items()})
    return images, identity


def bind_pair(directory, base):
    """Both profiles under a run root use the same recipe and approved cohort."""
    identity = {key: base[key] for key in ("config_sha256", "data", "class_to_index")}
    contract = directory / "pair.json"
    with exclusive_writer(directory / "pair.lock"):
        if contract.exists():
            if json.loads(contract.read_text(encoding="utf-8")) != identity:
                raise ValueError("Use the same config and data for both profiles under one --run-dir")
        else:
            write_json(contract, identity)


def checked_mask_index(manifest, rows, root):
    start = time.perf_counter()
    masks = PackedMaskIndex(manifest, rows)
    audit = masks.audit(rows)
    audit["seconds"] = time.perf_counter() - start
    audit_path = root / "mask-audit.json"
    write_json(audit_path, audit)
    if audit["invalid_instances"]:
        raise ValueError(f"{audit['invalid_instances']} invalid or missing target-instance masks. "
                         f"See {audit_path}. Resolve the shared reviewed cohort before either profile trains.")
    report({"mask_audit": str(audit_path), "checked_instances": audit["checked_instances"],
            "mask_audit_seconds": audit["seconds"]})
    return masks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    validate = sub.add_parser("validate-config")
    validate.add_argument("--config", type=Path, default=DEFAULT)
    for name in ("pretrain", "finetune", "evaluate", "features", "reconstruct"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--profile", choices=tuple(ALL_CANONICAL_PROFILES), required=True)
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--run-dir", type=Path, required=True)
        cmd.add_argument("--config", type=Path, default=DEFAULT)
        cmd.add_argument("--device", default="cuda:0")
        cmd.add_argument("--bucket-bank", type=Path, help="Stride-32 bucket bank JSON required for CONVNEXTV2-E2/E3/E5.")
        cmd.add_argument("--noise-atlas", type=Path, help="Verified noise atlas manifest JSON required for CONVNEXTV2-E5.")
        if name in TRAINING:
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument("--authorize-training", action="store_true", required=True)
            add_training_evidence(cmd)
        else:
            cmd.add_argument("--output", type=Path, required=True)
            cmd.add_argument("--condition", choices=("original", "foreground", "E1", "E2", "E3", "E4", "E5"))
        if name == "evaluate":
            cmd.add_argument("--artifacts", type=Path, required=True)
            cmd.add_argument("--test-images", type=Path)
            add_probe_arguments(cmd)
        if name == "features":
            cmd.add_argument("--stage", choices=("pretrain", "finetune"), required=True)
            cmd.add_argument("--partition", choices=PARTITIONS, required=True)
            cmd.add_argument("--classifier-parameters", type=Path)
        if name == "reconstruct":
            cmd.add_argument("--partition", choices=("known_train", "known_validation"), default="known_validation")
            cmd.add_argument("--grids", type=int, default=0)
            cmd.add_argument("--grid-dir", type=Path)
    args = parser.parse_args(argv)
    action = args.action
    config = load_config(args.config)
    if action == "validate-config":
        report({"model": config["model"], "config_sha256": json_digest(config), **loss_settings(config)})
        return
    if action == "evaluate" and args.attribution and not args.probes:
        parser.error("--attribution requires --probes")
    if action in TRAINING:
        require_budget(config, action)
    elif config["runtime"]["micro_batch_size"] is None:
        parser.error("Set a micro_batch_size in the resolved recipe")
    if action == "reconstruct" and (args.grids < 0 or (args.grids and args.grid_dir is None)):
        parser.error("--grids needs a nonnegative count and --grid-dir when positive")
    cond_code = ALL_CANONICAL_PROFILES[args.profile]
    if cond_code in {"E2", "E3", "E5"} and action in TRAINING and args.bucket_bank is None:
        parser.error(f"{args.profile} requires --bucket-bank (stride-32 aligned buckets >= 64)")
    if cond_code == "E5" and action in TRAINING and args.noise_atlas is None:
        parser.error("CONVNEXTV2-E5 requires --noise-atlas bound to the frozen bucket bank")
    outputs = []
    if action not in TRAINING:
        outputs.append((args.output, ".parquet" if action == "features" else ".json"))
        if action == "evaluate":
            outputs.append((args.artifacts, ".parquet"))
        if any(path.suffix.lower() != suffix for path, suffix in outputs):
            parser.error("Use .json for metrics and .parquet for feature artifacts")
        if any(path.exists() for path, _ in outputs):
            parser.error("Evaluation output paths must be new")
        if action == "reconstruct" and args.grids and args.grid_dir.exists():
            parser.error("Use a new grid directory")
    verified = approval = None
    if action in TRAINING:
        stage = action
        initialization = "scratch" if action == "pretrain" else "completed_fcmae"
        cohort, receipt, approval = authorize_training(args, config, config["model"], stage, initialization)
        verified = (cohort, receipt)
    device = select_device(args.device)
    condition = PROFILES[args.profile]
    root = args.run_dir / args.profile
    with exclusive_writer(root / "writer.lock"), ExitStack() as resources:
        samples, classes, manifest, data, exposure = read_study(args.data, include_training_geometry=False,
                                                               verified=verified)
        base = {
            "profile": args.profile, "condition": condition, "recipe": config,
            "config_sha256": json_digest(config), "data": data, "class_to_index": classes.classes,
        }
        settings = config["input"]
        weighted = loss_settings(config)["reconstruction_loss"] == "foreground_weighted"
        require_masks = weighted and action in {"pretrain", "reconstruct"}
        masks = None
        if require_masks:
            partitions = {"known_train", "known_validation"} if action == "pretrain" else {args.partition}
            eligible = [row for row in samples if row.partition in partitions]
            masks = checked_mask_index(manifest, eligible, root)
            resources.callback(masks.close)
        bind_pair(args.run_dir, base)
        if action in TRAINING:
            bind_training_approval(root / stage, approval, resume=args.resume)
            if require_masks:
                exposure["training_geometry"] = training_geometry(manifest, samples)
            if args.bucket_bank is not None or cond_code in {"E2", "E3", "E5"}:
                from experiments.adapters import (
                    SharedDynamicDataset, close_dataset_masks, load_atlas_for_bank,
                    load_bucket_bank_dict, load_geometry_for_samples,
                )

                bank = load_bucket_bank_dict(args.bucket_bank, None, "convnextv2")
                geometry = load_geometry_for_samples(manifest, samples)
                atlas = None
                if cond_code == "E5":
                    atlas = load_atlas_for_bank(
                        args.noise_atlas, args.bucket_bank, bank, classes.classes, manifest.parent / "class_mapping.json"
                    )
                train = SharedDynamicDataset(
                    samples, {"known_train"}, cond_code, manifest, geometry, bank,
                    arch_key="convnextv2", mean=settings["mean"], std=settings["std"],
                    flip_probability=float(settings["flip_probability"]), training=True,
                    seed_run=f"convnextv2:{stage}", atlas=atlas, known=tuple(classes.classes.keys()),
                    include_fg_mask=True, read_masks_for_e1_diag=True,
                )
                validation = SharedDynamicDataset(
                    samples, ({"known_validation"} if stage == "pretrain" else {"known_validation", "unknown_validation"}), data["selection_condition"], manifest, geometry, bank,
                    arch_key="convnextv2", mean=settings["mean"], std=settings["std"],
                    flip_probability=0.0, training=False, seed_run=f"convnextv2:{stage}",
                    include_fg_mask=True, read_masks_for_e1_diag=True,
                )
                resources.callback(lambda: close_dataset_masks(train))
                resources.callback(lambda: close_dataset_masks(validation))
            else:
                train = BucketDataset(samples, {"known_train"}, condition, settings, training=True,
                                      masks=masks, require_masks=require_masks)
                validation = BucketDataset(samples, ({"known_validation"} if stage == "pretrain" else {"known_validation", "unknown_validation"}), data["selection_condition"], settings,
                                           masks=masks, require_masks=require_masks)
            report({**base, "exposure": exposure, "training": train.summary(), "validation": validation.summary()})
            fit(train, validation, root, base, action, device, resume=args.resume, report=report)
            return
        stage = args.stage if action == "features" else ("finetune" if action == "evaluate" else "pretrain")
        model, checkpoint = load_model(root, base, stage, device)
        chosen = args.condition or condition
        provenance = {**base, "checkpoint_sha256": checkpoint["sha256"],
                      "stage": stage, "evaluation_condition": chosen}
        ref_cond = condition if condition in {"original", "foreground"} else data.get("selection_condition", chosen)
        provenance["feature_contract"] = feature_contract(
            {**provenance, "seed_run": f"convnextv2:{provenance['stage']}"}, model_id=config["model"], logits=stage == "finetune",
            normalization=("spatial_mean_then_affine_layer_norm" if stage == "finetune"
                           else "spatial_mean_then_nonaffine_layer_norm_eps_1e-6"),
            reference_condition=ref_cond,
        )
        use_dynamic = args.bucket_bank is not None or cond_code in {"E2", "E3", "E5"}
        cal_condition = data["selection_condition"] if condition == "E5" else condition
        dyn_bank = dyn_geom = None
        if use_dynamic:
            from experiments.adapters import (
                SharedDynamicDataset, close_dataset_masks, load_bucket_bank_dict, load_geometry_for_samples,
            )

            dyn_bank = load_bucket_bank_dict(args.bucket_bank, None, "convnextv2")
            dyn_geom = load_geometry_for_samples(manifest, samples)

        def make_eval_ds(rows_in, partitions_in, view_in, *, images=None, with_masks=False):
            if use_dynamic and images is None:
                ds_out = SharedDynamicDataset(
                    rows_in, partitions_in, view_in, manifest, dyn_geom, dyn_bank,
                    arch_key="convnextv2", mean=settings["mean"], std=settings["std"],
                    flip_probability=0.0, training=False, seed_run=f"convnextv2:{stage}",
                    include_fg_mask=with_masks, read_masks_for_e1_diag=with_masks,
                )
                resources.callback(lambda: close_dataset_masks(ds_out))
                return ds_out
            return BucketDataset(rows_in, partitions_in, view_in, settings, images=images,
                                 masks=masks if with_masks else None, require_masks=with_masks and require_masks)

        if action == "evaluate":
            validation = make_eval_ds(samples, {"known_validation"}, cal_condition)
            partitions = {"known_test", "unknown_test"}
            images = None
            if args.test_images is not None:
                rows = [row for row in samples if row.partition in partitions]
                images, provenance["diagnostic_images_sha256"] = test_images(args.test_images, rows)
            test = make_eval_ds(samples, partitions, chosen, images=images)
            bind_export(provenance, model)
            metadata = {"osr": json.dumps(provenance)}
            probes = {}
            if args.probes:
                probes["background_probes"] = study_diagnostics(
                    model, samples, args.data, settings, device, args.probes,
                    attribution=args.attribution,
                    overlay_dir=args.overlay_dir,
                    osr_calibration=args.osr_calibration,
                    expected_checkpoint_sha256=checkpoint["sha256"],
                )
            metrics = evaluate(model, validation, test, base, device, args.artifacts, metadata)
            write_json(args.output, {**provenance, "calibration_condition": cal_condition, **metrics, **probes})
        elif action == "features":
            bind_export(provenance, model, args.classifier_parameters)
            dataset = make_eval_ds(samples, {args.partition}, chosen)
            metadata = {"osr": json.dumps(provenance)}
            extract_features(model, dataset, base, device, stage, args.output, metadata)
        else:
            rows = [row for row in samples if row.partition == args.partition]
            if masks is None and not use_dynamic:
                masks = PackedMaskIndex(manifest, rows)
                resources.callback(masks.close)
            dataset = make_eval_ds(rows, {args.partition}, chosen, with_masks=True)
            metrics = reconstruct(model, dataset, base, device, grid_dir=args.grid_dir, grids=args.grids)
            write_json(args.output, {**provenance, "partition": args.partition, **metrics})
        report({"profile": args.profile, "checkpoint_sha256": checkpoint["sha256"], "output": str(args.output)})
