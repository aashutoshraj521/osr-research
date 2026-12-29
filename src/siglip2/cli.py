"""Prepare, fine-tune and evaluate the two matched SigLIP 2 profiles."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image, ImageOps

from convnextv2.cli import bind_pair, report, test_images
from convnextv2.data import BucketDataset
from dinov3.data import read_study
from dinov3.trainer import select_device
from osr.export import bind_export
from standard_vit.config import read_json
from standard_vit.data import ClassSplit, InputTransform, PARTITIONS
from standard_vit.features import feature_contract
from standard_vit.metrics import knownness
from standard_vit.production import add_training_evidence, authorize_training, bind_training_approval
from standard_vit.repro import digest, exclusive_writer, json_digest, repeat_policy, write_json
from standard_vit.semantic import diagnostic_report

from .config import ALL_CANONICAL_PROFILES, CACHE_ROOT, DEFAULT, PENDING_ADAPTER_PROFILES, PROFILES, REFERENCE, load_config
from .evaluate import CENTROID_SCORE, LOGIT_SCORES, SCORES, concept_scores, evaluate, export_features
from .pretrained import Pretrained, WEIGHTS_SHA256, prompt_rows, text_cache
from .trainer import fit, restore_best

CONDITIONS = tuple(PROFILES.values())
PROTOCOL = "pretrained_vision_language_adaptation"


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("validate-config", "prepare", "cache-text", "train", "evaluate", "features", "diagnostics", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, default=DEFAULT)
        if name == "prepare":
            command.add_argument("--local-only", action="store_true")
        if name in ("validate-config", "prepare"):
            continue
        command.add_argument("--cache-dir", type=Path, default=CACHE_ROOT)
        if name == "cache-text":
            command.add_argument("--class-split", type=Path, required=True)
            command.add_argument("--class-mapping", type=Path, required=True)
            continue
        command.add_argument("--profile", choices=tuple(ALL_CANONICAL_PROFILES) if name == "train" else (*ALL_CANONICAL_PROFILES, REFERENCE),
                             required=True)
        command.add_argument("--repeat", type=int, default=1)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=name == "train")
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--bucket-bank", type=Path, help="Stride-16 bucket bank JSON required for SIGLIP2-E2/E3/E5.")
        command.add_argument("--noise-atlas", type=Path, help="Verified noise atlas manifest JSON required for SIGLIP2-E5.")
        if name == "train":
            command.add_argument("--authorize-training", action="store_true", required=True)
            add_training_evidence(command)
            command.add_argument("--resume", action="store_true")
            continue
        command.add_argument("--output", type=Path, required=True)
        if name in ("evaluate", "features"):
            command.add_argument("--condition", choices=CONDITIONS, required=True)
        if name == "evaluate":
            command.add_argument("--artifacts", type=Path, required=True)
            command.add_argument("--scores", choices=SCORES, nargs="+", default=SCORES[:-1])
            command.add_argument("--retrieval", action="store_true")
            command.add_argument("--test-images", type=Path)
        if name == "features":
            command.add_argument("--partition", choices=PARTITIONS, required=True)
            command.add_argument("--classifier-parameters", type=Path)
            command.add_argument("--representation", choices=("pooled", "alignment"), default="pooled")
        if name == "diagnostics":
            command.add_argument("--probes", type=Path, required=True)
            command.add_argument("--attribution", action="store_true")
            command.add_argument("--overlay-dir", type=Path)
            command.add_argument("--osr-calibration", type=Path)
        if name == "predict":
            command.add_argument("--image", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    if getattr(args, "profile", None) in ALL_CANONICAL_PROFILES and args.run_dir is None:
        parser.error("Fine-tuned profiles require --run-dir")
    if args.action == "evaluate" and len(set(args.scores)) != len(args.scores):
        parser.error("Select each scoring method once")
    if hasattr(args, "output"):
        outputs = [(args.output, ".parquet" if args.action == "features" else ".json")]
        if args.action == "evaluate":
            outputs.append((args.artifacts, ".parquet"))
        if any(path.exists() or path.suffix.lower() != suffix for path, suffix in outputs):
            parser.error("Specify new output paths with the requested .json and .parquet extensions")
    return args


def read_pair(path, *, verified=None):
    path = path.resolve()
    samples, classes, manifest, identity, exposure = read_study(path, include_training_geometry=False, verified=verified)
    if exposure["multi_label_selected_sources"]:
        raise ValueError("Resolve conflicting labels for repeated original images in the reviewed cohort")
    spec = read_json(path)
    foreground_root = path.parent / spec["foreground_root"]
    mapping = read_json(path.parent / spec["bbox_root"] / "metadata" / "class_mapping.json")
    foreground_mapping = read_json(foreground_root / "annotations" / "class_mapping.json")
    if mapping != foreground_mapping or not set().union(*classes.partitions.values()) <= mapping.keys():
        raise ValueError("The paired canonical mappings must agree and cover the approved split")
    if identity.get("dataset_class_mapping", json_digest(mapping)) != json_digest(mapping):
        raise ValueError("The canonical class mapping changed after validation")
    return SimpleNamespace(samples=samples, classes=classes, manifest=manifest, foreground_root=foreground_root,
                           mapping=mapping, identity={**identity, "dataset_class_mapping": json_digest(mapping)},
                           exposure=exposure)


@torch.inference_mode()
def predict(model, images, settings, device, temperatures):
    preprocess = InputTransform(settings)
    model.eval()
    rows = []
    for path in images:
        with Image.open(path) as image:
            pixels = preprocess(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0).to(device)
        logits, cosine, _ = model.matching(model.forward_features(pixels))
        scores = concept_scores(logits, cosine, temperatures["mcm_temperature"])
        scores.update({name: knownness(logits, name, temperatures["energy_temperature"]) for name in LOGIT_SCORES})
        rows.append({"image": str(path), "prediction": int(logits.argmax()), "logits": logits[0].tolist(),
                     "scores": {key: value.item() for key, value in scores.items()}})
    return rows


def main(argv=None):
    args = parse_args(argv)
    recipe = load_config(args.config)
    max_repeats = recipe.get("max_supported_repeats", recipe["repeats"])
    if args.action == "validate-config":
        report({"recipe": recipe, "profiles": PROFILES, "reference": REFERENCE,
                "initial_repeats": recipe["repeats"], "max_supported_repeats": max_repeats,
                "seed_policy": repeat_policy(1, run_prefix="siglip2"),
                "config_sha256": json_digest(recipe)})
        return
    if hasattr(args, "repeat") and not 1 <= args.repeat <= max_repeats:
        raise ValueError("--repeat must select a supported paired seed")
    cond_code = None if args.action in {"validate-config", "prepare", "cache-text"} or args.profile == REFERENCE else ALL_CANONICAL_PROFILES[args.profile]
    if args.action == "train" and cond_code in {"E2", "E3", "E5"} and args.bucket_bank is None:
        raise ValueError(f"{args.profile} requires --bucket-bank (stride-16 aligned rectangular buckets)")
    if args.action == "train" and cond_code == "E5" and args.noise_atlas is None:
        raise ValueError("SIGLIP2-E5 requires --noise-atlas bound to the frozen bucket bank")

    verified = approval = None
    if args.action == "train":
        initialization = {"checkpoint": recipe["checkpoint"], "revision": recipe["revision"],
                          "weights_sha256": WEIGHTS_SHA256}
        cohort, receipt, approval = authorize_training(args, recipe, recipe["model"], "train", initialization)
        verified = (cohort, receipt)
    assets = Pretrained(recipe, download=args.action == "prepare" and not args.local_only)
    if args.action == "prepare":
        native = assets.load()
        report({"checkpoint": assets.source, "revision": assets.options["revision"],
                "weights_sha256": WEIGHTS_SHA256, "preprocessing": assets.preprocessing,
                "tokenizer": assets.tokenization, "architecture": assets.architecture(native, native=True),
                "versions": assets.versions, "initial_log_scale": native.logit_scale.item(),
                "initial_logit_bias": native.logit_bias.item()})
        return

    if args.action == "cache-text":
        classes, mapping = ClassSplit.from_json(args.class_split), read_json(args.class_mapping)
        split_sha256 = digest(args.class_split)
    else:
        cohort = read_pair(args.data, verified=verified)
        classes, mapping, split_sha256 = cohort.classes, cohort.mapping, cohort.identity["class_split"]
    prompts = prompt_rows(classes.classes, mapping, recipe["prompt_template"])
    metadata = assets.cache_metadata(prompts, split_sha256)
    native = None

    def load_native():
        nonlocal native
        if native is None:
            native = assets.load()
        return native

    embeddings, cache_identity = text_cache(args.cache_dir, metadata, lambda: assets.encode(load_native(), prompts))
    if args.action == "cache-text":
        report({**cache_identity, "metadata": metadata})
        return

    device = select_device(args.device)
    pretrained = args.profile == REFERENCE
    condition = cohort.identity["selection_condition"] if pretrained else PROFILES[args.profile]
    seed_run = f"siglip2:repeat-{args.repeat}"
    root = None if pretrained else args.run_dir / f"repeat-{args.repeat}" / args.profile
    fresh = pretrained or (args.action == "train" and not args.resume)
    dynamic = cond_code is not None and (cond_code in {"E2", "E3", "E5"} or args.bucket_bank is not None)
    with exclusive_writer(root / "writer.lock") if root else nullcontext():
        model = assets.classifier(embeddings, load_native() if fresh else None, allow_rectangular=dynamic)
        native = None
        base = {
            "profile": args.profile, "condition": condition, "recipe": recipe, "seed_run": seed_run,
            "config_sha256": json_digest(recipe), "data": cohort.identity, "class_to_index": classes.classes,
            "class_partitions": {name: sorted(values) for name, values in classes.partitions.items()},
            "text": {**cache_identity, "metadata": metadata}, "architecture": assets.architecture(model),
            "preprocessing": assets.preprocessing, "protocol": PROTOCOL,
            "external_pretraining": {"image_text_data": True, "unknown_class_exposure_possible": True,
                                     "background_shortcuts_possible": True, "frozen_text_external_knowledge": True},
        }
        settings = recipe["input"]
        dyn_bank = dyn_geom = dyn_atlas = None
        if dynamic:
            from experiments.adapters import load_atlas_for_bank, load_bucket_bank_dict, load_geometry_for_samples

            dyn_bank = load_bucket_bank_dict(args.bucket_bank, None, "siglip2")
            dyn_geom = load_geometry_for_samples(cohort.manifest, cohort.samples)
            if cond_code == "E5" and args.action == "train":
                dyn_atlas = load_atlas_for_bank(
                    args.noise_atlas, args.bucket_bank, dyn_bank, classes.classes, cohort.manifest.parent / "class_mapping.json"
                )

        def dataset(partitions, view, **options):
            if dynamic and "images" not in options:
                from experiments.adapters import SharedDynamicDataset

                return SharedDynamicDataset(
                    cohort.samples, partitions, view, cohort.manifest, dyn_geom, dyn_bank,
                    arch_key="siglip2", mean=settings["mean"], std=settings["std"],
                    flip_probability=float(settings["flip_probability"]) if options.get("training") else 0.0,
                    training=bool(options.get("training")), seed_run=seed_run,
                    atlas=dyn_atlas, known=tuple(classes.classes.keys()),
                )
            return BucketDataset(cohort.samples, partitions, view, settings, seed_run=seed_run, **options)

        if args.action == "train":
            bind_pair(args.run_dir, base)
            bind_training_approval(root, approval, resume=args.resume)
            # Bind the prompt/cache identity across both profiles and all paired repeats.
            bind_pair(args.run_dir / "text", {**base, "data": base["text"]})
            training = dataset({"known_train"}, condition, training=True)
            validation = dataset({"known_validation", "unknown_validation"}, cohort.identity["selection_condition"])
            report({**base, "exposure": cohort.exposure, "training": training.summary(),
                    "validation": validation.summary()})
            fit(model, training, validation, root, base, device, resume=args.resume, report=report)
            return

        checkpoint = ({"sha256": WEIGHTS_SHA256, "epoch": 0, "provenance": None}
                      if pretrained else restore_best(model, root, base))
        model.to(device).eval()
        provenance = {**base, "checkpoint_sha256": checkpoint["sha256"], "checkpoint_epoch": checkpoint["epoch"],
                      "training_provenance": checkpoint["provenance"], "feature_dimension": model.num_features,
                      "logit_dimension": model.num_classes}
        representation = getattr(args, "representation", "pooled")
        ref_cond = cohort.identity["selection_condition"] if pretrained or condition not in {"original", "foreground"} else condition
        provenance["feature_contract"] = feature_contract(
            provenance, model_id=recipe["model"], pretrained_reference=pretrained,
            normalization="unit_l2" if representation == "alignment" else "native_attention_pool",
            reference_condition=ref_cond,
        )
        if args.action == "features":
            bind_export({**provenance, "feature_representation": representation}, model, args.classifier_parameters)
            data = dataset({args.partition}, args.condition)
            export_features(model, data, base, device, args.output,
                            {**provenance, "evaluation_condition": args.condition, "partition": args.partition,
                             "feature_representation": args.representation}, args.representation)
        elif args.action == "evaluate":
            partitions = {"known_test", "unknown_test"}
            cal_condition = cohort.identity["selection_condition"] if condition == "E5" else condition
            provenance.update(evaluation_condition=args.condition, calibration_condition=cal_condition,
                              calibration_partition="known_validation", feature_representation="pooled",
                              evaluation_partitions=sorted(partitions))
            bind_export(provenance, model)
            images = None
            if args.test_images:
                rows = [row for row in cohort.samples if row.partition in partitions]
                images, provenance["diagnostic_images_sha256"] = test_images(args.test_images, rows)
            reference = None
            if CENTROID_SCORE in args.scores or args.retrieval:
                reference = dataset({"known_train"}, cal_condition)
                provenance.update(visual_reference_partition="known_train", visual_reference_condition=cal_condition)
            results = evaluate(model, dataset({"known_validation"}, cal_condition),
                               dataset(partitions, args.condition, images=images), base, device, args.artifacts,
                               provenance, args.scores, reference=reference, retrieval=args.retrieval)
            write_json(args.output, {**provenance, **results})
        elif args.action == "diagnostics":
            from standard_vit.semantic import resolve_mls_threshold

            mls_thr = resolve_mls_threshold(args.osr_calibration, expected_checkpoint_sha256=checkpoint["sha256"])
            results = diagnostic_report(
                model, cohort, settings, device, read_json(args.probes),
                attribution=args.attribution, osr_threshold=mls_thr, overlay_dir=args.overlay_dir,
            )
            write_json(args.output, {**provenance, "probes_sha256": digest(args.probes),
                                     "feature_representation": "unit_normalized_native_pool", **results})
        else:
            rows = predict(model, args.image, settings, device, recipe["evaluation"])
            write_json(args.output, {**provenance, "predictions": rows})
        report({"profile": args.profile, "checkpoint_sha256": checkpoint["sha256"], "output": str(args.output)})
