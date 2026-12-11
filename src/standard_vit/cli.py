"""Verify and operate the paired standard ViT study using local inputs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .config import DEFAULT, HIERA_DEFAULT, HIERA_MODEL, VIT_MODEL, hiera_profiles, profiles, recipe, require_training_authorization


def parse_args(argv=None, *, model_id=VIT_MODEL):
    is_vit = model_id == VIT_MODEL
    parser = argparse.ArgumentParser(description=f"Verify and operate the paired {model_id} supervised study.")
    parser.set_defaults(model_id=model_id)
    parser.add_argument("--profiles", type=Path, default=DEFAULT if is_vit else HIERA_DEFAULT)
    commands = parser.add_subparsers(dest="command", required=True)

    config = commands.add_parser("validate-config", help="Validate study settings without loading data or models")
    config.add_argument("--recipe", type=Path)
    if is_vit:
        smoke = commands.add_parser("smoke", help="Verify the full architecture with synthetic images")
        smoke.add_argument("--output", type=Path, required=True)
        smoke.add_argument("--device", default="cuda")
    resources = commands.add_parser("assess-resources", help="Time warmed-up synthetic training steps")
    resources.add_argument("--recipe", type=Path, required=True)
    resources.add_argument("--device", default="cuda")
    resources.add_argument("--classes", type=int, default=3)
    resources.add_argument("--micro-batches", type=int, nargs="+")
    resources.add_argument("--warmup", type=int, default=2)
    resources.add_argument("--timed", type=int, default=4)
    resources.add_argument("--output", type=Path, required=True)
    initial = commands.add_parser("verify-initialization", help="Validate a saved initial state")
    initial.add_argument("--initial", type=Path, required=True)
    initial.add_argument("--sha256", required=True)
    if is_vit:
        summary = commands.add_parser("summarize", help="Aggregate two-condition results and registry entries")
        summary.add_argument("--evaluations", type=Path, required=True)
        summary.add_argument("--run-root", type=Path)
        summary.add_argument("--trials", type=int, nargs="+", required=True)
        summary.add_argument("--output", type=Path, required=True)

    operations = {
        "validate-data": "Verify paired images, labels, groups and annotations",
        "initialize": "Create one initial state for the paired trial",
        "check-readiness": "Verify prerequisites and the paired initialization without optimizing",
        "train": "Run authorized training for one condition",
        "resume": "Continue authorized training from the last committed epoch",
        "features": "Export native classifier features from a completed run",
        "evaluate": "Evaluate a checkpoint with optional features and diagnostics",
        "cross-evaluate": "Evaluate both checkpoints on both image conditions",
    }
    for command, description in operations.items():
        sub = commands.add_parser(command, help=description)
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--receipt", type=Path, required=True)
        if command == "validate-data":
            continue
        if command != "cross-evaluate":
            sub.add_argument("--profile", required=True)
        sub.add_argument("--trial", type=int, required=True)
        sub.add_argument("--run-root", type=Path, required=True)
        if is_vit and command in {"initialize", "check-readiness", "train", "resume"}:
            sub.add_argument("--authorize-fallback", action="store_true")
        if command == "initialize":
            if is_vit:
                sub.add_argument("--pretrained", type=Path)
            continue
        sub.add_argument("--device", default="cuda")
        if command in {"check-readiness", "train", "resume"}:
            sub.add_argument("--recipe", type=Path, required=True)
            for name in ("resources", "approval", "annotation-policy"):
                sub.add_argument(f"--{name}", type=Path)
            sub.add_argument("--approval-sha256")
            sub.add_argument("--initial-sha256", required=True)
            if command in {"train", "resume"}:
                sub.add_argument("--authorize-training", action="store_true")
            if command == "train":
                sub.add_argument("--resume", action="store_true")
        elif command == "features":
            sub.add_argument("--condition", required=True, choices=("original", "foreground"))
            sub.add_argument("--partition", required=True,
                             choices=("known_train", "known_validation", "known_test", "unknown_test"))
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--classifier-parameters", type=Path)
        else:
            if command == "evaluate":
                sub.add_argument("--test-condition", nargs="+", choices=("original", "foreground"))
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--semantic", action="store_true")
            sub.add_argument("--projection", choices=("pca",))
            sub.add_argument("--probes", type=Path)
            sub.add_argument("--input-gradient", action="store_true")
    return parser, parser.parse_args(argv)


def require_evidence_paths(args):
    missing = [f"--{name.replace('_', '-')}" for name in ("resources", "approval", "annotation_policy", "approval_sha256")
               if not getattr(args, name)]
    if missing:
        raise ValueError(f"Production prerequisites missing: {', '.join(missing)}")
    absent = [f"{name.replace('_', ' ')} ({getattr(args, name)})"
              for name in ("data", "receipt", "recipe", "resources", "approval", "annotation_policy")
              if not getattr(args, name).is_file()]
    if absent:
        raise FileNotFoundError(f"Production prerequisite files missing: {', '.join(absent)}")


def dispatch(args):
    model_id = args.model_id
    config = (hiera_profiles if model_id == HIERA_MODEL else profiles)(args.profiles)
    command = args.command
    if command == "validate-config":
        return {"profiles": config, "recipe": recipe(args.recipe, model_id=model_id) if args.recipe else None}
    if command in {"smoke", "assess-resources"}:
        import torch
        if command == "smoke":
            from .smoke import run
            return run(args.output, torch.device(args.device))
        from .resources import assess
        settings = recipe(args.recipe, model_id=model_id)
        return assess(settings, torch.device(args.device), args.classes,
                      args.micro_batches or [settings["micro_batch_size"]], args.warmup, args.timed, args.output,
                      model_id=model_id)
    if command == "summarize":
        from .summary import summarize
        return summarize(args.evaluations, args.trials, args.output, run_root=args.run_root)
    if command == "verify-initialization":
        from .engine import read_checkpoint
        from .model import build_model, restore_initial
        state = read_checkpoint(args.initial, args.sha256)
        provenance = state["provenance"]
        del state
        model = build_model(len(provenance["known"]), model_id=model_id)
        return restore_initial(model, args.initial, args.sha256, provenance["known"],
                               provenance["trial"], provenance["strategy"], verify_scratch=True, model_id=model_id)

    profile = None
    if command != "validate-data":
        if args.trial < 0 or command != "cross-evaluate" and args.profile not in config:
            raise ValueError("Invalid profile or trial")
        if command != "cross-evaluate":
            profile = config[args.profile]
        if command in {"initialize", "check-readiness", "train", "resume"}:
            require_training_authorization(profile, getattr(args, "authorize_training", True),
                                           getattr(args, "authorize_fallback", False))
        if command in {"check-readiness", "train", "resume"}:
            require_evidence_paths(args)
            settings = recipe(args.recipe, model_id=model_id)
        if command == "initialize" and (profile["group"] == "conditional") != bool(getattr(args, "pretrained", None)):
            raise ValueError("Only the authorized conditional profiles accept a pretrained artifact")
        if command in {"evaluate", "cross-evaluate"}:
            if profile and profile["group"] == "optional_benchmark":
                raise ValueError("Evaluation requires an ImageNet profile")
            args.test_condition = getattr(args, "test_condition", None) or ["original", "foreground"]
            if len(set(args.test_condition)) != len(args.test_condition):
                raise ValueError("Evaluation conditions must be unique")
            if args.probes and "original" not in args.test_condition:
                raise ValueError("Background diagnostics require original test inputs")
            if args.projection and not args.semantic or args.input_gradient and not args.probes:
                raise ValueError("Use --semantic with --projection and --probes with --input-gradient")

    from .study import check_receipt, evaluate, load_cohort, pair_directory, readiness, train, validate_dataset
    cohort = load_cohort(args.data)
    if command == "validate-data":
        report = validate_dataset(cohort, args.receipt)
        return {"verified": report["verified"], "receipt": str(args.receipt), "dataset": report["dataset"],
                "checked_images": report["checked_images"], "exposures": report["exposures"]}
    if command == "check-readiness":
        return readiness(args, profile, settings, cohort)
    if command in {"train", "resume"}:
        args.resume = command == "resume" or args.resume
        history = train(args, profile, settings, cohort)
        return {"completed_epochs": len(history), "global_updates": history[-1]["global_step"]}

    check_receipt(cohort, args.receipt)
    if command == "initialize":
        from .model import FALLBACK_SHA256, create_initial
        directory = pair_directory(args.run_root, profile["initialization"], args.trial, model_id=model_id)
        path = directory / "initial.pt"
        pretrained = getattr(args, "pretrained", None)
        provenance, sha256 = create_initial(path, list(cohort.classes.classes), args.trial,
                                            strategy=profile["initialization"], artifact=pretrained,
                                            artifact_sha256=FALLBACK_SHA256 if pretrained else None, model_id=model_id)
        return {"initial": str(path), "sha256": sha256, "provenance": provenance}
    if command == "features":
        from .study import export_osr_features

        return export_osr_features(args, profile, cohort)
    if command == "cross-evaluate":
        from .study import cross_evaluate
        paths = cross_evaluate(args, config, cohort)
    else:
        paths = evaluate(args, profile, cohort)
    return {"trial": args.trial, "test_conditions": args.test_condition, "evaluations": [str(path) for path in paths]}


def main(argv=None, *, model_id=VIT_MODEL):
    parser, args = parse_args(argv, model_id=model_id)
    try:
        print(json.dumps(dispatch(args), indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, FloatingPointError, RuntimeError,
            subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130) from None
