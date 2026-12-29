"""Command-line interface for ViT-B/16 Two-Stage Supervised Contrastive Learning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .config import (
    DEFAULT_PROFILES_PATH,
    DEFAULT_RECIPE_TEMPLATE,
    PENDING_ADAPTER_PROFILES,
    SUPCON_PROFILES,
    load_profiles,
    require_training_authorization,
    validate_recipe,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Operate the finalized ViT-B/16 two-stage SupCon study (VIT-E1..VIT-E5)."
    )
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES_PATH)
    commands = parser.add_subparsers(dest="command", required=True)

    cfg = commands.add_parser("validate-config", help="Validate ViT-SupCon profiles and optional recipe JSON")
    cfg.add_argument("--recipe", type=Path)

    init_verify = commands.add_parser("verify-initialization", help="Verify saved Stage 1 or Stage 2 initial state")
    init_verify.add_argument("--stage", required=True, choices=("stage1", "stage2"))
    init_verify.add_argument("--initial", type=Path, required=True)
    init_verify.add_argument("--sha256", required=True)

    summ = commands.add_parser("summarize", help="Aggregate four-cell ViT-SupCon results across trials")
    summ.add_argument("--evaluations", type=Path, required=True)
    summ.add_argument("--trials", type=int, nargs="+", required=True)
    summ.add_argument("--output", type=Path, required=True)

    ops = {
        "validate-data": "Verify canonical paired cohort and dataset receipt",
        "initialize": "Create shared Stage 1 (encoder+projection) and Stage 2 (classifier) initial states",
        "check-readiness": "Verify approvals, receipts, archives, and paired initial states",
        "train-stage1": "Run authorized Stage 1 SupCon training",
        "resume-stage1": "Resume authorized Stage 1 SupCon training from last committed epoch",
        "train-stage2": "Run authorized Stage 2 frozen-backbone linear probe training",
        "resume-stage2": "Resume authorized Stage 2 linear probe training from last committed epoch",
        "features": "Export native 768-D CLS classifier features for S01-S08 and COSTARR",
        "projection-features": "Export diagnostic-only 128-D Stage 1 projection embeddings",
        "evaluate": "Evaluate a completed Stage 2 checkpoint",
        "cross-evaluate": "Run all four cross-evaluation cells across paired conditions",
    }
    for cmd, desc in ops.items():
        sub = commands.add_parser(cmd, help=desc)
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--receipt", type=Path, required=True)
        if cmd == "validate-data":
            continue
        if cmd != "cross-evaluate":
            sub.add_argument("--profile", required=True, choices=SUPCON_PROFILES)
        sub.add_argument("--trial", type=int, required=True)
        sub.add_argument("--run-root", type=Path, required=True)
        if cmd == "initialize":
            sub.add_argument("--recipe", type=Path, required=True)
            continue
        sub.add_argument("--device", default="cuda")
        sub.add_argument("--bucket-bank", type=Path, help="Stride-16 bucket bank JSON required for VIT-E2..VIT-E5.")
        sub.add_argument("--noise-atlas", type=Path, help="Verified noise atlas manifest JSON required for VIT-E5.")
        if cmd in {"check-readiness", "train-stage1", "resume-stage1", "train-stage2", "resume-stage2"}:
            sub.add_argument("--recipe", type=Path, required=True)
            sub.add_argument("--resources", type=Path)
            sub.add_argument("--approval", type=Path)
            sub.add_argument("--annotation-policy", type=Path)
            sub.add_argument("--approval-sha256")
            sub.add_argument("--initial-stage1-sha256", required=True)
            sub.add_argument("--initial-classifier-sha256", required=True)
            if cmd in {"train-stage1", "resume-stage1", "train-stage2", "resume-stage2"}:
                sub.add_argument("--authorize-training", action="store_true")
        elif cmd in {"features", "projection-features"}:
            sub.add_argument("--condition", required=True, choices=("original", "foreground"))
            sub.add_argument(
                "--partition",
                required=True,
                choices=("known_train", "known_validation", "known_test", "unknown_test"),
            )
            sub.add_argument("--output", type=Path, required=True)
            if cmd == "features":
                sub.add_argument("--classifier-parameters", type=Path)
        else:
            if cmd == "evaluate":
                sub.add_argument("--test-condition", nargs="+", choices=("original", "foreground"))
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--semantic", action="store_true")
            sub.add_argument("--projection", choices=("pca",))
            sub.add_argument("--probes", type=Path)
            sub.add_argument("--input-gradient", action="store_true")
            sub.add_argument("--overlay-dir", type=Path)
            sub.add_argument("--osr-calibration", type=Path)

    return parser, parser.parse_args(argv)


def _require_evidence(args) -> None:
    missing = [
        f"--{name.replace('_', '-')}"
        for name in ("resources", "approval", "annotation_policy", "approval_sha256")
        if not getattr(args, name)
    ]
    if missing:
        raise ValueError(f"Production prerequisites missing: {', '.join(missing)}")
    absent = [
        f"{name} ({getattr(args, name)})"
        for name in ("data", "receipt", "recipe", "resources", "approval", "annotation_policy")
        if not getattr(args, name).is_file()
    ]
    if absent:
        raise FileNotFoundError(f"Prerequisite files missing: {', '.join(absent)}")


def dispatch(args):
    config = load_profiles(args.profiles)
    cmd = args.command
    if cmd == "validate-config":
        return {
            "profiles": config,
            "recipe": validate_recipe(args.recipe) if args.recipe else None,
            "recipe_template": str(DEFAULT_RECIPE_TEMPLATE),
        }
    if cmd == "summarize":
        from .study import summarize

        return summarize(args.evaluations, args.trials, args.output)
    if cmd == "verify-initialization":
        from standard_vit.engine import read_checkpoint
        from .model import CLS_EMBED_DIM, build_stage1_model, restore_initial_classifier, restore_initial_stage1
        import torch

        state = read_checkpoint(args.initial, args.sha256)
        prov = state["provenance"]
        del state
        if args.stage == "stage1":
            model = build_stage1_model(
                projection_hidden_dim=prov["projection_hidden_dim"],
                projection_dim=prov["projection_dim"],
            )
            return restore_initial_stage1(model, args.initial, args.sha256, prov["trial"], verify_scratch=True)
        head = torch.nn.Linear(prov.get("in_dim", CLS_EMBED_DIM), prov["num_classes"])
        return restore_initial_classifier(head, args.initial, args.sha256, prov["trial"], prov["known"], verify_scratch=True)

    from standard_vit.study import check_receipt, load_cohort, validate_dataset
    from .study import (
        check_readiness,
        cross_evaluate,
        evaluate,
        export_osr_features,
        export_projection_features,
        initialize_trial,
        train_stage1,
        train_stage2,
    )

    cohort = load_cohort(args.data)
    if cmd == "validate-data":
        report = validate_dataset(cohort, args.receipt)
        return {"verified": report["verified"], "receipt": str(args.receipt), "dataset": report["dataset"]}

    if args.trial < 0:
        raise ValueError("Trial index must be nonnegative")
    profile = config[args.profile] if cmd != "cross-evaluate" else None

    if cmd == "initialize":
        settings = validate_recipe(args.recipe)
        check_receipt(cohort, args.receipt)
        return initialize_trial(args, profile, settings, cohort)
    if cmd in {"check-readiness", "train-stage1", "resume-stage1", "train-stage2", "resume-stage2"}:
        _require_evidence(args)
        settings = validate_recipe(args.recipe)
        if cmd == "check-readiness":
            return check_readiness(args, profile, settings, cohort)
        require_training_authorization(profile, args.authorize_training)
        args.resume = cmd.startswith("resume-")
        if cmd.endswith("stage1"):
            history = train_stage1(args, profile, settings, cohort)
        else:
            history = train_stage2(args, profile, settings, cohort)
        return {"completed_epochs": len(history), "global_updates": history[-1]["global_step"]}

    check_receipt(cohort, args.receipt)
    if cmd == "features":
        return export_osr_features(args, profile, cohort)
    if cmd == "projection-features":
        return export_projection_features(args, profile, cohort)

    args.test_condition = getattr(args, "test_condition", None) or ["original", "foreground"]
    if len(set(args.test_condition)) != len(args.test_condition):
        raise ValueError("Evaluation conditions must be unique")
    if args.probes and "original" not in args.test_condition:
        raise ValueError("Background probes require original test inputs")
    if args.projection and not args.semantic or args.input_gradient and not args.probes:
        raise ValueError("Use --semantic with --projection and --probes with --input-gradient")
    if cmd == "cross-evaluate":
        paths = cross_evaluate(args, config, cohort)
    else:
        paths = evaluate(args, profile, cohort)
    return {"trial": args.trial, "test_conditions": args.test_condition, "evaluations": [str(p) for p in paths]}


def main(argv=None):
    parser, args = parse_args(argv)
    try:
        print(json.dumps(dispatch(args), indent=2, allow_nan=False))
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        FloatingPointError,
        PermissionError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        parser.exit(2, f"{exc}\n")
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130) from None
