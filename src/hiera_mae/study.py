"""Orchestration, OSR feature export, cross-evaluation, and summary for Hiera-Base MAE."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.utils.data import DataLoader

from models.hiera import build_hiera_base_224
from standard_vit.config import HIERA_MODEL, read_json
from standard_vit.data import PairedDataset
from standard_vit.engine import read_checkpoint
from standard_vit.evidence import git_commit, validate_approval, verify_archives
from standard_vit.features import feature_contract
from standard_vit.metrics import predict_rows
from standard_vit.repro import atomic_write, digest, exclusive_writer, initialize_rng, json_digest, seed, write_json
from standard_vit.resources import check_capacity, runtime
from standard_vit.semantic import diagnostic_report, extract_features, feature_report, representation_stability
from standard_vit.study import Cohort, check_receipt, prediction_identity, register_pair, score_evaluation

from .config import IMPLEMENTED_HIERA_MAE_PROFILES, TRAINING_STRATEGY, require_training_authorization
from .data import DynamicHieraMAEDataset, HieraMAEDataset
from .engine import fit_stage1, fit_stage2, stage_epoch_path, verify_stage1_artifact
from .model import (
    build_hiera_mae,
    create_initial_stage1,
    restore_initial_stage1,
    stage2_head_seed,
    transfer_encoder_to_classifier,
)


def mae_pair_dir(run_root: Path, trial: int) -> Path:
    return Path(run_root) / "hiera_mae" / "scratch" / f"trial-{trial:03}"


def _check_approval(args, cohort: Cohort, settings: dict, commit: str) -> str:
    expected = {
        "schema": 1,
        "model": HIERA_MODEL,
        "training_strategy": TRAINING_STRATEGY,
        "dataset": cohort.identity,
        "dataset_receipt_sha256": digest(args.receipt),
        "recipe_sha256": json_digest(settings),
        "initialization": "scratch",
        "repository_commit": commit,
        "resource_evidence_sha256": digest(args.resources),
        "annotation_policy_sha256": digest(args.annotation_policy),
        "sampling": "matched_instance_exposures",
        "input_policy": {
            "layout": "letterbox",
            "size": 224,
            "resampling": settings["resampling"],
            "mean": settings["mean"],
            "std": settings["std"],
        },
        "calibration_policy": {
            "cohort": "known_validation",
            "transfer": "training_matched",
            "known_acceptance": settings["known_acceptance"],
        },
    }
    validate_approval(args.approval, args.approval_sha256, expected)
    if not Path(args.annotation_policy).read_text(encoding="utf-8-sig").strip():
        raise ValueError("Annotation policy document must be non-empty")
    return args.approval_sha256


def _prepare_shared(args, profile: dict, settings: dict, cohort: Cohort):
    commit = git_commit(require_clean=True)
    approval_sha = _check_approval(args, cohort, settings, commit)
    check_receipt(cohort, args.receipt)
    verify_archives(cohort.archives, cohort.identity)

    device = torch.device(args.device)
    pair = mae_pair_dir(args.run_root, args.trial)
    paired_run = f"hiera_mae:scratch:trial-{args.trial}"
    shared = {
        "paired_run": paired_run,
        "trial": args.trial,
        "training_strategy": TRAINING_STRATEGY,
        "model": HIERA_MODEL,
        "class_mapping": cohort.classes.classes,
        "num_known_classes": len(cohort.classes.classes),
        "dataset": cohort.identity,
        "recipe": settings,
        "recipe_sha256": json_digest(settings),
        "image_resolution": 224,
        "stage1_initial_sha256": args.initial_stage1_sha256,
        "seed": seed("hiera_mae_training", run=paired_run, stream="global"),
        "git": commit,
        "approval_sha256": approval_sha,
        "resource_evidence_sha256": digest(args.resources),
        "runtime": runtime(device),
    }
    s1_run = {**shared, "stage": "stage1_mae", "condition": profile["condition"], "profile": args.profile}
    s2_run = {**shared, "stage": "stage2_finetune", "condition": profile["condition"], "profile": args.profile}
    return shared, s1_run, s2_run, pair, device


def _register_stage(stage_dir: Path, run: dict, status: str, *, extra: dict | None = None) -> dict:
    prog = stage_dir / "progress.json"
    record = {
        "schema": 1,
        "stage": run["stage"],
        "status": status,
        "run": run,
        "progress_sha256": digest(prog) if prog.is_file() else None,
        **(extra or {}),
    }
    write_json(stage_dir / "registry.json", record)
    return record


def initialize_trial(args, settings: dict) -> dict:
    pair = mae_pair_dir(args.run_root, args.trial)
    s1_path = pair / "initial_stage1.pt"
    prov, sha = create_initial_stage1(s1_path, args.trial, settings)
    return {
        "trial": args.trial,
        "pair_dir": str(pair),
        "initial_stage1": str(s1_path),
        "initial_stage1_sha256": sha,
        "provenance": prov,
    }


def check_readiness(args, profile: dict, settings: dict, cohort: Cohort) -> dict:
    shared, s1_run, s2_run, pair, _device = _prepare_shared(args, profile, settings, cohort)
    register_pair(pair, shared)
    model = build_hiera_mae(
        q_pool=settings["q_pool"],
        decoder_embed_dim=settings["decoder_embed_dim"],
        decoder_depth=settings["decoder_depth"],
        decoder_num_heads=settings["decoder_num_heads"],
        decoder_mlp_ratio=settings["decoder_mlp_ratio"],
    )
    restore_initial_stage1(model, pair / "initial_stage1.pt", args.initial_stage1_sha256, args.trial)
    out = pair / args.profile
    _register_stage(out / "stage1", s1_run, "ready_for_authorized_training")
    _register_stage(out / "stage2", s2_run, "ready_for_authorized_training")
    return {
        "status": "ready_for_authorized_training",
        "profile": args.profile,
        "pair_dir": str(pair),
        "stage1_run_sha256": json_digest(s1_run),
        "stage2_run_sha256": json_digest(s2_run),
    }


def _load_dynamic_context(args, cohort: Cohort, cond_code: str, *, training: bool):
    from experiments.adapters import load_atlas_for_bank, load_bucket_bank_dict, load_geometry_for_samples

    bank_path = getattr(args, "bucket_bank", None)
    atlas_path = getattr(args, "noise_atlas", None)
    if cond_code == "E1" and bank_path is None:
        return None, None, None
    if cond_code != "E1" and bank_path is None:
        raise ValueError(f"Hiera {cond_code} requires --bucket-bank (stride-32 aligned rectangular buckets)")
    bank = load_bucket_bank_dict(bank_path, None, "hiera")
    geometry = load_geometry_for_samples(cohort.manifest, cohort.samples)
    atlas = None
    if cond_code == "E5":
        if not training:
            raise ValueError("E5 class-specific noise is strictly forbidden during evaluation")
        if atlas_path is None:
            raise ValueError("HIERA-E5 requires --noise-atlas manifest bound to the frozen bucket bank")
        atlas = load_atlas_for_bank(
            atlas_path, bank_path, bank, cohort.classes.classes, cohort.manifest.parent / "class_mapping.json"
        )
    return geometry, bank, atlas


def train_stage1(args, profile: dict, settings: dict, cohort: Cohort) -> list[dict]:
    require_training_authorization(profile, args.authorize_training)
    shared, s1_run, _s2_run, pair, device = _prepare_shared(args, profile, settings, cohort)
    register_pair(pair, shared)
    cond_code = profile["preprocessing_condition"]
    dynamic = cond_code != "E1"
    geometry, bank, atlas = _load_dynamic_context(args, cohort, cond_code, training=True)
    stage1_dir = pair / args.profile / "stage1"
    with exclusive_writer(stage1_dir / "registry.lock"):
        model = build_hiera_mae(
            q_pool=settings["q_pool"],
            decoder_embed_dim=settings["decoder_embed_dim"],
            decoder_depth=settings["decoder_depth"],
            decoder_num_heads=settings["decoder_num_heads"],
            decoder_mlp_ratio=settings["decoder_mlp_ratio"],
        )
        restore_initial_stage1(model, pair / "initial_stage1.pt", args.initial_stage1_sha256, args.trial)
        _register_stage(stage1_dir, s1_run, "running")
        try:
            initialize_rng(s1_run["paired_run"], device)
            model.to(device)
            if dynamic:
                ds = DynamicHieraMAEDataset(
                    cohort.samples,
                    {"known_train"},
                    cond_code,
                    settings,
                    cohort.manifest,
                    geometry,
                    bank,
                    run=s1_run["paired_run"],
                    atlas=atlas,
                    known=tuple(cohort.classes.classes.keys()),
                )
            else:
                ds = HieraMAEDataset(
                    cohort.samples,
                    {"known_train"},
                    profile["condition"],
                    settings,
                    run=s1_run["paired_run"],
                )
            if dynamic:
                validation = DynamicHieraMAEDataset(
                    cohort.samples,
                    {"known_validation"},
                    settings["selection_condition"],
                    settings,
                    cohort.manifest,
                    geometry,
                    bank,
                    run=s1_run["paired_run"],
                    atlas=atlas,
                    known=tuple(cohort.classes.classes.keys()),
                )
            else:
                validation = HieraMAEDataset(
                    cohort.samples,
                    {"known_validation"},
                    settings["selection_condition"],
                    settings,
                    run=s1_run["paired_run"],
                )
            history = fit_stage1(
                model,
                ds,
                settings,
                device,
                s1_run,
                stage1_dir,
                validation_dataset=validation,
                resume=bool(args.resume and (stage1_dir / "progress.json").is_file()),
                check_resources=(lambda: check_capacity(device, 0)) if device.type == "cuda" else None,
            )
        except (KeyboardInterrupt, InterruptedError) as exc:
            _register_stage(stage1_dir, s1_run, "interrupted", extra={"error": str(exc) or "Interrupted"})
            raise
        except Exception as exc:
            _register_stage(stage1_dir, s1_run, "failed", extra={"error": str(exc)})
            raise
        _register_stage(stage1_dir, s1_run, "completed")
        return history


def train_stage2(args, profile: dict, settings: dict, cohort: Cohort) -> list[dict]:
    from experiments.adapters import SharedDynamicDataset

    require_training_authorization(profile, args.authorize_training)
    shared, s1_run, s2_run, pair, device = _prepare_shared(args, profile, settings, cohort)
    register_pair(pair, shared)
    cond_code = profile["preprocessing_condition"]
    dynamic = cond_code != "E1"
    geometry, bank, atlas = _load_dynamic_context(args, cohort, cond_code, training=True)
    stage1_dir = pair / args.profile / "stage1"
    stage2_dir = pair / args.profile / "stage2"
    with exclusive_writer(stage2_dir / "registry.lock"):
        s1_ckpt_path, s1_ckpt_sha, s1_state = verify_stage1_artifact(stage1_dir, s1_run, require_complete=True)
        parent_stage1 = {
            "checkpoint_path": str(s1_ckpt_path.resolve()),
            "checkpoint_sha256": s1_ckpt_sha,
            "epoch": s1_state["epoch"],
            "global_step": s1_state["step"],
            "encoder_tensor_sha256": s1_state["encoder_tensor_sha256"],
            "stage1_run_sha256": json_digest(s1_run),
        }
        if settings["q_pool"] != 3:
            raise ValueError(
                "Stage 2 HieraBase224Classifier uses q_pool=3; Stage 1 q_pool=2 requires a separate classifier adapter"
            )
        classifier, transfer_report = transfer_encoder_to_classifier(
            s1_state["encoder"],
            len(cohort.classes.classes),
            encoder_norm_state=s1_state.get("encoder_norm"),
            transfer_encoder_norm=bool(settings["transfer_encoder_norm"]),
            head_seed=stage2_head_seed(args.trial, len(cohort.classes.classes)),
            allow_rectangular=dynamic,
        )
        del s1_state
        _register_stage(stage2_dir, s2_run, "running", extra={"parent_stage1": parent_stage1, "transfer_report": transfer_report})
        try:
            initialize_rng(s2_run["paired_run"], device)
            classifier.to(device)
            img_cfg = {
                "mean": settings["mean"],
                "std": settings["std"],
                "resampling": settings["resampling"],
                "flip_probability": settings["flip_probability"],
            }
            if dynamic:
                train_ds = SharedDynamicDataset(
                    cohort.samples, {"known_train"}, cond_code, cohort.manifest, geometry, bank,
                    arch_key="hiera", mean=settings["mean"], std=settings["std"],
                    flip_probability=float(settings["flip_probability"]), training=True,
                    seed_run=s2_run["paired_run"], atlas=atlas, known=tuple(cohort.classes.classes.keys()),
                )
                val_ds = SharedDynamicDataset(
                    cohort.samples, {"known_validation", "unknown_validation"}, settings["selection_condition"],
                    cohort.manifest, geometry, bank, arch_key="hiera",
                    mean=settings["mean"], std=settings["std"], flip_probability=0.0, training=False,
                    seed_run=s2_run["paired_run"],
                )
            else:
                train_ds = PairedDataset(
                    cohort.samples, {"known_train"}, profile["condition"], img_cfg, run=s2_run["paired_run"], training=True
                )
                val_ds = PairedDataset(
                    cohort.samples, {"known_validation", "unknown_validation"}, settings["selection_condition"], img_cfg
                )
            history = fit_stage2(
                classifier,
                train_ds,
                val_ds,
                settings,
                device,
                s2_run,
                parent_stage1,
                stage2_dir,
                resume=bool(args.resume and (stage2_dir / "progress.json").is_file()),
                check_resources=(lambda: check_capacity(device, 0)) if device.type == "cuda" else None,
            )
        except (KeyboardInterrupt, InterruptedError) as exc:
            _register_stage(
                stage2_dir, s2_run, "interrupted", extra={"parent_stage1": parent_stage1, "error": str(exc) or "Interrupted"}
            )
            raise
        except Exception as exc:
            _register_stage(stage2_dir, s2_run, "failed", extra={"parent_stage1": parent_stage1, "error": str(exc)})
            raise
        _register_stage(stage2_dir, s2_run, "completed", extra={"parent_stage1": parent_stage1, "transfer_report": transfer_report})
        return history


def _load_stage2_classifier(args, profile: dict, cohort: Cohort):
    pair = mae_pair_dir(args.run_root, args.trial)
    stage1_dir = pair / args.profile / "stage1"
    stage2_dir = pair / args.profile / "stage2"
    reg = read_json(stage2_dir / "registry.json")
    s2_run = reg["run"]
    shared = read_json(pair / "pair.json")
    expected_s1_run = {**shared, "stage": "stage1_mae", "condition": profile["condition"], "profile": args.profile}
    expected_s2_run = {**shared, "stage": "stage2_finetune", "condition": profile["condition"], "profile": args.profile}
    if (
        reg.get("status") not in {"completed", "experimentally_verified"}
        or s2_run != expected_s2_run
        or s2_run["dataset"] != cohort.identity
        or s2_run["class_mapping"] != cohort.classes.classes
        or reg.get("progress_sha256") != digest(stage2_dir / "progress.json")
    ):
        raise ValueError("Stage 2 Hiera-MAE checkpoint registry is incomplete or mismatched")
    _s1_path, s1_sha, _s1_state = verify_stage1_artifact(stage1_dir, expected_s1_run, require_complete=True)
    progress = read_json(stage2_dir / "progress.json")
    from experiments.q8 import completed
    if not completed(s2_run["recipe"]["stage2"], progress, progress["epoch"], "epochs"):
        raise ValueError("Incomplete stage 2 checkpoint")
    best_path = stage2_dir / "best.pt"
    best_sha = progress["best_sha256"]
    state = read_checkpoint(best_path, best_sha)
    if state.get("stage") != "stage2_finetune" or state.get("run") != s2_run or state["parent_stage1"]["checkpoint_sha256"] != s1_sha:
        raise ValueError("Stage 2 best checkpoint disagrees with its parent Stage 1 MAE artifact")
    allow_rect = bool(profile["preprocessing_condition"] != "E1" or getattr(args, "bucket_bank", None) is not None)
    clf = build_hiera_base_224(len(s2_run["class_mapping"]), allow_rectangular=allow_rect)
    clf.load_state_dict(state["model"], strict=True)
    device = torch.device(args.device)
    clf.to(device).eval()
    return s2_run, clf, device, best_path, best_sha, s1_sha


def _eval_loader(
    cohort: Cohort,
    condition: str,
    settings: dict,
    partitions: set[str],
    *,
    geometry=None,
    bank=None,
    seed_run: str = "",
) -> DataLoader:
    batch_size = settings["stage2"]["micro_batch_size"]
    if bank is not None and geometry is not None:
        from experiments.adapters import SharedDynamicDataset

        ds = SharedDynamicDataset(
            cohort.samples,
            partitions,
            condition,
            cohort.manifest,
            geometry,
            bank,
            arch_key="hiera",
            mean=settings["mean"],
            std=settings["std"],
            flip_probability=0.0,
            training=False,
            seed_run=seed_run,
        )
        from experiments.dataloader import resolve_prefetch_factor, worker_loader_kwargs

        s2_opts = worker_loader_kwargs(
            settings["stage2"]["workers"], pin_memory=settings["stage2"]["pin_memory"], device_type="cuda",
            prefetch_factor=resolve_prefetch_factor(settings["stage2"]),
            persistent_workers=settings["stage2"].get("persistent_workers"),
        )
        if ds.operation != "E1":
            return DataLoader(ds, batch_sampler=ds.batch_sampler(batch_size), **s2_opts)
        return DataLoader(ds, batch_size=batch_size, shuffle=False, **s2_opts)
    from experiments.dataloader import resolve_prefetch_factor, worker_loader_kwargs

    s2_opts = worker_loader_kwargs(
        settings["stage2"]["workers"], pin_memory=settings["stage2"]["pin_memory"], device_type="cuda",
        prefetch_factor=resolve_prefetch_factor(settings["stage2"]),
        persistent_workers=settings["stage2"].get("persistent_workers"),
    )
    img_cfg = {"mean": settings["mean"], "std": settings["std"], "resampling": settings["resampling"], "flip_probability": 0.0}
    ds = PairedDataset(cohort.samples, partitions, condition, img_cfg)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, **s2_opts)


@torch.inference_mode()
def export_osr_features(args, profile: dict, cohort: Cohort) -> dict:
    from convnextv2.evaluate import FeatureArtifact
    from osr.export import bind_export, classifier_input

    if args.output.suffix.lower() != ".parquet" or args.output.exists():
        raise ValueError("Feature export requires a new .parquet output path")
    run, clf, device, _path, sha, s1_sha = _load_stage2_classifier(args, profile, cohort)
    settings = run["recipe"]
    metadata = {
        **run,
        "stage": "stage2_finetune",
        "parent_stage1_sha256": s1_sha,
        "checkpoint_sha256": sha,
        "data": run["dataset"],
        "class_to_index": run["class_mapping"],
        "config_sha256": run["recipe_sha256"],
        "seed_run": run["paired_run"],
    }
    ref_cond = run["condition"] if run["condition"] in {"original", "foreground"} else cohort.identity.get("selection_condition", args.condition)
    metadata["feature_contract"] = feature_contract(
        metadata,
        model_id=HIERA_MODEL,
        normalization="mean_pool_then_layer_norm",
        reference_condition=ref_cond,
    )
    bind_export(metadata, clf, args.classifier_parameters)
    geometry, bank, _atlas = _load_dynamic_context(args, cohort, profile["preprocessing_condition"], training=False)
    loader = _eval_loader(cohort, args.condition, settings, {args.partition}, geometry=geometry, bank=bank, seed_run=run["paired_run"])
    if not len(loader.dataset):
        raise ValueError("Feature export requires a nonempty partition")

    def write(stream):
        with FeatureArtifact(stream, {"osr": json.dumps(metadata)}) as sink:
            for batch in loader:
                logits, pooled = clf.forward_with_features(batch["image"].to(device))
                sink(batch, pooled, logits.float(), classifier_input=classifier_input(metadata, pooled))

    atomic_write(args.output, write)
    return {"features": str(args.output), "feature_dim": 768, "checkpoint_sha256": sha, "parent_stage1_sha256": s1_sha}


def evaluate(args, profile: dict, cohort: Cohort) -> list[Path]:
    pair = mae_pair_dir(args.run_root, args.trial)
    stage2_dir = pair / args.profile / "stage2"
    stage1_dir = pair / args.profile / "stage1"
    with exclusive_writer(stage2_dir / "registry.lock"):
        run, clf, device, best_path, sha, s1_sha = _load_stage2_classifier(args, profile, cohort)
        settings = run["recipe"]
        cond_code = profile["preprocessing_condition"]
        geometry, bank, _atlas = _load_dynamic_context(args, cohort, cond_code, training=False)
        reference = run["condition"] if run["condition"] in {"original", "foreground"} else settings["selection_condition"]
        score_cfg = {"energy_temperature": settings["energy_temperature"], "known_acceptance": settings["known_acceptance"]}
        calibration = predict_rows(
            clf,
            _eval_loader(cohort, reference, settings, {"known_validation"}, geometry=geometry, bank=bank, seed_run=run["paired_run"]),
            device,
            score="mls",
            temperature=1.0,
        )
        tests = {
            cond: _eval_loader(cohort, cond, settings, {"known_test", "unknown_test"}, geometry=geometry, bank=bank, seed_run=run["paired_run"])
            for cond in args.test_condition
        }
        feature_sets = {}
        stability = None
        if args.semantic:
            train_feats = extract_features(
                clf,
                _eval_loader(cohort, reference, settings, {"known_train"}, geometry=geometry, bank=bank, seed_run=run["paired_run"]),
                device,
                sha,
            )
            feature_sets = {cond: extract_features(clf, ldr, device, sha) for cond, ldr in tests.items()}
            if {"original", "foreground"} <= set(feature_sets):
                stability = representation_stability(feature_sets["original"], feature_sets["foreground"])
        s1_history = read_json(stage1_dir / "progress.json").get("history", [])
        img_cfg = {"mean": settings["mean"], "std": settings["std"], "resampling": settings["resampling"], "flip_probability": 0.0}
        paths: list[Path] = []
        for cond, loader in tests.items():
            test_rows = predict_rows(clf, loader, device, score="mls", temperature=1.0)
            context = {
                "checkpoint_sha256": sha,
                "parent_stage1_sha256": s1_sha,
                "source_condition": reference,
                "evaluation_condition": cond,
                "policy": "training_matched_threshold_transfer",
                "cohort_sha256": prediction_identity(calibration),
            }
            measured = score_evaluation(calibration, test_rows, len(cohort.classes.classes), score_cfg, context)
            if s1_history:
                measured["mae_pretraining_summary"] = {
                    "epochs": len(s1_history),
                    "first_epoch_loss": s1_history[0].get("loss"),
                    "last_epoch_loss": s1_history[-1].get("loss"),
                    "last_zero_variance_units": s1_history[-1].get("zero_variance_units"),
                    "last_fg_only_mse": s1_history[-1].get("fg_only_mse"),
                    "last_bg_only_mse": s1_history[-1].get("bg_only_mse"),
                    "last_masked_fg_fraction": s1_history[-1].get("masked_fg_fraction"),
                    "last_bg_only_masked_units": s1_history[-1].get("bg_only_masked_units"),
                    "scientific_caution": (
                        "Lower reconstruction loss on constant black backgrounds does not alone "
                        "establish better semantic learning; evaluate via downstream OSR metrics."
                    ),
                }
            if args.semantic:
                measured["semantic"] = feature_report(train_feats, feature_sets[cond], projection=args.projection)
                measured["semantic"]["matched_input_stability"] = stability
            if args.probes and cond == "original":
                from standard_vit.semantic import resolve_mls_threshold

                mls_thr = resolve_mls_threshold(
                    getattr(args, "osr_calibration", None), expected_checkpoint_sha256=sha
                )
                measured["background_probes"] = diagnostic_report(
                    clf, cohort, img_cfg, device, read_json(args.probes),
                    attribution=args.input_gradient, osr_threshold=mls_thr,
                    overlay_dir=getattr(args, "overlay_dir", None),
                )
            out = Path(args.output) / args.profile / f"trial-{args.trial:03}" / cond / "evaluation.json"
            write_json(
                out,
                {
                    "run": run,
                    "training_condition": reference,
                    "test_condition": cond,
                    "checkpoint": str(best_path.resolve()),
                    "checkpoint_sha256": sha,
                    "parent_stage1_sha256": s1_sha,
                    "test_identity_sha256": prediction_identity(test_rows),
                    "annotation_guided_foreground": cond == "foreground",
                    "measured": measured,
                    "calibration": calibration,
                    "test": test_rows,
                },
            )
            paths.append(out)
        return paths


def cross_evaluate(args, config: dict, cohort: Cohort) -> list[Path]:
    from argparse import Namespace

    selected = [(name, prof) for name, prof in config.items() if name in IMPLEMENTED_HIERA_MAE_PROFILES]
    ops = [(Namespace(**vars(args), profile=name), prof) for name, prof in selected]
    paths = [path for opts, prof in ops for path in evaluate(opts, prof, cohort)]
    ids = {read_json(p)["test_identity_sha256"] for p in paths}
    expected = len(selected) * len(args.test_condition)
    if len(paths) != expected or len(ids) != 1:
        raise ValueError(f"All {expected} Hiera-MAE cross-evaluation cells must share identical test identities")
    return paths


def summarize(root: Path, trials: list[int], output: Path) -> dict:
    root, output = Path(root), Path(output)
    if not trials or len(set(trials)) != len(trials) or any(t < 0 for t in trials):
        raise ValueError("Trial IDs must be unique and nonnegative")
    if output.suffix.lower() != ".json":
        raise ValueError("Summary output must end in .json")
    metrics = ("known_top1", "auroc", "oscr", "tnr_at_95_tpr", "calibrated_unknown_tnr")

    def desc(vals):
        return {"mean": mean(vals) if vals else None, "sample_sd": stdev(vals) if len(vals) > 1 else None, "count": len(vals)}

    report = {"strategy": TRAINING_STRATEGY, "score": "mls", "requested_trials": trials, "test_conditions": {}}
    for cond in ("original", "foreground"):
        rows = []
        for trial in trials:
            pair = {}
            for profile in IMPLEMENTED_HIERA_MAE_PROFILES:
                p = root / profile / f"trial-{trial:03}" / cond / "evaluation.json"
                if not p.is_file():
                    pair[profile] = {"status": "pending", **dict.fromkeys(metrics)}
                    continue
                data = read_json(p)
                mls = data["measured"]["mls"]
                pair[profile] = {
                    "status": "evaluated",
                    "checkpoint_sha256": data["checkpoint_sha256"],
                    "known_top1": mls["known_classification"].get("top1"),
                    **{k: mls["unknown_detection"].get(k) for k in metrics[1:]},
                }
            gain = {
                k: pair["HIERA-E4"][k] - pair["HIERA-E1"][k]
                if all(pair[prof][k] is not None for prof in ("HIERA-E1", "HIERA-E4"))
                else None
                for k in metrics
            }
            rows.append({"trial": trial, "results": pair, "foreground_minus_original": gain})
        report["test_conditions"][cond] = {
            "trials": rows,
            "by_training_profile": {
                prof: {k: desc([r["results"][prof][k] for r in rows if r["results"][prof][k] is not None]) for k in metrics}
                for prof in IMPLEMENTED_HIERA_MAE_PROFILES
            },
            "paired": {k: desc([r["foreground_minus_original"][k] for r in rows if r["foreground_minus_original"][k] is not None]) for k in metrics},
        }
    write_json(output, report)
    return report
