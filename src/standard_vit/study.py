"""Production evidence, paired-run provenance and post-training orchestration."""

from dataclasses import dataclass
from math import ceil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml
from pyarrow.parquet import ParquetFile

from readiness import preflight
from workspace import live_path, provenance_path
from .evidence import acquisition_evidence, check_approval, git_commit, verify_archives
from .config import VIT_MODEL, read_json
from .data import (ClassSplit, PairedDataset, active_membership, annotation_audit, exposure_summary,
                   paired_samples, verify_paired_images)
from .engine import epoch_path, fit, read_checkpoint
from .features import feature_contract
from .metrics import calibration_threshold, evaluate_test_rows, knownness, predict_rows
from .model import build_model, restore_initial
from .repro import digest, exclusive_writer, initialize_rng, json_digest, seed, write_json
from .resources import check_capacity, resource_check, runtime
from .registry import check_run, register_run, verified_progress


@dataclass(frozen=True)
class Cohort:
    classes: ClassSplit
    samples: list
    identity: dict
    manifest: Path
    foreground_root: Path
    archives: dict | None = None


SCHEMA_1_2_SHA256 = "bfd26e0d6127c16be932d0970bf96f0081f866e4a8ab1a17085b6a7acabbb8c9"
SCHEMA_1_3_C2_SHA256 = "d285b207532675bbc3c95358a5c77da88ad5e0c60ac53eefe7abeb46e673e2ac"


def _validate_v13_metadata_invariants(manifest):
    columns = [
        "instance_id", "storage_layout", "active_membership", "crop_x0", "crop_y0", "crop_w", "crop_h",
        "crop_bbox_xyxy", "stored_height", "stored_width", "mask_height", "mask_width",
        "canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right", "dx", "dy",
        "foreground_pixel_count", "background_pixel_count",
    ]
    null_square_fields = ("canvas_size", "pad_top", "pad_bottom", "pad_left", "pad_right", "dx", "dy")
    null_empty_fields = ("crop_bbox_xyxy", "crop_x0", "crop_y0", "crop_w", "crop_h",
                         "stored_height", "stored_width", "mask_height", "mask_width")
    with ParquetFile(manifest) as parquet:
        for batch in parquet.iter_batches(columns=columns, batch_size=8192):
            for row in batch.to_pylist():
                iid = row["instance_id"]
                if row["storage_layout"] != "native_tight_rect_v1":
                    raise ValueError(f"Unexpected storage_layout for {iid}: {row['storage_layout']!r}")
                if any(row[key] is not None for key in null_square_fields):
                    raise ValueError(f"Unexpected non-null square padding fields for v1.3.0 row {iid}")
                fg = row["foreground_pixel_count"]
                bg = row["background_pixel_count"]
                if fg > 0:
                    ch, cw = row["crop_h"], row["crop_w"]
                    if (ch is None or cw is None or ch < 1 or cw < 1
                            or (row["stored_height"], row["stored_width"]) != (ch, cw)
                            or (row["mask_height"], row["mask_width"]) != (ch, cw)
                            or fg > ch * cw or bg != ch * cw - fg):
                        raise ValueError(f"Invalid tight rectangular foreground invariants for {iid}")
                    if (row["crop_bbox_xyxy"] is None or row["crop_x0"] is None or row["crop_y0"] is None
                            or row["crop_bbox_xyxy"] != [row["crop_x0"], row["crop_y0"],
                                                         row["crop_x0"] + cw, row["crop_y0"] + ch]):
                        raise ValueError(f"Invalid crop_bbox_xyxy for {iid}")
                elif fg == 0:
                    if row["active_membership"] or bg != 0 or any(row[key] is not None for key in null_empty_fields):
                        raise ValueError(f"Invalid empty/rejected v1.3.0 invariants for {iid}")
                else:
                    raise ValueError(f"Negative foreground_pixel_count for {iid}")


def relocated_acquisition_config(production, acquisition_root):
    """Resolve copies of acquisition inputs without altering signed YAML or manifests."""
    from .evidence import ACQUISITION

    original_root = provenance_path(production["download_root"]).parent
    target = live_path(acquisition_root)
    runtime = dict(production)
    for key in ("download_root", "verified_inventory", *ACQUISITION):
        original = provenance_path(production[key])
        if original.is_relative_to(original_root):
            runtime[key] = str(live_path(target / original.relative_to(original_root)))
        elif key in ACQUISITION and original.name == ACQUISITION[key][0]:
            runtime[key] = str(live_path(target / "external" / ACQUISITION[key][0]))
        else:
            raise ValueError(f"Cannot relocate acquisition path: {key}")
    return runtime


def load_cohort(path, *, paired_options=False):
    return _load_study(path, paired_options=paired_options, receipt=None)


def verified_study_metadata(path, receipt):
    """Inspect a receipt-bound study for planning only, without creating a training cohort."""
    return _load_study(path, paired_options=True, receipt=live_path(receipt))


def _load_study(path, *, paired_options, receipt):
    path = live_path(path)
    spec = read_json(path)
    keys = {"bbox_root", "foreground_root", "class_split", "cohort", "production_config"}
    options = {"sampling", "selection_condition"} if paired_options else set()
    relocation_keys = {"relocation_evidence", "relocation_evidence_sha256"}
    if not isinstance(spec, dict):
        raise ValueError("Supply canonical roots, class split, cohort and effective production configuration")
    acquisition_option = {"acquisition_root"} if "acquisition_root" in spec else set()
    present_reloc = set(spec) & relocation_keys
    if acquisition_option and present_reloc != relocation_keys:
        raise ValueError("Acquisition relocation requires verified dataset relocation evidence")
    if present_reloc and present_reloc != relocation_keys:
        raise ValueError("Relocation requires both relocation_evidence and relocation_evidence_sha256")
    if (spec.keys() != keys | options | present_reloc | acquisition_option
            or any(not isinstance(value, str) or not value for value in spec.values())):
        raise ValueError("Supply canonical roots, class split, cohort and effective production configuration")
    if paired_options and (spec["sampling"] != "matched_instance_exposures"
                           or spec["selection_condition"] not in {"original", "foreground"}):
        raise ValueError("Require matched instance exposures and one shared known-validation condition")
    paths = {key: live_path(path.parent / spec[key]) for key in keys}
    production = yaml.safe_load(paths["production_config"].read_text(encoding="utf-8-sig"))
    if not isinstance(production, dict):
        raise ValueError("The effective production configuration must be a YAML mapping")
    runtime_config = (relocated_acquisition_config(production, path.parent / spec["acquisition_root"])
                      if acquisition_option else production)
    source = preflight(runtime_config)
    hashes = source["sha256"]
    acquisition, archives = acquisition_evidence(runtime_config, source, original_config=production)
    fg = paths["foreground_root"]
    manifest = fg / "annotations/metadata.parquet"
    proof = fg / "reports/REPRODUCIBILITY_MANIFEST.json"
    inventory = digest(runtime_config["verified_inventory"])
    verified = read_json(proof)
    report = fg / "reports/DATASET_INTEGRITY_REPORT.md"
    with report.open(encoding="utf-8") as stream:
        header = stream.readline().strip()
    if (header != "# Production — checks passed" or not isinstance(verified, dict)
            or not isinstance(verified.get("counts"), dict) or verified["smoke"] is not False
            or verified["inventory_sha256"] != inventory
            or verified.get("schema_version") not in ("1.2.0", "1.3.0")
            or verified.get("preprocessing_version") not in ("1.2", "1.3")
            or verified["counts"].get("failed", 0) != 0
            or min(verified["counts"].get(key, 0) for key in ("active_train", "active_validation")) < 1):
        raise ValueError("Complete audited production foreground data for the verified inventory is required")
    from storage import DEFAULT_SCHEMA_PATH, load_schema

    schema_version = verified["schema_version"]
    preprocessing_version = verified["preprocessing_version"]
    filtering_strategy = verified.get("component_filtering_strategy")
    if schema_version == "1.2.0":
        if preprocessing_version != "1.2" or filtering_strategy not in (None, "C2"):
            raise ValueError("Schema 1.2.0 production manifest requires preprocessing_version '1.2' and C2 filtering")
        expected_schema_sha256 = SCHEMA_1_2_SHA256
    elif preprocessing_version == "1.2":
        if filtering_strategy not in (None, "C2"):
            raise ValueError("Schema 1.3.0 preprocessing_version '1.2' requires C2 filtering")
        expected_schema_sha256 = SCHEMA_1_3_C2_SHA256
    else:
        if filtering_strategy not in (None, "C0"):
            raise ValueError("Schema 1.3.0 preprocessing_version '1.3' requires C0 filtering")
        expected_schema_sha256 = digest(DEFAULT_SCHEMA_PATH)
    schemas, _ = load_schema(schema_version=schema_version)
    expected_metadata_fields = 82 if schema_version == "1.2.0" else 85
    if len(schemas["metadata"]) != expected_metadata_fields:
        raise ValueError(
            f"Metadata schema {schema_version} has {len(schemas['metadata'])} fields, "
            f"expected {expected_metadata_fields}"
        )

    counts = verified["counts"]
    active = active_membership(fg)
    active_counts = {split: sum(entry[0] == split for entry in active.values())
                     for split in ("train", "validation")}
    tables = {
        manifest: (counts["valid_boxes"], schemas["metadata"]),
        paths["bbox_root"] / "metadata/source_manifest.parquet": (counts["eligible"], schemas["bbox_source_manifest"]),
        paths["bbox_root"] / "metadata/bounding_box_manifest.parquet": (
            counts["valid_boxes"], schemas["bbox_bounding_box_manifest"]),

    }
    config_hash = digest(paths["production_config"])
    root = provenance_path(production["destination"]) if present_reloc else live_path(production["destination"])
    relocation_meta = None
    if present_reloc:
        from experiments.relocation import validate_relocation_evidence

        reloc_path = live_path(path.parent / spec["relocation_evidence"])
        relocation_meta = validate_relocation_evidence(
            reloc_path,
            trusted_sha256=spec["relocation_evidence_sha256"],
            production_config_path=paths["production_config"],
            production=production,
            bbox_root=paths["bbox_root"],
            foreground_root=fg,
            repro_manifest=verified,
            integrity_report_path=report,
            deep=False,
        )
        root_ok = (provenance_path(verified["root"]) == root
                   and paths["bbox_root"] == Path(relocation_meta["destination_root"]) / "ImageNet-BBox"
                   and fg == Path(relocation_meta["destination_root"]) / "ImageNet-Instance-Foreground")
    else:
        root_ok = (live_path(verified["root"]) == root
                   and paths["bbox_root"] == root / "ImageNet-BBox"
                   and fg == root / "ImageNet-Instance-Foreground")
    if (not root_ok
            or verified.get("config_sha256") != config_hash
            or verified.get("schema_sha256") != expected_schema_sha256
            or not str(verified.get("run_id", "")).startswith("run_prod_")
            or counts["inventoried"] != counts["eligible"] + counts.get("excluded", 0)
            or counts["valid_boxes"] != counts["extracted"] + counts.get("empty", 0)
            or counts["extracted"] != (sum(active_counts.values()) + counts.get("duplicate", 0)
                                      + counts.get("quarantine", 0))
            or any(active_counts[split] != counts[f"active_{split}"] for split in active_counts)):
        raise ValueError("Production foreground audit disagrees with dataset artifacts or provenance")
    for table, (count, schema) in tables.items():
        with ParquetFile(table) as parquet:
            if parquet.metadata.num_rows != count or not parquet.schema_arrow.equals(schema):
                raise ValueError(f"Production audit table count or schema differs: {table}")
    if schema_version == "1.3.0" and receipt is None:
        _validate_v13_metadata_invariants(manifest)
    identity = {
        "manifest": digest(manifest), "cohort": digest(paths["cohort"]),
        "class_split": digest(paths["class_split"]), "inventory": inventory,
        "production_config": config_hash, "foreground_audit": digest(proof), "integrity_report": digest(report),
        "source_manifest": digest(paths["bbox_root"] / "metadata/source_manifest.parquet"),
        "box_manifest": digest(paths["bbox_root"] / "metadata/bounding_box_manifest.parquet"),
        "active_train": digest(fg / "splits/train.csv"),
        "active_validation": digest(fg / "splits/validation.csv"),
        "acquisition_manifest": digest(acquisition),
        **{key: hashes[key] for key in archives},
        **{key: spec[key] for key in options},
    }
    if relocation_meta is not None:
        identity["relocation_evidence_sha256"] = relocation_meta["relocation_evidence_sha256"]
        identity["original_production_root"] = relocation_meta["original_root"]
        identity["relocated_dataset_root"] = relocation_meta["destination_root"]
        identity["relocation_snapshot_sha256"] = relocation_meta["snapshot_sha256"]
    classes = ClassSplit.from_json(paths["class_split"])
    class_mapping = read_json(paths["bbox_root"] / "metadata/class_mapping.json")
    foreground_mapping = read_json(fg / "annotations/class_mapping.json")
    if class_mapping != foreground_mapping:
        raise ValueError("Original and foreground datasets disagree on canonical class mappings")
    if not set().union(*classes.partitions.values()) <= class_mapping.keys():
        raise ValueError("The approved split contains classes outside the ImageNet mapping")
    split_spec = read_json(paths["class_split"])
    if split_spec.get("partition_name") == "cand_700k_100uv_200u":
        from experiments.partition import validate_partition_manifest

        validate_partition_manifest(split_spec, require_approved=True, canonical_wnids=list(class_mapping))
    identity["dataset_class_mapping"] = json_digest(class_mapping)
    if receipt is not None:
        from collections import Counter
        from .data import cohort_assignments

        proof = read_json(receipt)
        if (proof.get("schema") != 1 or proof.get("verified") is not True or proof.get("dataset") != identity
                or proof.get("checked_images", 0) <= 0 or identity.get("selection_condition") != "foreground"):
            raise ValueError("Verified planning receipt does not match the current NVMe study")
        counts = Counter(cohort_assignments(paths["cohort"]).values())
        if counts != proof["exposures"]["samples"]:
            raise ValueError("Cohort counts differ from the verified receipt")
        return Cohort(classes, [], identity, manifest, fg, archives)
    samples = paired_samples(manifest, paths["cohort"], classes, paths["bbox_root"], fg,
                             active=active)
    return Cohort(classes, samples, identity, manifest, fg, archives)


def dataset_report(cohort):
    annotations = annotation_audit(cohort.samples, cohort.classes, known_only=True)
    eligible = not (annotations["conflicting_cohort_labels"] or annotations["annotated_unknown_training_exposure"])
    return {"schema": 1, "verified": eligible, "dataset": cohort.identity,
            "checked_images": verify_paired_images(cohort.samples),
            "exposures": exposure_summary(cohort.samples), "annotations": annotations}


def validate_dataset(cohort, receipt):
    report = dataset_report(cohort)
    write_json(receipt, report)
    if not report["verified"]:
        raise ValueError("Resolve the recorded source-label conflicts or annotated unknown exposure in the paired cohort")
    return report


def check_receipt(cohort, path):
    proof = read_json(path)
    if not isinstance(proof, dict) or proof.get("dataset") != cohort.identity or proof.get("verified") is not True:
        raise ValueError("Dataset verification receipt does not match the current inputs or exposure policy")
    if proof != dataset_report(cohort):
        raise ValueError("Dataset verification receipt differs from the current file and annotation checks")
    return proof


def production_gate(args, profile, settings, cohort):
    model_id = args.model_id
    commit = git_commit(require_clean=True)
    train_samples = sum(row.partition == "known_train" for row in cohort.samples)
    total_updates = settings["epochs"] * ceil(train_samples / (settings["micro_batch_size"] * settings["accumulation"]))
    if settings["warmup_updates"] >= total_updates:
        raise ValueError("Approved warmup must be shorter than the training update budget")
    approval = check_approval(
        args.approval, args.approval_sha256, dataset=cohort.identity, receipt=args.receipt,
        settings=settings, strategy=profile["initialization"], evidence=args.resources,
        policy=args.annotation_policy, commit=commit, model_id=model_id,
    )
    device = torch.device(args.device)
    evidence = read_json(args.resources)
    checked = resource_check(device, settings, evidence, classes=len(cohort.classes.classes), model_id=model_id)
    check_receipt(cohort, args.receipt)
    verify_archives(cohort.archives, cohort.identity)
    return {"repository_commit": commit, "approval_sha256": approval,
            "resource_evidence_sha256": digest(args.resources),
            "peak_reserved_bytes": checked.get("peak_reserved_bytes")}


def pair_directory(root, strategy, trial, *, model_id=VIT_MODEL):
    root = Path(root)
    if model_id != VIT_MODEL:
        root /= model_id
    return root / ("scratch" if strategy == "scratch" else "transfer") / f"trial-{trial:03}"


def register_pair(directory, plan):
    path = directory / "pair.json"
    with exclusive_writer(directory / "pair.lock"):
        if path.exists():
            if read_json(path) != plan:
                raise ValueError("Paired trial must share the recipe, initial state and cohort")
        else:
            write_json(path, plan)


def initial_network(args, profile, settings, cohort):
    strategy = profile["initialization"]
    known = list(cohort.classes.classes)
    pair = pair_directory(args.run_root, strategy, args.trial, model_id=args.model_id)
    network = build_model(len(known), drop_path_rate=settings["drop_path_rate"],
                          gradient_checkpointing=settings["gradient_checkpointing"], model_id=args.model_id)
    initial = restore_initial(network, pair / "initial.pt", args.initial_sha256, known, args.trial, strategy,
                              verify_scratch=True, model_id=args.model_id)
    return network, initial


def prepare_run(args, profile, settings, cohort):
    gate = production_gate(args, profile, settings, cohort)
    device = torch.device(args.device)
    strategy = profile["initialization"]
    pair = pair_directory(args.run_root, strategy, args.trial, model_id=args.model_id)
    paired_run = f"{strategy}:trial-{args.trial}"
    if args.model_id != VIT_MODEL:
        paired_run = f"{args.model_id}:{paired_run}"
    network, initial = initial_network(args, profile, settings, cohort)
    shared = {"paired_run": paired_run, "trial": args.trial, "initialization": initial,
              "initial_sha256": args.initial_sha256, "class_mapping": cohort.classes.classes,
              "dataset": cohort.identity, "recipe": settings, "recipe_sha256": json_digest(settings),
              "image_resolution": 224, "effective_batch_size": settings["micro_batch_size"] * settings["accumulation"],
              "seed": seed("training", run=paired_run, stream="global"),
              "git": gate["repository_commit"], "approval_sha256": gate["approval_sha256"],
              "resource_evidence_sha256": gate["resource_evidence_sha256"], "runtime": runtime(device)}
    run = {**shared, "condition": profile["condition"], "profile": args.profile}
    return network, shared, run, pair, device, gate


def readiness(args, profile, settings, cohort):
    _, shared, run, pair, _, gate = prepare_run(args, profile, settings, cohort)
    register_pair(pair, shared)
    output = pair / args.profile
    with exclusive_writer(output / "registry.lock"):
        path = output / "registry.json"
        if path.exists():
            if read_json(path)["run"] != run:
                raise ValueError("Readiness inputs differ from the registered experiment")
        else:
            register_run(output, run, "ready_for_authorized_training")
    return {"status": "ready_for_authorized_training", "run": run, **gate}


def train(args, profile, settings, cohort):
    from .config import require_training_authorization

    require_training_authorization(profile, args.authorize_training, getattr(args, "authorize_fallback", False))
    network, shared, run, pair, device, gate = prepare_run(args, profile, settings, cohort)
    register_pair(pair, shared)
    output = pair / args.profile
    with exclusive_writer(output / "registry.lock"):
        check_run(output, run, resume=args.resume)
        progress_path = output / "progress.json"
        if args.resume and progress_path.is_file():
            progress = verified_progress(output, run)
            if progress["epoch"] == settings["epochs"]:
                latest = read_checkpoint(epoch_path(output, progress["epoch"]), progress["latest_sha256"])
                if latest["run"] != run or latest["history"] != progress["history"]:
                    raise ValueError("Recovered checkpoint differs from the registered run")
                register_run(output, run, "completed")
                return progress["history"]
        register_run(output, run, "running")
        try:
            initialize_rng(run["paired_run"], device)
            network.to(device)
            training = PairedDataset(cohort.samples, {"known_train"}, run["condition"], settings,
                                     run=run["paired_run"], training=True)
            validation = PairedDataset(cohort.samples, {"known_validation"}, settings["selection_condition"], settings)
            history = fit(network, training, validation, settings, device, run, output,
                          resume=args.resume and progress_path.is_file(),
                          check_resources=lambda: check_capacity(device, gate["peak_reserved_bytes"]))
        except (KeyboardInterrupt, InterruptedError) as exc:
            register_run(output, run, "interrupted", error=str(exc) or "Keyboard interrupt")
            raise
        except Exception as exc:
            register_run(output, run, "failed", error=str(exc))
            raise
        register_run(output, run, "completed")
        return history


def evaluation_data(cohort, condition, settings, partitions):
    from experiments.dataloader import resolve_prefetch_factor, worker_loader_kwargs

    opts = worker_loader_kwargs(
        settings["workers"], pin_memory=settings["pin_memory"], device_type="cuda",
        prefetch_factor=resolve_prefetch_factor(settings), persistent_workers=settings.get("persistent_workers"),
    )
    dataset = PairedDataset(cohort.samples, partitions, condition, settings)
    return DataLoader(dataset, batch_size=settings["micro_batch_size"], shuffle=False, **opts)


def score_evaluation(calibration, test, num_classes, settings, context):
    from .semantic import difficulty_subsets

    def reweight(rows, score):
        for start in range(0, len(rows), 256):
            block = rows[start:start + 256]
            scores = knownness(torch.tensor([row["logits"] for row in block]), score,
                               settings["energy_temperature"]).tolist()
            for row, value in zip(block, scores, strict=True):
                row.setdefault("scores", {})[score] = value
                row["score"] = value

    comparison = {}
    for score in ("mls", "msp", "energy"):
        reweight(calibration, score)
        reweight(test, score)
        threshold = calibration_threshold(calibration, target=settings["known_acceptance"])
        metrics = evaluate_test_rows(test, num_classes, threshold)
        metrics["calibration"] = {
            **context, "score": score, "orientation": "higher_is_known", "partition": "known_validation",
            "cohort": context["cohort_sha256"],
            "target": settings["known_acceptance"], "threshold": threshold, "count": len(calibration),
            "observed_acceptance": sum(row["score"] >= threshold for row in calibration) / len(calibration),
        }
        from osr.evaluation import secondary_scores

        metrics.update(secondary_scores(calibration, test, num_classes, threshold, method=score,
                                        identity={k: v for k, v in context.items() if k != "evaluation_condition"}))
        subsets = difficulty_subsets(test)
        metrics["by_unknown_difficulty"] = {
            name: evaluate_test_rows(rows, num_classes, threshold)["unknown_detection"].get("auroc")
            for name, rows in subsets.items()
        }
        metrics["unavailable_difficulty"] = {
            name: "No approved difficulty labels in this test cohort"
            for name in ("hard", "easy") if name not in subsets
        }
        comparison[score] = metrics
    for row in (*calibration, *test):
        row["score"] = row["scores"]["mls"]
    return comparison


IDENTITY_COLUMNS = ("instance_id", "source_image_id", "source_split", "box_idx", "wnid", "label",
                    "partition", "difficulty")


def prediction_identity(rows):
    return json_digest([[row[key] for key in IDENTITY_COLUMNS] for row in rows])


def checkpoint_context(args, profile, cohort):
    pair = pair_directory(args.run_root, profile["initialization"], args.trial, model_id=args.model_id)
    directory = pair / args.profile
    record = read_json(directory / "registry.json")
    run = record["run"]
    shared = read_json(pair / "pair.json")
    if (record.get("schema") != 1 or record["status"] not in {"completed", "experimentally_verified"}
            or run != {**shared, "condition": profile["condition"], "profile": args.profile}
            or run["dataset"] != cohort.identity or run["class_mapping"] != cohort.classes.classes
            or run["trial"] != args.trial or run["initialization"]["strategy"] != profile["initialization"]
            or run["initialization"]["model"] != args.model_id
            or record["progress_sha256"] != digest(directory / "progress.json")):
        raise ValueError("Evaluation requires a completed checkpoint with matching registered provenance")
    return directory, record, shared


def _load_inference_checkpoint(args, directory, registry):
    run = registry["run"]
    progress = verified_progress(directory, run, require_complete=True)
    path = epoch_path(directory, progress["best_epoch"])
    sha = progress["best_sha256"]
    state = read_checkpoint(path, sha)
    if (state["schema"] != 1 or state["run"] != run or state["epoch"] != progress["best_epoch"]
            or state["history"] != progress["history"][:state["epoch"]]):
        raise ValueError("Checkpoint contents differ from the registered best epoch")
    device = torch.device(args.device)
    settings = run["recipe"]
    model = build_model(len(run["class_mapping"]), model_id=args.model_id)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.to(device).eval()

    return run, model, device, path, sha


@torch.inference_mode()
def export_osr_features(args, profile, cohort):
    import json

    from convnextv2.evaluate import FeatureArtifact
    from models.classification import forward_with_features
    from osr.export import bind_export, classifier_input
    from .repro import atomic_write

    if args.output.suffix.lower() != ".parquet" or args.output.exists():
        raise ValueError("Feature export requires a new .parquet output")
    if profile["group"] == "optional_benchmark":
        raise ValueError("Canonical ImageNet feature export requires a completed ImageNet profile")
    directory = pair_directory(args.run_root, profile["initialization"], args.trial, model_id=args.model_id) / args.profile
    with exclusive_writer(directory / "registry.lock"):
        _, record, _ = checkpoint_context(args, profile, cohort)
        run, model, device, _path, sha = _load_inference_checkpoint(args, directory, record)
        metadata = {**run, "checkpoint_sha256": sha, "data": run["dataset"], "class_to_index": run["class_mapping"],
                    "config_sha256": run["recipe_sha256"], "seed_run": run["paired_run"]}
        metadata["feature_contract"] = feature_contract(
            metadata, model_id=args.model_id,
            normalization="cls_final_layer_norm" if args.model_id == VIT_MODEL else "mean_pool_then_layer_norm")
        bind_export(metadata, model, args.classifier_parameters)
        loader = evaluation_data(cohort, args.condition, run["recipe"], {args.partition})
        if not len(loader.dataset):
            raise ValueError("Feature export requires a nonempty partition")
        def write(stream):
            with FeatureArtifact(stream, {"osr": json.dumps(metadata)}) as sink:
                for batch in loader:
                    logits, pooled = forward_with_features(model, batch["image"].to(device))
                    sink(batch, pooled, logits.float(), classifier_input=classifier_input(metadata, pooled))

        atomic_write(args.output, write)
        return {"features": str(args.output), "checkpoint_sha256": sha, "partition": args.partition}


def evaluate(args, profile, cohort):
    from .semantic import diagnostic_report, extract_features, feature_report, representation_stability
    from .repro import atomic_write

    directory = pair_directory(args.run_root, profile["initialization"], args.trial, model_id=args.model_id) / args.profile
    with exclusive_writer(directory / "registry.lock"):
        _, registry, _ = checkpoint_context(args, profile, cohort)
        run, model, device, path, sha = _load_inference_checkpoint(args, directory, registry)
        settings = run["recipe"]

        def loader(condition, partitions):
            return evaluation_data(cohort, condition, settings, partitions)

        reference = run["condition"]
        val = loader(reference, {"known_validation"})
        calibration = predict_rows(model, val, device, score="mls", temperature=1.0)
        tests = {condition: loader(condition, {"known_test", "unknown_test"}) for condition in args.test_condition}
        feature_sets = {}
        stability = None
        feature_kind = "cls" if args.model_id == VIT_MODEL else "pooled"
        feature_digest = f"{feature_kind}_features_sha256"
        if args.semantic:
            # Semantic fitting always uses the checkpoint's own known training input condition.
            training = extract_features(model, loader(reference, {"known_train"}), device, sha)
            feature_sets = {condition: extract_features(model, test, device, sha) for condition, test in tests.items()}
            if len(feature_sets) == 2:
                stability = representation_stability(feature_sets["original"], feature_sets["foreground"])

        paths = []
        evaluations = dict(registry["evaluations"])
        for condition, local in tests.items():
            test = predict_rows(model, local, device, score="mls", temperature=1.0)
            context = {"checkpoint_sha256": sha, "source_condition": reference, "evaluation_condition": condition,
                       "policy": "training_matched_threshold_transfer", "cohort_sha256": prediction_identity(calibration)}
            measured = score_evaluation(calibration, test, len(cohort.classes.classes), settings, context)
            output = Path(args.output) / args.profile / f"trial-{args.trial:03}" / condition
            if args.semantic:
                feature_path = output / f"{feature_kind}.pt"
                features = feature_sets[condition]
                measured["semantic"] = feature_report(training, features, projection=args.projection)
                measured["semantic"]["matched_input_stability"] = stability
                if stability is None:
                    measured["semantic"]["stability_unavailable"] = "Select both input conditions"
            if args.probes and condition == "original":
                measured["background_probes"] = diagnostic_report(model, cohort, settings, device,
                                                                 read_json(args.probes), attribution=args.input_gradient)
            result = output / "evaluation.json"
            test_identity = prediction_identity(test)
            if result.is_file():
                previous = read_json(result)
                if (previous.get("run") != run or previous.get("checkpoint_sha256") != sha
                        or previous.get("test_identity_sha256") != test_identity
                        or previous.get("test_condition") != condition):
                    raise ValueError(f"Existing evaluation has different provenance: {result}")
                registered = evaluations.get(condition, {}).get("sha256")
                existing = previous["measured"] if registered == digest(result) else {}
                if not args.semantic and "semantic" in existing:
                    measured["semantic"] = existing["semantic"]
                    feature_sha = existing[feature_digest]
                    if digest(output / f"{feature_kind}.pt") != feature_sha:
                        raise ValueError("Existing feature artifact digest differs")
                    measured[feature_digest] = feature_sha
                if not args.probes and "background_probes" in existing:
                    measured["background_probes"] = existing["background_probes"]
            if args.semantic:
                export = {"reference": training, "test": features}
                if feature_kind != "cls":
                    export = {key: {("features" if name == "cls" else name): value
                                    for name, value in group.items()} for key, group in export.items()}
                export["run"] = run
                export["feature_contract"] = feature_contract({
                    **run, "checkpoint_sha256": sha, "data": run["dataset"], "class_to_index": run["class_mapping"],
                    "config_sha256": run["recipe_sha256"], "seed_run": run["paired_run"],
                }, model_id=args.model_id, normalization=("cls_final_layer_norm" if feature_kind == "cls"
                                                        else "mean_pool_then_layer_norm"))
                atomic_write(feature_path, lambda stream: torch.save(export, stream))
                measured[feature_digest] = digest(feature_path)
            write_json(result, {"run": run, "training_condition": reference, "test_condition": condition,
                                "checkpoint": str(path.resolve()), "checkpoint_sha256": sha,
                                "test_identity_sha256": test_identity, "measured": measured,
                                "calibration": calibration, "test": test})
            evaluations[condition] = {
                "path": str(result.resolve()), "sha256": digest(result), "checkpoint_sha256": sha,
                "test_identity_sha256": test_identity,
                "metrics": {"known_top1": measured["mls"]["known_classification"].get("top1"),
                            "auroc": measured["mls"]["unknown_detection"].get("auroc")},
            }
            paths.append(result)
        status = "experimentally_verified" if set(evaluations) == {"original", "foreground"} else "completed"
        register_run(directory, run, status, evaluations=evaluations)
        return paths


def cross_evaluate(args, config, cohort):
    from argparse import Namespace

    operations = [(Namespace(**vars(args), profile=name), profile) for name, profile in config.items()
                  if profile["group"] == "primary"]
    contexts = [checkpoint_context(options, profile, cohort) for options, profile in operations]
    if contexts[0][2] != contexts[1][2]:
        raise ValueError("Cross-condition evaluation requires the two matched trial checkpoints")
    # Resolve both checkpoints before writing a partial matrix due to missing or corrupt run artifacts.
    for directory, record, _ in contexts:
        verified_progress(directory, record["run"], require_complete=True)
    paths = [path for options, profile in operations for path in evaluate(options, profile, cohort)]
    identities = {read_json(path)["test_identity_sha256"] for path in paths}
    if len(paths) != 4 or len(identities) != 1:
        raise ValueError("The four evaluation cells do not share identical test instance and source identities")
    return paths
