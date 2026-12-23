"""Measure historical geometry or prepare approved ResNet-50 bucket and atlas assets."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments.atlas import Atlas, build_atlases
from experiments.noise import load_canonical_wnids
from resnet50.buckets import fit_candidates, load_bank, select_candidate
from resnet50.data import fit_rows, read_geometry
from resnet50.schedule import validate_batch_schedule
from standard_vit.config import read_json
from standard_vit.evidence import validate_approval
from standard_vit.repro import digest, json_digest, write_json
from standard_vit.study import check_receipt, load_cohort
from pyarrow.parquet import read_table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    explore = actions.add_parser("explore")
    explore.add_argument("--sources", type=Path, required=True)
    explore.add_argument("--boxes", type=Path, required=True)
    explore.add_argument("--output", type=Path, required=True)
    explore.add_argument("--batch-size", type=int, default=32)
    explore.add_argument("--batch-schedule-config", type=Path,
                         help="Optional ResNet-50 recipe JSON containing batch_schedule to inspect adaptive update plans.")
    freeze = actions.add_parser("freeze")
    atlas = actions.add_parser("atlases")
    verify_atlas = actions.add_parser("verify-atlas")
    for action in (freeze, atlas, verify_atlas):
        action.add_argument("--data", type=Path, required=True)
        action.add_argument("--receipt", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--approval", type=Path, required=True)
    freeze.add_argument("--approval-sha256", required=True)
    freeze.add_argument("--measurements", type=Path, required=True)
    atlas.add_argument("--bank", type=Path, required=True)
    atlas.add_argument("--bank-sha256", required=True)
    verify_atlas.add_argument("--bank", type=Path, required=True)
    verify_atlas.add_argument("--bank-sha256", required=True)
    verify_atlas.add_argument("--atlas", type=Path, required=True)
    verify_atlas.add_argument("--atlas-sha256", required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Use a new output path")
    if args.action == "explore":
        columns = ["source_image_id", "wnid", "split", "height", "width"]
        sources = read_table(args.sources, columns=columns).to_pylist()
        boxes = read_table(args.boxes, columns=columns).to_pylist()
        batch_schedule = None
        accumulation = 8
        if args.batch_schedule_config is not None:
            cfg = read_json(args.batch_schedule_config)
            batch_schedule = cfg.get("batch_schedule")
            accumulation = cfg.get("runtime", {}).get("accumulation", 8)
        result = fit_candidates(sources, boxes, batch_size=args.batch_size,
                                accumulation=accumulation, batch_schedule=batch_schedule)
        result["historical_selection"] = select_candidate(result, min_utilization=.98, minimum_gain=.0025)
        write_json(args.output, result)
        return

    cohort = load_cohort(args.data, paired_options=True)
    check_receipt(cohort, args.receipt)
    if args.action == "verify-atlas":
        if digest(args.atlas) != args.atlas_sha256:
            parser.error("Noise atlas manifest SHA-256 differs from expected digest")
        bank = load_bank(args.bank, args.bank_sha256, cohort.identity)
        wnids = load_canonical_wnids(cohort.foreground_root / "annotations/class_mapping.json")
        loaded = Atlas(args.atlas, args.bank, bank, cohort.classes.classes, wnids)
        loaded.verify_all()
        write_json(args.output, {
            "verified": True,
            "atlas_manifest": str(args.atlas),
            "atlas_manifest_sha256": args.atlas_sha256,
            "bucket_bank_sha256": args.bank_sha256,
            "shape": list(loaded.shape),
            "canonical_class_count": len(loaded.records),
            "active_known_count": len(loaded.active_known_wnids),
            "master_seed": loaded.generator.config.master_seed,
            "crop_rule": loaded.generator.config.crop_rule,
            "distribution": loaded.generator.config.distribution,
            "channel_policy": loaded.generator.config.channel_policy,
            "noise_version": loaded.generator.config.noise_version,
        })
        return
    if args.action == "atlases":
        bank = load_bank(args.bank, args.bank_sha256, cohort.identity)
        build_atlases(args.output, args.bank, bank, cohort.foreground_root / "annotations/class_mapping.json",
                      cohort.classes.classes)
        return
    if args.measurements == args.output or args.measurements.exists():
        parser.error("Use a second new path for measurements")
    approval = read_json(args.approval)
    validate_approval(args.approval, args.approval_sha256,
                      {"schema": 1, "operation": "resnet50_dynamic_bucket_fit",
                       "dataset": cohort.identity, "partition_approved": True})
    selection = approval["selection"]
    batch = selection["batch_size"]
    gain, utilization = selection["minimum_gain"], selection["minimum_utilization"]
    if (type(batch) is not int or batch < 1
            or not 0 <= gain <= 1 or not 0 <= utilization <= 1):
        parser.error("Invalid approved batch size or selection thresholds")
    if "batch_schedule" in selection:
        batch_schedule = selection["batch_schedule"]
        if (not isinstance(batch_schedule, dict)
                or not isinstance(batch_schedule.get("phases"), list)
                or not batch_schedule["phases"]
                or not isinstance(batch_schedule["phases"][-1], dict)
                or "end_epoch" not in batch_schedule["phases"][-1]):
            parser.error("Invalid approved batch_schedule")
        accumulation = (selection["accumulation"] if "accumulation" in selection
                        else batch_schedule["phases"][0].get("accumulation"))
        if type(accumulation) is not int or accumulation < 1:
            parser.error("Invalid approved accumulation factor")
        validate_batch_schedule(
            batch_schedule,
            epochs=batch_schedule["phases"][-1]["end_epoch"],
            micro_batch_size=batch,
            accumulation=accumulation,
        )
    else:
        batch_schedule = None
        accumulation = selection["accumulation"]
        if type(accumulation) is not int or accumulation < 1:
            parser.error("Invalid approved batch size or selection thresholds")
    rows = [row for row in cohort.samples if row.partition == "known_train"]
    sources, objects = fit_rows(rows, read_geometry(cohort.manifest, rows))
    candidates = fit_candidates(sources, objects, batch_size=batch, accumulation=accumulation,
                                batch_schedule=batch_schedule, cohort=cohort, partition_approved=True)
    selected = select_candidate(candidates, min_utilization=utilization, minimum_gain=gain)
    write_json(args.measurements, candidates)
    frozen = {**selected["bank"], "selection": selection, "approval_sha256": args.approval_sha256}
    if batch_schedule is not None:
        frozen["training_budget_version"] = batch_schedule["policy"]
        frozen["batch_schedule_sha256"] = json_digest(batch_schedule)
    write_json(args.output, frozen)


if __name__ == "__main__":
    main()
