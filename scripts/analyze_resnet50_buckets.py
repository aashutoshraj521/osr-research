"""Measure historical geometry or prepare approved ResNet-50 bucket and atlas assets."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments.atlas import build_atlases
from resnet50.buckets import fit_candidates, load_bank, select_candidate
from resnet50.data import fit_rows, read_geometry
from standard_vit.config import read_json
from standard_vit.evidence import validate_approval
from standard_vit.repro import write_json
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
    freeze = actions.add_parser("freeze")
    atlas = actions.add_parser("atlases")
    for action in (freeze, atlas):
        action.add_argument("--data", type=Path, required=True)
        action.add_argument("--receipt", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--approval", type=Path, required=True)
    freeze.add_argument("--approval-sha256", required=True)
    freeze.add_argument("--measurements", type=Path, required=True)
    atlas.add_argument("--bank", type=Path, required=True)
    atlas.add_argument("--bank-sha256", required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Use a new output path")
    if args.action == "explore":
        columns = ["source_image_id", "wnid", "split", "height", "width"]
        sources = read_table(args.sources, columns=columns).to_pylist()
        boxes = read_table(args.boxes, columns=columns).to_pylist()
        result = fit_candidates(sources, boxes, batch_size=args.batch_size)
        result["historical_selection"] = select_candidate(result, min_utilization=.98, minimum_gain=.0025)
        write_json(args.output, result)
        return

    cohort = load_cohort(args.data, paired_options=True)
    check_receipt(cohort, args.receipt)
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
    batch, accumulation = selection["batch_size"], selection["accumulation"]
    gain, utilization = selection["minimum_gain"], selection["minimum_utilization"]
    if (any(type(value) is not int or value < 1 for value in (batch, accumulation))
            or not 0 <= gain <= 1 or not 0 <= utilization <= 1):
        parser.error("Invalid approved batch size or selection thresholds")
    rows = [row for row in cohort.samples if row.partition == "known_train"]
    sources, objects = fit_rows(rows, read_geometry(cohort.manifest, rows))
    candidates = fit_candidates(sources, objects, batch_size=batch, accumulation=accumulation,
                                cohort=cohort, partition_approved=True)
    selected = select_candidate(candidates, min_utilization=utilization, minimum_gain=gain)
    write_json(args.measurements, candidates)
    write_json(args.output, {**selected["bank"], "selection": selection, "approval_sha256": args.approval_sha256})


if __name__ == "__main__":
    main()
