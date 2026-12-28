"""Construct a source-disjoint, duplicate-safe matched cohort CSV and audit report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) in sys.path:
    sys.path.remove(str(SRC))
sys.path.insert(0, str(SRC))

from experiments.cohort import (
    DEFAULT_EXPOSURE_POLICY,
    KNOWN_VAL_POLICIES,
    build_matched_cohort,
    write_cohort_outputs,
)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bbox-root", type=Path, required=True)
    parser.add_argument("--foreground-root", type=Path, required=True)
    parser.add_argument("--class-split", type=Path, required=True)
    parser.add_argument("--cohort-version", default="cohort_v1")
    parser.add_argument("--exposure-policy", default=DEFAULT_EXPOSURE_POLICY)
    parser.add_argument("--known-eval-source-policy", choices=KNOWN_VAL_POLICIES, default="split_official_val")
    parser.add_argument("--known-val-fraction", type=float, default=0.5)
    parser.add_argument("--known-train-val-fraction", type=float, default=0.05)
    parser.add_argument("--known-train-test-fraction", type=float, default=0.05)
    parser.add_argument("--output-cohort", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    parser.add_argument("--confirmed-near-duplicates", type=Path, default=None,
                        help="Optional versioned exclusion JSON for confirmed cross-boundary near-duplicates.")
    parser.add_argument("--verified-xml-exposure", type=Path, default=None,
                        help="Optional cryptographically verified known_train XML exposure evidence JSON.")
    parser.add_argument("--train-xml-archive", type=Path, default=None,
                        help="Path to ILSVRC2012_bbox_train_v2.tar.gz to verify --verified-xml-exposure.")
    parser.add_argument("--allow-proposed-split", action="store_true",
                        help="Permit unapproved proposed splits strictly for dry-run fixture inspection.")
    args = parser.parse_args(argv)

    assignments, report = build_matched_cohort(
        bbox_root=args.bbox_root,
        foreground_root=args.foreground_root,
        class_split_path=args.class_split,
        cohort_version=args.cohort_version,
        exposure_policy=args.exposure_policy,
        known_eval_source_policy=args.known_eval_source_policy,
        known_val_fraction=args.known_val_fraction,
        known_train_val_fraction=args.known_train_val_fraction,
        known_train_test_fraction=args.known_train_test_fraction,
        require_approved_split=not args.allow_proposed_split,
        confirmed_near_duplicates_path=args.confirmed_near_duplicates,
        verified_xml_exposure_path=args.verified_xml_exposure,
        train_xml_archive_path=args.train_xml_archive,
    )
    write_cohort_outputs(
        assignments,
        report,
        cohort_csv_path=args.output_cohort,
        report_json_path=args.output_report,
    )
    print(json.dumps({
        "cohort_csv": str(args.output_cohort),
        "report_json": str(args.output_report),
        "totals": report["totals"],
        "class_coverage": report["class_coverage"],
        "cohort_assignments_sha256": report["cohort_assignments_sha256"],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
