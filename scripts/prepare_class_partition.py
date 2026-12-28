"""Generate, compare, or validate versioned ImageNet-1K known/unknown class partitions."""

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

from experiments.partition import (
    STRATEGIES,
    WordNetTaxonomy,
    generate_partition_manifest,
    load_class_distribution,
    validate_partition_manifest,
)
from standard_vit.repro import write_json


def _candidate_specs() -> list[dict[str, int | str]]:
    return [
        {"name": "cand_800k_0uv_200u", "known": 800, "uval": 0, "utest": 200},
        {"name": "cand_700k_100uv_200u", "known": 700, "uval": 100, "utest": 200},
        {"name": "cand_600k_100uv_300u", "known": 600, "uval": 100, "utest": 300},
        {"name": "cand_500k_100uv_400u", "known": 500, "uval": 100, "utest": 400},
        {"name": "cand_800k_50uv_150u", "known": 800, "uval": 50, "utest": 150},
    ]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("recommend", help="Compare candidate ImageNet-1K splits using meta.mat taxonomy")
    rec.add_argument("--meta-mat", type=Path, default=Path("C:/OSR-Training/acquisition/devkit/data/meta.mat"))
    rec.add_argument("--class-distribution", type=Path, default=Path("C:/OSR-Training/acquisition/inventory/class_distribution.csv"))
    rec.add_argument("--strategy", choices=STRATEGIES, default="branch_balanced_random")
    rec.add_argument("--difficulty-tiers", type=int, choices=(2, 3), default=2)
    rec.add_argument("--output", type=Path)

    gen = sub.add_parser("generate", help="Write one PROPOSED (unapproved) ClassSplit-compatible manifest")
    gen.add_argument("--meta-mat", type=Path, default=Path("C:/OSR-Training/acquisition/devkit/data/meta.mat"))
    gen.add_argument("--class-distribution", type=Path)
    gen.add_argument("--name", required=True)
    gen.add_argument("--known", type=int, required=True)
    gen.add_argument("--unknown-val", type=int, default=0)
    gen.add_argument("--unknown-test", type=int, required=True)
    gen.add_argument("--strategy", choices=STRATEGIES, default="branch_balanced_random")
    gen.add_argument("--difficulty-tiers", type=int, choices=(2, 3), default=2)
    gen.add_argument("--output", type=Path, required=True)

    val = sub.add_parser("validate", help="Validate a partition manifest and optional approval gate")
    val.add_argument("--manifest", type=Path, required=True)
    val.add_argument("--meta-mat", type=Path)
    val.add_argument("--require-approved", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "validate":
        canonical = WordNetTaxonomy.from_meta_mat(args.meta_mat).leaves if args.meta_mat else None
        result = validate_partition_manifest(
            args.manifest,
            require_approved=args.require_approved,
            canonical_wnids=canonical,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    taxonomy = WordNetTaxonomy.from_meta_mat(args.meta_mat)
    dist = load_class_distribution(args.class_distribution) if (
        args.class_distribution and args.class_distribution.is_file()
    ) else None

    if args.command == "generate":
        if args.output.exists():
            parser.error("Use a new output path for the proposed partition manifest")
        manifest = generate_partition_manifest(
            taxonomy,
            known_count=args.known,
            unknown_val_count=args.unknown_val,
            unknown_test_count=args.unknown_test,
            strategy=args.strategy,
            difficulty_tiers=args.difficulty_tiers,
            partition_name=args.name,
            class_distribution=dist,
        )
        write_json(args.output, manifest)
        print(json.dumps({"output": str(args.output), "status": manifest["status"],
                          "class_lists_sha256": manifest["class_lists_sha256"],
                          "summary": manifest["summary"]}, indent=2, allow_nan=False))
        return

    rows = []
    for spec in _candidate_specs():
        manifest = generate_partition_manifest(
            taxonomy,
            known_count=int(spec["known"]),
            unknown_val_count=int(spec["uval"]),
            unknown_test_count=int(spec["utest"]),
            strategy=args.strategy,
            difficulty_tiers=args.difficulty_tiers,
            partition_name=str(spec["name"]),
            class_distribution=dist,
        )
        rows.append({
            "name": spec["name"],
            "strategy": args.strategy,
            "difficulty_tiers": args.difficulty_tiers,
            "class_lists_sha256": manifest["class_lists_sha256"],
            "derived_seed": manifest["derived_seed"],
            "summary": manifest["summary"],
        })
    report = {
        "schema": 1,
        "status": "PROPOSED_COMPARISON_NOT_APPROVED",
        "meta_mat_leaves": len(taxonomy.leaves),
        "meta_mat_total_synsets": len(taxonomy.nodes),
        "candidates": rows,
    }
    if args.output:
        if args.output.exists():
            parser.error("Use a new output path")
        write_json(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
