"""Publish or verify explicit NVMe dataset relocation receipts (BUG-018 software gate).

Does NOT move any files. Run ``publish`` only AFTER production extraction completes,
strengthened verification passes, and the verified copy has been staged separately.
"""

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

import yaml

from workspace import live_path
from completion import FG, REPRO, digest_file
from experiments.relocation import publish_relocation_receipt, validate_relocation_evidence


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    pub = sub.add_parser("publish", help="Verify completed copy and publish relocation_receipt.json")
    pub.add_argument("--original-root", type=Path, required=True)
    pub.add_argument("--destination-root", type=Path, required=True)
    pub.add_argument("--production-config", type=Path, required=True)
    pub.add_argument("--output", type=Path, required=True)
    pub.add_argument("--migration-log", type=Path)
    pub.add_argument("--no-deep", action="store_true", help="Skip full per-file re-hash (not recommended for migration)")

    ver = sub.add_parser("verify", help="Validate an existing relocation receipt against destination roots")
    ver.add_argument("--relocation", type=Path, required=True)
    ver.add_argument("--relocation-sha256", required=True)
    ver.add_argument("--production-config", type=Path, required=True)
    ver.add_argument("--destination-root", type=Path, required=True)
    ver.add_argument("--deep", action="store_true")

    args = parser.parse_args(argv)
    if args.action == "publish":
        payload = publish_relocation_receipt(
            original_root=args.original_root,
            destination_root=args.destination_root,
            production_config_path=args.production_config,
            output_path=args.output,
            migration_log_path=args.migration_log,
            deep=not args.no_deep,
        )
        print(json.dumps({"receipt": str(args.output), "sha256": digest_file(args.output), "payload": payload}, indent=2))
        return

    production = yaml.safe_load(live_path(args.production_config).read_text(encoding="utf-8-sig"))
    dest = live_path(args.destination_root)
    repro = json.loads((dest / REPRO).read_text(encoding="utf-8-sig"))
    result = validate_relocation_evidence(
        args.relocation,
        trusted_sha256=args.relocation_sha256,
        production_config_path=args.production_config,
        production=production,
        bbox_root=dest / "ImageNet-BBox",
        foreground_root=dest / FG,
        repro_manifest=repro,
        integrity_report_path=dest / FG / "reports" / "DATASET_INTEGRITY_REPORT.md",
        deep=args.deep,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, OSError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        raise SystemExit(2)
