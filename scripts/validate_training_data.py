"""Validate canonical paired data and write a receipt for production approval."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from standard_vit.production import validate_inputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        parser.error("Specify a new receipt path")
    print(json.dumps(validate_inputs(args.data, args.receipt), indent=2, allow_nan=False))
