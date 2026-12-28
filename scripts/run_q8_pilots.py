"""Generate Q8 bounded-pilot compute quotes & budget proposals (never auto-launches unapproved pilots)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_SCRIPT_ROOT = Path(__file__).resolve().parents[1]
ROOT = _SCRIPT_ROOT if (_SCRIPT_ROOT / "configs" / "experiment_registry.json").is_file() else Path.cwd()
for _p in (str(_SCRIPT_ROOT / "src"), str(ROOT / "src")):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from experiments.budgets import build_q8_budget_proposal, calibrate_loss_min_delta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    prop = sub.add_parser("propose", help="Build 11-stage Q8 budget & bounded-pilot compute quote.")
    prop.add_argument("--calibration-report", type=Path, required=True)
    prop.add_argument("--known-train-count", type=int, default=412_580)
    prop.add_argument("--output", type=Path, required=True)

    delta = sub.add_parser("calibrate-loss-delta", help="Estimate loss-scale min_delta from pilot val losses JSON.")
    delta.add_argument("--losses-json", type=Path, required=True, help="JSON list of epoch/interval validation losses.")
    delta.add_argument("--noise-multiplier", type=float, default=1.5)
    delta.add_argument("--relative-floor", type=float, default=0.002)

    args = parser.parse_args(argv)
    if args.cmd == "propose":
        report = json.loads(args.calibration_report.read_text(encoding="utf-8"))
        out = build_q8_budget_proposal(report, known_train_count=args.known_train_count)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "output": str(args.output),
            "is_final_nvme_evidence": out["is_final_nvme_evidence"],
            "total_bounded_pilot_hours_all_11_stages": round(out["total_bounded_pilot_hours_all_11_stages"], 2),
            "total_max_budget_30_runs_upper_bound_hours": round(out["total_max_budget_30_runs_upper_bound_hours"], 2),
        }, indent=2))
        return 0

    losses = json.loads(args.losses_json.read_text(encoding="utf-8"))
    print(json.dumps(
        calibrate_loss_min_delta(losses, noise_multiplier=args.noise_multiplier, relative_floor=args.relative_floor),
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
