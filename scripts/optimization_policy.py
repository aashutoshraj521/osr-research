"""Inspect and validate unified optimization policies and guarded pilot plans."""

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

from convnextv2.config import load_config as load_convnextv2_config
from dinov3.config import load_config as load_dinov3_config
from dinov3.trainer import reference_lr_scaling_info
from hiera_mae.config import validate_recipe as validate_hiera_mae_recipe
from optimization import (
    PILOT_OPTIMIZATION_RECIPES,
    build_pilot_lr_sweep,
    build_pilot_matrix,
    export_policy_table,
    validate_pilot_plan,
)
from resnet50.config import load_config as load_resnet50_config
from siglip2.config import load_config as load_siglip2_config
from standard_vit.config import HIERA_MODEL, VIT_MODEL, recipe as validate_vit_recipe
from vit_supcon.config import validate_recipe as validate_vit_supcon_recipe


def validate_all_configs() -> dict:
    vit_sup = validate_vit_recipe(ROOT / "configs/recipes/standard_vit_pilot.json", model_id=VIT_MODEL)
    hiera_sup = validate_vit_recipe(ROOT / "configs/recipes/hiera_supervised_pilot.json", model_id=HIERA_MODEL)
    vit_sc = validate_vit_supcon_recipe(ROOT / "configs/recipes/vit_supcon_pilot.json")
    hiera_m = validate_hiera_mae_recipe(ROOT / "configs/recipes/hiera_mae_pilot.json")
    cnx = load_convnextv2_config(ROOT / "configs/recipes/convnextv2_pilot.json")
    dino = load_dinov3_config(ROOT / "configs/dinov3.json")
    siglip = load_siglip2_config(ROOT / "configs/siglip2.json")
    rn_fixed = load_resnet50_config(ROOT / "configs/resnet50.json")
    rn_adapt = load_resnet50_config(ROOT / "configs/resnet50_adaptive.json")
    table = json.loads((ROOT / "configs/optimization_policies.json").read_text(encoding="utf-8"))
    if table != export_policy_table():
        raise ValueError("configs/optimization_policies.json is out of sync with src/optimization/recipes.py")
    return {
        "valid": True,
        "recipe_count": len(PILOT_OPTIMIZATION_RECIPES),
        "vit_supervised_lr": vit_sup["lr"],
        "vit_supcon_stage1_lr": vit_sc["stage1"]["lr"],
        "vit_supcon_stage2_lr": vit_sc["stage2"]["lr"],
        "hiera_supervised_lr": hiera_sup["lr"],
        "hiera_mae_stage1_lr": hiera_m["stage1"]["lr"],
        "hiera_mae_stage2_lr": hiera_m["stage2"]["lr"],
        "dinov3_scaling": reference_lr_scaling_info(dino),
        "convnextv2_pretrain_lr": cnx["pretrain"]["lr"],
        "convnextv2_finetune_lr": cnx["finetune"]["lr"],
        "siglip2_lr": siglip["training"]["lr"],
        "resnet50_fixed_ref_lr": rn_fixed["training"]["reference_lr"],
        "resnet50_adaptive_policy": rn_adapt["batch_schedule"]["policy"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("summary")
    sub.add_parser("validate-recipes")
    sweep = sub.add_parser("sweep-grid")
    sweep.add_argument("--stage", choices=sorted(PILOT_OPTIMIZATION_RECIPES), required=True)
    plan = sub.add_parser("pilot-plan")
    plan.add_argument("--stage", choices=sorted(PILOT_OPTIMIZATION_RECIPES), required=True)
    plan.add_argument("--exposures", type=int, default=None)
    val_plan = sub.add_parser("validate-pilot")
    val_plan.add_argument("--plan", type=Path, required=True)
    val_plan.add_argument("--dataset-verified", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "summary":
        out = export_policy_table()
    elif args.command == "validate-recipes":
        out = validate_all_configs()
    elif args.command == "sweep-grid":
        out = build_pilot_lr_sweep(args.stage)
    elif args.command == "pilot-plan":
        out = build_pilot_matrix(args.stage, sample_exposure_budget=args.exposures)
    else:
        data = json.loads(args.plan.read_text(encoding="utf-8"))
        out = validate_pilot_plan(data, dataset_extraction_verified=args.dataset_verified)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
