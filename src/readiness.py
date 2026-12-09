"""Fail closed before production GPU initialization or destination writes."""
from pathlib import Path
import json


def preflight(cfg):
    if not cfg.get("verified_inventory"):
        raise ValueError("Final inventory required")
    verified = json.loads(Path(cfg["verified_inventory"]).read_text(encoding="utf8"))
    for split, count in (("train", 544546), ("validation", 50000)):
        if cfg.get(split+"_expected_xml") != count or verified[split+"_xml_count"] != count:
            raise ValueError("Unexpected XML inventory")
    for key, size in (("train_archive", 147897477120), ("validation_archive", 6744924160),
                      ("train_xml", 20861852), ("validation_xml", 2221290)):
        path = Path(cfg[key])
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incomplete {key}")
    if verified["sha256"]["validation_archive"] != "c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0":
        raise ValueError("Noncanonical validation archive")
    return verified
