"""Fail closed before production GPU initialization or destination writes."""
from pathlib import Path
import json
from workspace import live_path


def preflight(cfg):
    if any(
        k in cfg and cfg[k] is not None
        for k in ("component_filtering_strategy", "preprocessing_version", "boundary_expansion_strategy")
    ):
        strategy = str(cfg.get("component_filtering_strategy", "C0"))
        pv = str(cfg.get("preprocessing_version", "1.3"))
        exp = str(cfg.get("boundary_expansion_strategy", "D_adapt"))
        sv = str(cfg.get("schema_version", "1.3.0")) if cfg.get("schema_version") is not None else "1.3.0"
        if (sv, pv, strategy, exp) != ("1.3.0", "1.3", "C0", "D_adapt"):
            raise ValueError(
                "Production preflight requires C0 + D_adapt (schema_version='1.3.0', preprocessing_version='1.3'), "
                f"got ({sv!r}, {pv!r}, {strategy!r}, {exp!r})"
            )
    if not cfg.get("verified_inventory"):
        raise ValueError("Final inventory required")
    verified = json.loads(live_path(cfg["verified_inventory"]).read_text(encoding="utf8"))
    for split, count in (("train", 544546), ("validation", 50000)):
        if cfg.get(split+"_expected_xml") != count or verified[split+"_xml_count"] != count:
            raise ValueError("Unexpected XML inventory")
    for key, size in (("train_archive", 147897477120), ("validation_archive", 6744924160),
                      ("train_xml", 20861852), ("validation_xml", 2221290)):
        path = live_path(cfg[key])
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incomplete {key}")
    if verified["sha256"]["validation_archive"] != "c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0":
        raise ValueError("Noncanonical validation archive")
    return verified
