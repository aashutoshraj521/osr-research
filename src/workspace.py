"""Live Windows paths and filesystem-independent construction provenance."""

import os
from pathlib import Path
import stat

WORKSPACE = Path("C:/OSR-Training")
DATASET_ROOT = WORKSPACE / "v1.3-c0"


def provenance_path(value):
    """Compare recorded absolute paths without consulting the original volume."""
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid recorded path: {value}")
    return path


def live_path(value):
    """Reject foreign volumes before resolution, including Windows junctions."""
    path = Path(value)
    if os.name != "nt":
        return path.resolve()
    if path.drive and (path.drive.upper() != "C:" or not path.is_absolute()):
        raise ValueError(f"Expected a C: path: {path}")
    path = Path(os.path.abspath(path))
    if path.drive.upper() != "C:":
        raise ValueError(f"Expected a C: path: {path}")
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            break
        if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Refusing redirected path: {part}")
    return path.resolve()


def build_destination(config, *, writing=False):
    value = config.get("destination")
    if not value or not Path(value).is_absolute():
        raise ValueError("Set an explicit fresh absolute destination in the build YAML")
    root = live_path(value)
    if os.name == "nt":
        builds = WORKSPACE / "builds"
        if root == builds or not root.is_relative_to(builds):
            raise ValueError(f"Select a new build directory under {builds}")
    if writing and any((root / name).exists() for name in ("construction_complete.json", "relocation_receipt.json")):
        raise FileExistsError("Completed dataset protected. Select a fresh destination.")
    return root


def check_config_paths(config):
    for key in ("train_images", "validation_images", "train_xml", "validation_xml",
                "train_archive", "validation_archive", "validation_xml_archive", "devkit_archive",
                "verified_inventory", "inventory_dir", "download_root", "devkit", "repo", "weights", "schema_path",
                "smoke_images", "smoke_labels", "smoke_xml", "xml_staging_dir", "capacity_profile"):
        if config.get(key):
            live_path(config[key])
