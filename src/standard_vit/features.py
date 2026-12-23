"""Shared classifier feature provenance and readers for semantic analysis."""

import json
from pathlib import Path
import re

import torch

from .repro import json_digest


ROW_FIELDS = ("instance_id", "source_image_id", "source_split", "wnid", "partition", "condition", "difficulty", "label")


def feature_contract(metadata, *, model_id, normalization, logits=True, pretrained_reference=False,
                     reference_condition=None):
    """Describe the vectors without transforming the architecture's native representation."""
    return {
        "schema": 1, "model_id": model_id, "checkpoint_sha256": metadata["checkpoint_sha256"],
        "experiment": metadata["profile"], "stage": metadata.get("stage", "classifier"),
        "seed_identity": metadata.get("seed_run") or metadata["recipe"].get("seed"),
        "training_condition": None if pretrained_reference else metadata["condition"],
        "reference_condition": reference_condition or metadata["condition"], "normalization": normalization,
        "dataset_sha256": json_digest(metadata["data"]), "recipe_sha256": metadata["config_sha256"],
        "class_to_index": metadata["class_to_index"], "raw_logits_available": logits,
    }


def read_features(path, *, group):
    """Read a verified-format classifier export. Tensor artifacts can contain two groups."""
    path = Path(path)
    if path.suffix == ".parquet":
        from pyarrow.parquet import read_table

        table = read_table(path)
        metadata = json.loads((table.schema.metadata or {}).get(b"osr", b"{}"))
        if metadata.get("diagnostic_images_sha256"):
            raise ValueError("Semantic comparison requires the canonical unperturbed views")
        contract = metadata.get("feature_contract")
        if not contract or not contract.get("raw_logits_available") or "logits" not in table.column_names:
            raise ValueError("Re-export classifier features with the current feature contract and raw logits")
        rows = table.select(ROW_FIELDS).to_pylist()
        vectors = table["features"].combine_chunks()
        if vectors.null_count or vectors.values.null_count:
            raise ValueError("Feature vectors contain missing values")
        values = torch.from_numpy(vectors.values.to_numpy(zero_copy_only=False).copy()).reshape(
            len(rows), vectors.type.list_size)
        if table.schema.field("logits").type.list_size != len(contract["class_to_index"]):
            raise ValueError("Logit width disagrees with the fitted known-class mapping")
    elif path.suffix == ".pt":
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        contract = artifact.get("feature_contract")
        selected = artifact[group]
        rows = selected["rows"]
        values = selected.get("features", selected.get("cls"))
        if (not contract or not contract.get("raw_logits_available") or "logits" not in selected
                or selected["logits"].shape != (len(rows), len(contract["class_to_index"]))
                or not selected["logits"].isfinite().all()
                or selected["checkpoint_sha256"] != contract["checkpoint_sha256"]):
            raise ValueError("Re-export classifier features with the current feature contract and raw logits")
    else:
        raise ValueError("Expected a classifier .parquet or .pt feature export")
    if (contract.get("schema") != 1 or not re.fullmatch(r"[a-f0-9]{64}", contract["checkpoint_sha256"])
            or values.ndim != 2 or not len(rows) or len(values) != len(rows) or not values.isfinite().all()
            or values.shape[1] == 0 or (values.norm(dim=1) == 0).any()
            or len({row["instance_id"] for row in rows}) != len(rows)):
        raise ValueError("Expected one finite nonzero pooled vector per unique instance and a checkpoint SHA-256")
    classes = contract["class_to_index"]
    if set(classes.values()) != set(range(len(classes))) or any(
        row["label"] != classes.get(row["wnid"], -1) for row in rows
    ):
        raise ValueError("Feature WNIDs and labels disagree with the known-class mapping")
    return contract, {
        "cls": values.float(), "rows": [{**row, "known": row["label"] >= 0} for row in rows],
        "checkpoint_sha256": contract["checkpoint_sha256"], "feature_dimension": values.shape[1],
    }
