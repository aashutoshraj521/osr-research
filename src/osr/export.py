"""Enrich native classifier exports with scoring provenance and optional COSTARR input."""

from importlib.metadata import version
import platform
import subprocess

import torch
from torch.nn.functional import normalize

from standard_vit.evidence import REPO, git_commit
from standard_vit.repro import json_digest
from .adapters import attach_parameters
from .artifacts import MODEL_FEATURES


def bind_export(metadata, model, parameters=None):
    contract = metadata["feature_contract"]
    model_id = contract["model_id"]
    width, native_normalization = MODEL_FEATURES[model_id]
    contract.update(
        code_revision=git_commit(),
        clean_checkout=not subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=normal"], text=True).strip(),
        software={"python": platform.python_version(), **{
            name: version(name) for name in ("torch", "torchvision", "timm", "pyarrow", "numpy")
        }},
        feature_transform_sha256=json_digest({
            "model_id": model_id, "normalization": contract["normalization"],
            "feature_dimension": width, "recipe_sha256": contract["recipe_sha256"],
            "representation": metadata.get("feature_representation", "pooled"),
        }),
    )
    if model_id == "siglip2_base_patch16_224":
        from siglip2.evaluate import CONCEPT_SCORES

        contract["concept_scores"] = list(CONCEPT_SCORES)
        contract["mcm_temperature"] = metadata["recipe"]["evaluation"]["mcm_temperature"]
    if metadata.get("teacher_sha256"):
        contract["teacher_sha256"] = metadata["teacher_sha256"]
    if metadata.get("text"):
        text = metadata["text"]
        contract["text_cache_sha256"] = json_digest(text)
    if parameters is not None:
        if not contract["raw_logits_available"] or contract["normalization"] != native_normalization:
            raise ValueError("COSTARR export requires a trained classifier with native pooled features")
        attach_parameters(model, contract, parameters, text=metadata.get("text"))


def classifier_input(metadata, features):
    contract = metadata["feature_contract"]
    if "classifier_parameters_sha256" not in contract:
        return None
    if contract["model_id"] == "siglip2_base_patch16_224":
        with torch.autocast(features.device.type, enabled=False):
            return normalize(features.float(), dim=-1)
    return features
