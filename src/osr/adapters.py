"""The only OSR bridge to the six recognition classifier implementations."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from standard_vit.repro import digest, exclusive_writer, json_digest
from .serialization import read_package, write_package


def classifier_parameters(model, model_id):
    if model_id == "siglip2_base_patch16_224":
        weight = model.logit_scale.detach().float().exp() * model.text_embeddings.detach().float()
        bias = model.logit_bias.detach().float().expand(weight.shape[0])
    else:
        if model_id in {"vit_base_patch16_224", "dinov3_vitb16"}:
            layer = model.head
        elif model_id == "hiera_base_224":
            layer = model.backbone.head.fc
        elif model_id == "convnextv2_base":
            layer = model.head.fc
        elif model_id == "resnet50":
            layer = model.backbone.fc
        else:
            raise ValueError(f"Unsupported classifier adapter: {model_id}")
        if not isinstance(layer, nn.Linear):
            raise ValueError(f"Expected a linear logit layer for {model_id}")
        weight = layer.weight.detach()
        bias = layer.bias.detach() if layer.bias is not None else weight.new_zeros(len(weight))
    return {"weight": weight.double().cpu().numpy(), "bias": bias.double().cpu().numpy()}


def attach_parameters(model, contract, path, *, text=None):
    """Publish and reuse a single numerical package across all export views."""
    if path is None:
        return
    arrays = classifier_parameters(model, contract["model_id"])
    identity = {
        key: contract[key] for key in ("model_id", "checkpoint_sha256", "class_to_index", "recipe_sha256")
    }
    if text is not None:
        identity["text"] = text
    if identity["model_id"] == "siglip2_base_patch16_224" and not text:
        raise ValueError("SigLIP 2 requires exact text cache provenance")
    path = Path(path)
    with exclusive_writer(path.with_suffix(path.suffix + ".lock")):
        if path.exists():
            metadata, previous = read_package(path)
            if metadata != identity or previous.keys() != arrays.keys() or any(
                not np.array_equal(previous[key], value) for key, value in arrays.items()
            ):
                raise ValueError("Classifier parameter sidecar already belongs to another classifier")
        else:
            write_package(path, identity, arrays)
        contract["classifier_parameters_sha256"] = digest(path)


def effective_parameters(path, artifact):
    if path is None or not artifact.parameter_sha or digest(path) != artifact.parameter_sha:
        raise ValueError("COSTARR requires the checksummed classifier parameter sidecar from feature export")
    metadata, arrays = read_package(path)
    if arrays.keys() != {"weight", "bias"} or any(
        metadata.get(key) != artifact.identity[key]
        for key in ("model_id", "checkpoint_sha256", "class_to_index", "recipe_sha256")
    ):
        raise ValueError("Classifier parameters belong to another model or class mapping")
    if metadata["model_id"] == "siglip2_base_patch16_224" and (
            not metadata.get("text") or json_digest(metadata["text"]) != artifact.identity.get("text_cache_sha256")):
        raise ValueError("SigLIP 2 sidecar text cache provenance differs from the feature exports")
    shape = (len(artifact.classes), artifact.width("classifier_input"))
    if arrays["weight"].shape != shape or arrays["bias"].shape != (shape[0],):
        raise ValueError("Classifier parameter dimensions do not match feature space")
    return arrays


def check_logits(features, logits, arrays, *, atol, rtol):
    reconstructed = features @ arrays["weight"].T + arrays["bias"]
    if not np.isfinite(reconstructed).all() or not np.allclose(reconstructed, logits, atol=atol, rtol=rtol):
        error = float(np.max(np.abs(reconstructed - logits)))
        raise ValueError(f"Classifier logit reconstruction exceeded tolerance (maximum error {error:g})")
    return float(np.max(np.abs(reconstructed - logits)))
