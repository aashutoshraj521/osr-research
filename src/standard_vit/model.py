"""Standard timm architecture and verbatim paired initialization."""

import hashlib
from pathlib import Path
import re

import torch
import timm

from .config import HIERA_MODEL, VIT_MODEL
from .repro import atomic_write, digest, exclusive_writer, seed


MODEL = VIT_MODEL
FALLBACK = "vit_base_patch16_224.augreg_in1k"
FALLBACK_SHA256 = "678a1ce471be7da9822fe2508497a5bcf6da4c6802053151b232ba88a42c21a2"


def build_model(num_classes, *, drop_path_rate=0.0, gradient_checkpointing=False, model_id=MODEL):
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("The approved split must contain at least two known classes")
    if model_id == HIERA_MODEL:
        from models import build_hiera_base_224

        if drop_path_rate or gradient_checkpointing:
            raise ValueError("Require standard Hiera-Base backbone settings")
        return build_hiera_base_224(num_classes)
    if model_id != MODEL:
        raise ValueError(f"Unsupported supervised study model: {model_id}")
    model = timm.create_model(MODEL, pretrained=False, num_classes=num_classes,
                              drop_path_rate=drop_path_rate)
    model.requires_grad_(True)
    model.set_grad_checkpointing(gradient_checkpointing)
    return model


def cls_features(model, images):
    tokens = model.forward_features(images)
    return model.forward_head(tokens, pre_logits=True)


def parameter_counts(model):
    trainable = sum(value.numel() for value in model.parameters() if value.requires_grad)
    total = sum(value.numel() for value in model.parameters())
    return {"total": total, "trainable": trainable, "frozen": total - trainable,
            "position": model.pos_embed.numel(), "head": sum(p.numel() for p in model.head.parameters())}


def load_pretrained_backbone(model, artifact, sha256):
    from safetensors.torch import load

    path = Path(artifact)
    if path.suffix != ".safetensors" or not re.fullmatch(r"[a-f0-9]{64}", sha256 or ""):
        raise ValueError("Fallback requires a local safetensors file and pinned SHA-256")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError("Fallback checkpoint digest mismatch")
    supplied = load(payload)
    expected = model.state_dict()
    head = {"head.weight", "head.bias"}
    if set(supplied) != set(expected):
        raise ValueError("Fallback state keys differ from the standard model")
    for name, value in supplied.items():
        expected_shape = (1000, *expected[name].shape[1:]) if name in head else expected[name].shape
        if value.shape != expected_shape or value.dtype != expected[name].dtype:
            raise ValueError(f"Fallback tensor mismatch: {name}")
    model.load_state_dict({**supplied, **{name: expected[name] for name in head}}, strict=True)


def initial_model(known, trial, *, strategy="scratch", artifact=None, artifact_sha256=None,
                  drop_path_rate=0.0, gradient_checkpointing=False, model_id=MODEL):
    if strategy not in {"scratch", FALLBACK}:
        raise ValueError("Unknown initialization strategy")
    if model_id != MODEL and strategy != "scratch":
        raise ValueError("Hiera supports scratch initialization only")
    if strategy == "scratch" and (artifact is not None or artifact_sha256 is not None):
        raise ValueError("Scratch initialization accepts no pretrained artifact")
    if strategy == FALLBACK and (artifact is None or artifact_sha256 is None):
        raise ValueError("Fallback requires the approved local artifact")
    if strategy == FALLBACK and artifact_sha256 != FALLBACK_SHA256:
        raise ValueError("Fallback does not identify the pinned ImageNet-1K artifact")
    value = initialization_seed(model_id, strategy, trial)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(value)
        model = build_model(len(known), drop_path_rate=drop_path_rate,
                            gradient_checkpointing=gradient_checkpointing, model_id=model_id)
    if strategy == FALLBACK:
        load_pretrained_backbone(model, artifact, artifact_sha256)
    return model, value


def initialization_seed(model_id, strategy, trial):
    operation = "vit_initialization" if model_id == MODEL else "hiera_initialization"
    return seed(operation, run=f"{strategy}:trial-{trial}", stream="weights")


def tensor_digest(model):
    checksum = hashlib.sha256()
    for name, value in model.state_dict().items():
        checksum.update(name.encode("utf-8"))
        checksum.update(memoryview(value.detach().cpu().contiguous().numpy()).cast("B"))
    return checksum.hexdigest()


def create_initial(path, known, trial, **options):
    path = Path(path)
    with exclusive_writer(path.with_suffix(path.suffix + ".lock")):
        if path.exists():
            raise FileExistsError(f"Initial state already exists: {path}")
        model, value = initial_model(known, trial, **options)
        provenance = {
            "model": options.get("model_id", MODEL), "timm": timm.__version__, "torch": str(torch.__version__),
            "strategy": options.get("strategy", "scratch"), "pretrained_sha256": options.get("artifact_sha256"),
            "known": list(known), "trial": trial, "seed": value, "tensor_sha256": tensor_digest(model),
        }
        atomic_write(path, lambda stream: torch.save({"provenance": provenance,
                                                      "model": model.state_dict()}, stream))
        return provenance, digest(path)


def restore_initial(model, path, sha256, known, trial, strategy, *, verify_scratch=False, model_id=MODEL):
    if not re.fullmatch(r"[a-f0-9]{64}", sha256 or ""):
        raise ValueError("The paired initial state requires its SHA-256")
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("Paired initial state SHA-256 mismatch")
        stream.seek(0)
        state = torch.load(stream, weights_only=True, map_location="cpu")
    expected = {"model": model_id, "strategy": strategy, "known": list(known), "trial": trial,
                "timm": timm.__version__, "torch": str(torch.__version__),
                "seed": initialization_seed(model_id, strategy, trial),
                "pretrained_sha256": FALLBACK_SHA256 if strategy == FALLBACK else None}
    if any(state["provenance"][k] != v for k, v in expected.items()):
        raise ValueError("Initial state provenance differs from this paired trial")
    model.load_state_dict(state["model"], strict=True)
    tensors = tensor_digest(model)
    if state["provenance"].get("tensor_sha256", tensors) != tensors:
        raise ValueError("Initial state tensor SHA-256 mismatch")
    if verify_scratch and strategy == "scratch":
        reference, _ = initial_model(known, trial, model_id=model_id)
        if tensor_digest(reference) != tensors:
            raise ValueError("Initial tensors differ from the canonical scratch seed")
    return {**state["provenance"], "tensor_sha256": tensors}
