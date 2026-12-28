"""ViT-B/16 Stage 1 SupCon encoder + projection head and Stage 2 frozen linear probe."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

import timm
import torch
from torch import nn
from torch.nn import functional as F

from models.pos_embed import deterministic_resample_abs_pos_embed
from standard_vit.config import VIT_MODEL
from standard_vit.model import build_model as build_standard_vit_model
from standard_vit.repro import atomic_write, digest, exclusive_writer, seed


CLS_EMBED_DIM = 768
DEFAULT_PROJECTION_HIDDEN_DIM = 768
DEFAULT_PROJECTION_DIM = 128


class ViTSupConProjectionHead(nn.Module):
    """Two-layer MLP projection head: 768 -> Linear(768) -> ReLU -> Linear(128) -> L2 norm."""

    def __init__(
        self,
        in_dim: int = CLS_EMBED_DIM,
        hidden_dim: int = DEFAULT_PROJECTION_HIDDEN_DIM,
        out_dim: int = DEFAULT_PROJECTION_DIM,
        *,
        norm_eps: float = 1e-12,
    ):
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (in_dim, hidden_dim, out_dim)):
            raise ValueError("Projection head dimensions must be positive integers")
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.norm_eps = float(norm_eps)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.ReLU(inplace=False)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.in_dim:
            raise ValueError(
                f"Expected [B, {self.in_dim}] CLS representations, got shape {tuple(features.shape)}"
            )
        hidden = self.act(self.fc1(features))
        raw = self.fc2(hidden)
        # L2 normalization in FP32 to avoid precision loss or overflow under mixed precision.
        norms = raw.float().norm(p=2, dim=-1, keepdim=True)
        if not torch.isfinite(norms).all() or (norms <= 0).any():
            raise FloatingPointError("Nonfinite or zero-norm projection embedding before L2 normalization")
        return raw.float() / norms.clamp_min(self.norm_eps)


class ViTSupConEncoder(nn.Module):
    """Stage 1 model wrapping the exact standard ViT-B/16 encoder + separate projection head.

    Explicitly separates the 768-D CLS representation from the 128-D L2-normalized contrastive
    embedding. No classification head exists during Stage 1.
    """

    def __init__(
        self,
        encoder: nn.Module,
        projection_head: ViTSupConProjectionHead,
    ):
        super().__init__()
        self.encoder = encoder
        self.projection_head = projection_head
        embed_dim = getattr(encoder, "num_features", None) or getattr(encoder, "embed_dim", None)
        if embed_dim != projection_head.in_dim:
            raise ValueError(
                f"Encoder feature dim ({embed_dim}) does not match projection head input ({projection_head.in_dim})"
            )
        self.embed_dim = int(embed_dim)
        self.num_features = int(embed_dim)
        self.projection_dim = projection_head.out_dim

    def extract_cls(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder.forward_features(images)
        return self.encoder.forward_head(tokens, pre_logits=True)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        cls_features = self.extract_cls(images)
        projection = self.projection_head(cls_features)
        return {"cls_features": cls_features, "projection": projection}

    def encoder_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()}


class ViTLinearProbe(nn.Module):
    """Stage 2 model: frozen ViT-B/16 encoder (always eval) + trainable Linear(768, K) head.

    Exposes `.head` and `.forward_with_features(images) -> (logits, cls_768)` directly so the
    repository's existing `src/osr/` S01-S08 scoring & COSTARR adapters work without modification.
    No projection head participates in Stage 2 classification.
    """

    def __init__(self, encoder: nn.Module, num_classes: int, *, head: nn.Linear | None = None):
        super().__init__()
        if type(num_classes) is not int or num_classes < 2:
            raise ValueError("Linear probe requires at least two known classes from the approved split")
        embed_dim = getattr(encoder, "num_features", None) or getattr(encoder, "embed_dim", None)
        if type(embed_dim) is not int or embed_dim < 1:
            raise ValueError(f"Encoder lacks a valid embed_dim/num_features: {embed_dim!r}")
        if hasattr(encoder, "head") and not isinstance(encoder.head, nn.Identity):
            raise ValueError("Stage 2 encoder must have its original head stripped (nn.Identity)")
        self.encoder = encoder
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.num_features = embed_dim
        if head is None:
            self.head = nn.Linear(embed_dim, num_classes)
        else:
            if not isinstance(head, nn.Linear) or head.in_features != embed_dim or head.out_features != num_classes:
                raise ValueError("Supplied linear head shape disagrees with encoder or known classes")
            self.head = head
        self.freeze_encoder()

    def freeze_encoder(self) -> None:
        for param in self.encoder.parameters():
            param.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        # Encoder MUST remain in eval mode throughout Stage 2 even when model.train() is called.
        super().train(mode)
        self.encoder.eval()
        return self

    def extract_cls(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tokens = self.encoder.forward_features(images)
            return self.encoder.forward_head(tokens, pre_logits=True)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.encoder.forward_features(images)

    def forward_head(self, tokens: torch.Tensor, pre_logits: bool = False) -> torch.Tensor:
        cls_features = self.encoder.forward_head(tokens, pre_logits=True)
        return cls_features if pre_logits else self.head(cls_features)

    def forward_with_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls_features = self.extract_cls(images).detach()
        logits = self.head(cls_features)
        return logits, cls_features

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(images)
        return logits

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.head.parameters() if p.requires_grad]


def build_vit_backbone(
    *,
    drop_path_rate: float = 0.0,
    gradient_checkpointing: bool = False,
    dynamic_img_size: bool = False,
) -> nn.Module:
    """Construct the exact standard ViT-B/16 encoder (random init, head stripped).

    When ``dynamic_img_size=True`` (used for E2-E5 rectangular buckets), ``pos_embed`` keeps
    its canonical ``[1, 197, 768]`` shape and ``timm`` applies bicubic 2D interpolation only
    for non-224x224 stride-16 grids.
    """
    # Reuse the repository's canonical builder with num_classes=2 and strip head to Identity.
    model = build_standard_vit_model(
        2,
        drop_path_rate=drop_path_rate,
        gradient_checkpointing=gradient_checkpointing,
        model_id=VIT_MODEL,
        dynamic_img_size=dynamic_img_size,
    )
    if dynamic_img_size:
        import types

        def _deterministic_pos_embed(self, x: torch.Tensor) -> torch.Tensor:
            to_cat = []
            if self.cls_token is not None:
                to_cat.append(self.cls_token.expand(x.shape[0], -1, -1))
            if self.reg_token is not None:
                to_cat.append(self.reg_token.expand(x.shape[0], -1, -1))
            if self.pos_embed is None:
                return torch.cat(to_cat + [x.view(x.shape[0], -1, x.shape[-1])], dim=1)
            bsz, h_tok, w_tok, channels = x.shape
            pos_embed = deterministic_resample_abs_pos_embed(
                self.pos_embed,
                new_size=(h_tok, w_tok),
                old_size=self.patch_embed.grid_size,
                num_prefix_tokens=0 if self.no_embed_class else self.num_prefix_tokens,
                interpolation="bicubic",
                antialias=True,
                align_corners=None,
            )
            x = x.view(bsz, -1, channels)
            if self.no_embed_class:
                x = x + pos_embed
                if to_cat:
                    x = torch.cat(to_cat + [x], dim=1)
            else:
                if to_cat:
                    x = torch.cat(to_cat + [x], dim=1)
                x = x + pos_embed
            return self.pos_drop(x)

        model._pos_embed = types.MethodType(_deterministic_pos_embed, model)
    model.head = nn.Identity()
    model.num_classes = 0
    return model


def build_stage1_model(
    *,
    projection_hidden_dim: int = DEFAULT_PROJECTION_HIDDEN_DIM,
    projection_dim: int = DEFAULT_PROJECTION_DIM,
    drop_path_rate: float = 0.0,
    gradient_checkpointing: bool = False,
    dynamic_img_size: bool = False,
) -> ViTSupConEncoder:
    encoder = build_vit_backbone(
        drop_path_rate=drop_path_rate,
        gradient_checkpointing=gradient_checkpointing,
        dynamic_img_size=dynamic_img_size,
    )
    head = ViTSupConProjectionHead(
        in_dim=CLS_EMBED_DIM,
        hidden_dim=projection_hidden_dim,
        out_dim=projection_dim,
    )
    return ViTSupConEncoder(encoder, head)


def build_stage2_probe(encoder: nn.Module, num_classes: int) -> ViTLinearProbe:
    return ViTLinearProbe(encoder, num_classes)


def state_dict_digest(state_dict: dict[str, torch.Tensor]) -> str:
    checksum = hashlib.sha256()
    for name in sorted(state_dict.keys()):
        value = state_dict[name]
        checksum.update(name.encode("utf-8"))
        checksum.update(memoryview(value.detach().cpu().contiguous().numpy()).cast("B"))
    return checksum.hexdigest()


def stage1_initialization_seeds(trial: int) -> tuple[int, int]:
    enc_seed = seed("vit_supcon_encoder_init", run=f"scratch:trial-{trial}", stream="encoder_weights")
    proj_seed = seed("vit_supcon_projection_init", run=f"scratch:trial-{trial}", stream="projection_weights")
    return enc_seed, proj_seed


def stage2_classifier_seed(trial: int, num_classes: int) -> int:
    return seed("vit_supcon_classifier_init", run=f"scratch:trial-{trial}:k={num_classes}", stream="head_weights")


def initial_stage1_model(
    trial: int,
    *,
    projection_hidden_dim: int = DEFAULT_PROJECTION_HIDDEN_DIM,
    projection_dim: int = DEFAULT_PROJECTION_DIM,
    drop_path_rate: float = 0.0,
    gradient_checkpointing: bool = False,
    dynamic_img_size: bool = False,
) -> tuple[ViTSupConEncoder, dict[str, int]]:
    enc_seed, proj_seed = stage1_initialization_seeds(trial)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(enc_seed)
        encoder = build_vit_backbone(
            drop_path_rate=drop_path_rate,
            gradient_checkpointing=gradient_checkpointing,
            dynamic_img_size=dynamic_img_size,
        )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(proj_seed)
        head = ViTSupConProjectionHead(
            in_dim=CLS_EMBED_DIM,
            hidden_dim=projection_hidden_dim,
            out_dim=projection_dim,
        )
    return ViTSupConEncoder(encoder, head), {"encoder_seed": enc_seed, "projection_seed": proj_seed}


def initial_classifier_head(trial: int, num_classes: int, in_dim: int = CLS_EMBED_DIM) -> tuple[nn.Linear, int]:
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("Known class count K must be an integer >= 2")
    head_seed = stage2_classifier_seed(trial, num_classes)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(head_seed)
        head = nn.Linear(in_dim, num_classes)
    return head, head_seed


def create_initial_stage1(
    path: Path,
    trial: int,
    *,
    projection_hidden_dim: int = DEFAULT_PROJECTION_HIDDEN_DIM,
    projection_dim: int = DEFAULT_PROJECTION_DIM,
    drop_path_rate: float = 0.0,
    gradient_checkpointing: bool = False,
) -> tuple[dict, str]:
    path = Path(path)
    with exclusive_writer(path.with_suffix(path.suffix + ".lock")):
        if path.exists():
            raise FileExistsError(f"Stage 1 initial state already exists: {path}")
        model, seeds = initial_stage1_model(
            trial,
            projection_hidden_dim=projection_hidden_dim,
            projection_dim=projection_dim,
            drop_path_rate=drop_path_rate,
            gradient_checkpointing=gradient_checkpointing,
        )
        enc_state = model.encoder_state_dict()
        proj_state = {k: v.detach().cpu() for k, v in model.projection_head.state_dict().items()}
        provenance = {
            "schema": 1,
            "stage": "stage1_supcon",
            "model": VIT_MODEL,
            "strategy": "scratch",
            "trial": trial,
            "timm": timm.__version__,
            "torch": str(torch.__version__),
            "projection_hidden_dim": projection_hidden_dim,
            "projection_dim": projection_dim,
            "encoder_seed": seeds["encoder_seed"],
            "projection_seed": seeds["projection_seed"],
            "encoder_tensor_sha256": state_dict_digest(enc_state),
            "projection_tensor_sha256": state_dict_digest(proj_state),
            "tensor_sha256": state_dict_digest(model.state_dict()),
        }
        atomic_write(
            path,
            lambda stream: torch.save(
                {"provenance": provenance, "encoder": enc_state, "projection_head": proj_state},
                stream,
            ),
        )
        return provenance, digest(path)


def restore_initial_stage1(
    model: ViTSupConEncoder,
    path: Path,
    sha256: str,
    trial: int,
    *,
    verify_scratch: bool = False,
) -> dict:
    if not re.fullmatch(r"[a-f0-9]{64}", sha256 or ""):
        raise ValueError("Stage 1 initial state requires a valid 64-hex SHA-256")
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("Stage 1 initial state SHA-256 mismatch")
        stream.seek(0)
        state = torch.load(stream, weights_only=True, map_location="cpu")
    prov = state["provenance"]
    enc_seed, proj_seed = stage1_initialization_seeds(trial)
    expected = {
        "schema": 1,
        "stage": "stage1_supcon",
        "model": VIT_MODEL,
        "strategy": "scratch",
        "trial": trial,
        "timm": timm.__version__,
        "torch": str(torch.__version__),
        "projection_hidden_dim": model.projection_head.hidden_dim,
        "projection_dim": model.projection_head.out_dim,
        "encoder_seed": enc_seed,
        "projection_seed": proj_seed,
    }
    if any(prov.get(k) != v for k, v in expected.items()):
        raise ValueError("Stage 1 initial state provenance differs from this paired trial")
    model.encoder.load_state_dict(state["encoder"], strict=True)
    model.projection_head.load_state_dict(state["projection_head"], strict=True)
    enc_sha = state_dict_digest(model.encoder.state_dict())
    proj_sha = state_dict_digest(model.projection_head.state_dict())
    total_sha = state_dict_digest(model.state_dict())
    if (
        prov.get("encoder_tensor_sha256") != enc_sha
        or prov.get("projection_tensor_sha256") != proj_sha
        or prov.get("tensor_sha256") != total_sha
    ):
        raise ValueError("Stage 1 initial tensor SHA-256 mismatch")
    if verify_scratch:
        reference, _ = initial_stage1_model(
            trial,
            projection_hidden_dim=model.projection_head.hidden_dim,
            projection_dim=model.projection_head.out_dim,
        )
        if state_dict_digest(reference.state_dict()) != total_sha:
            raise ValueError("Stage 1 initial tensors differ from canonical scratch seed")
    return {**prov, "file_sha256": sha256}


def create_initial_classifier(path: Path, trial: int, known_classes: list[str], in_dim: int = CLS_EMBED_DIM) -> tuple[dict, str]:
    path = Path(path)
    with exclusive_writer(path.with_suffix(path.suffix + ".lock")):
        if path.exists():
            raise FileExistsError(f"Stage 2 initial classifier already exists: {path}")
        head, head_seed = initial_classifier_head(trial, len(known_classes), in_dim=in_dim)
        state = {k: v.detach().cpu() for k, v in head.state_dict().items()}
        provenance = {
            "schema": 1,
            "stage": "stage2_linear_probe",
            "model": VIT_MODEL,
            "trial": trial,
            "known": list(known_classes),
            "in_dim": in_dim,
            "num_classes": len(known_classes),
            "head_seed": head_seed,
            "torch": str(torch.__version__),
            "tensor_sha256": state_dict_digest(state),
        }
        atomic_write(path, lambda stream: torch.save({"provenance": provenance, "head": state}, stream))
        return provenance, digest(path)


def restore_initial_classifier(
    head: nn.Linear,
    path: Path,
    sha256: str,
    trial: int,
    known_classes: list[str],
    *,
    verify_scratch: bool = False,
) -> dict:
    if not re.fullmatch(r"[a-f0-9]{64}", sha256 or ""):
        raise ValueError("Stage 2 initial classifier requires a valid 64-hex SHA-256")
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("Stage 2 initial classifier SHA-256 mismatch")
        stream.seek(0)
        state = torch.load(stream, weights_only=True, map_location="cpu")
    prov = state["provenance"]
    head_seed = stage2_classifier_seed(trial, len(known_classes))
    expected = {
        "schema": 1,
        "stage": "stage2_linear_probe",
        "model": VIT_MODEL,
        "trial": trial,
        "known": list(known_classes),
        "in_dim": head.in_features,
        "num_classes": len(known_classes),
        "head_seed": head_seed,
        "torch": str(torch.__version__),
    }
    if any(prov.get(k) != v for k, v in expected.items()):
        raise ValueError("Stage 2 initial classifier provenance differs from this paired trial")
    head.load_state_dict(state["head"], strict=True)
    actual_sha = state_dict_digest(head.state_dict())
    if prov.get("tensor_sha256") != actual_sha:
        raise ValueError("Stage 2 initial classifier tensor SHA-256 mismatch")
    if verify_scratch:
        ref, _ = initial_classifier_head(trial, len(known_classes), in_dim=head.in_features)
        if state_dict_digest(ref.state_dict()) != actual_sha:
            raise ValueError("Stage 2 initial classifier tensors differ from canonical seed")
    return {**prov, "file_sha256": sha256}
