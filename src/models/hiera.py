"""Standard Hiera-Base (``hiera_base_224``) 2D image-classification wrapper."""

import timm
import torch
import torch.nn as nn

HIERA_MODEL_ID: str = "hiera_base_224"
HIERA_INPUT_SIZE: tuple[int, int, int] = (3, 224, 224)
HIERA_FEATURE_DIM: int = 768


def validate_num_classes(num_classes: int) -> int:
    """Validate that ``num_classes`` is a positive integer (excluding booleans)."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int):
        raise ValueError(
            f"num_classes must be a positive int, got {type(num_classes).__name__}: {num_classes!r}"
        )
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    return num_classes


class HieraBase224Classifier(nn.Module):
    """Minimal ``nn.Module`` wrapper around ``timm`` ``hiera_base_224``."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        validate_num_classes(num_classes)
        self.backbone: nn.Module = timm.create_model(
            HIERA_MODEL_ID,
            pretrained=False,
            num_classes=num_classes,
        )
        self.num_classes: int = num_classes
        self.num_features: int = int(self.backbone.num_features)
        self.model_id: str = HIERA_MODEL_ID
        self.input_size: tuple[int, int, int] = HIERA_INPUT_SIZE

    def _validate_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"Expected a torch.Tensor input, got {type(x).__name__}")
        if x.ndim != 4:
            raise ValueError(
                f"Expected a 4D tensor [B, 3, 224, 224], got shape {tuple(x.shape)} (ndim={x.ndim})"
            )
        if x.shape[0] < 1:
            raise ValueError(f"Expected batch size >= 1, got shape {tuple(x.shape)}")
        if tuple(x.shape[1:]) != HIERA_INPUT_SIZE:
            raise ValueError(
                f"Expected input shape [B, {HIERA_INPUT_SIZE[0]}, {HIERA_INPUT_SIZE[1]}, "
                f"{HIERA_INPUT_SIZE[2]}], got {tuple(x.shape)}"
            )
        if not x.is_floating_point():
            raise ValueError(
                f"Expected a floating-point tensor input, got dtype={x.dtype}"
            )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return unpooled spatial token features of shape ``[B, 49, 768]``."""
        self._validate_input(x)
        return self.backbone.forward_features(x)

    def forward_head(
        self, features: torch.Tensor, pre_logits: bool = False
    ) -> torch.Tensor:
        """Apply the upstream classifier head to spatial token features."""
        return self.backbone.forward_head(features, pre_logits=pre_logits)

    def forward_pooled_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return upstream pooled pre-classifier features of shape ``[B, 768]``."""
        features = self.forward_features(x)
        return self.forward_head(features, pre_logits=True)

    def forward_with_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute raw logits ``[B, K]`` and pooled features ``[B, 768]`` in one pass."""
        features = self.forward_features(x)
        pooled = self.forward_head(features, pre_logits=True)
        logits = self.backbone.head.fc(pooled)
        return logits, pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw unnormalized classification logits of shape ``[B, K]``."""
        self._validate_input(x)
        return self.backbone(x)


def build_hiera_base_224(num_classes: int) -> HieraBase224Classifier:
    """Build a fresh ``HieraBase224Classifier`` with ``pretrained=False``."""
    validate_num_classes(num_classes)
    return HieraBase224Classifier(num_classes=num_classes)
