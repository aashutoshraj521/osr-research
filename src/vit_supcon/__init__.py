"""Isolated ViT-B/16 Two-Stage Supervised Contrastive Learning (SupCon) package."""

from .config import (
    DEFAULT_PROFILES_PATH,
    DEFAULT_RECIPE_TEMPLATE,
    SUPCON_PROFILES,
    VIT_MODEL,
    load_profiles,
    validate_recipe,
)
from .loss import supcon_loss
from .model import (
    CLS_EMBED_DIM,
    DEFAULT_PROJECTION_DIM,
    ViTLinearProbe,
    ViTSupConEncoder,
    ViTSupConProjectionHead,
)

__all__ = [
    "CLS_EMBED_DIM",
    "DEFAULT_PROFILES_PATH",
    "DEFAULT_PROJECTION_DIM",
    "DEFAULT_RECIPE_TEMPLATE",
    "SUPCON_PROFILES",
    "VIT_MODEL",
    "ViTLinearProbe",
    "ViTSupConEncoder",
    "ViTSupConProjectionHead",
    "load_profiles",
    "supcon_loss",
    "validate_recipe",
]
