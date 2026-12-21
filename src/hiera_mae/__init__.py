"""Isolated Hiera-Base two-stage sparse Masked Autoencoder (MAE) package."""

from .config import (
    DEFAULT_PROFILES_PATH,
    DEFAULT_RECIPE_TEMPLATE,
    HIERA_MAE_PROFILES,
    HIERA_MODEL,
    OFFICIAL_HIERA_COMMIT,
    load_profiles,
    validate_recipe,
)
from .masking import (
    compute_padding_aware_mae_loss,
    generate_mask_unit_mask,
    patchify_mask_units_2d,
)
from .model import (
    HieraSparseMAE,
    apply_fusion_head,
    build_hiera_mae,
    transfer_encoder_to_classifier,
)

__all__ = [
    "DEFAULT_PROFILES_PATH",
    "DEFAULT_RECIPE_TEMPLATE",
    "HIERA_MAE_PROFILES",
    "HIERA_MODEL",
    "HieraSparseMAE",
    "OFFICIAL_HIERA_COMMIT",
    "apply_fusion_head",
    "build_hiera_mae",
    "compute_padding_aware_mae_loss",
    "generate_mask_unit_mask",
    "load_profiles",
    "patchify_mask_units_2d",
    "transfer_encoder_to_classifier",
    "validate_recipe",
]
