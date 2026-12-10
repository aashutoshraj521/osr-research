"""Model definitions for OSR Research."""

from .hiera import (
    HIERA_FEATURE_DIM,
    HIERA_INPUT_SIZE,
    HIERA_MODEL_ID,
    HieraBase224Classifier,
    build_hiera_base_224,
)
from .dinov3 import DINOV3_VARIANTS, DinoFeatures, DinoLinearClassifier, build_dinov3

__all__ = [
    "HIERA_FEATURE_DIM",
    "HIERA_INPUT_SIZE",
    "HIERA_MODEL_ID",
    "HieraBase224Classifier",
    "build_hiera_base_224",
    "DINOV3_VARIANTS",
    "DinoFeatures",
    "DinoLinearClassifier",
    "build_dinov3",
]
