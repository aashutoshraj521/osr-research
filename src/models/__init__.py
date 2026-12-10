"""Model definitions for OSR Research."""

from .hiera import (
    HIERA_FEATURE_DIM,
    HIERA_INPUT_SIZE,
    HIERA_MODEL_ID,
    HieraBase224Classifier,
    build_hiera_base_224,
)
from .dinov3 import DINOV3_VARIANTS, DinoFeatures, DinoLinearClassifier, build_dinov3
from .convnextv2 import CONVNEXTV2_MODEL_ID, ConvNeXtV2Classifier, build_convnextv2_base
from .resnet50 import RESNET50_FEATURE_DIM, RESNET50_MODEL_ID, ResNet50Classifier, build_resnet50

# Keep the existing wildcard import contract. DINOv3 is available by explicit name.
__all__ = [
    "HIERA_FEATURE_DIM",
    "HIERA_INPUT_SIZE",
    "HIERA_MODEL_ID",
    "HieraBase224Classifier",
    "build_hiera_base_224",
]
