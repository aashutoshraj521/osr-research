"""Explicit classification interface for the recognition backbones."""

from .convnextv2 import CONVNEXTV2_MODEL_ID, build_convnextv2_base
from .dinov3 import DinoLinearClassifier, build_dinov3
from .hiera import HIERA_MODEL_ID, build_hiera_base_224
from .resnet50 import RESNET50_MODEL_ID, build_resnet50
from .siglip2 import SIGLIP2_MODEL_ID, build_siglip2


def build_classifier(model_id, num_classes, **options):
    """Construct the requested classifier with its architecture-specific options."""
    if model_id == "vit_base_patch16_224":
        from standard_vit.model import build_model

        return build_model(num_classes, **options)
    if model_id == "dinov3_vitb16":
        return DinoLinearClassifier(build_dinov3(model_id, **options), num_classes)
    builders = {
        HIERA_MODEL_ID: build_hiera_base_224,
        CONVNEXTV2_MODEL_ID: build_convnextv2_base,
        RESNET50_MODEL_ID: build_resnet50,
        SIGLIP2_MODEL_ID: build_siglip2,
    }
    if model_id not in builders:
        raise ValueError(f"Unknown recognition classifier: {model_id}")
    return builders[model_id](num_classes, **options)


def forward_with_features(model, images):
    """Return raw logits and pooled embeddings with the input batch order preserved."""
    if hasattr(model, "forward_with_features"):
        return model.forward_with_features(images)
    tokens = model.forward_features(images)
    # timm ViT supplies the head and pre-logit computation separately.
    return model.forward_head(tokens), model.forward_head(tokens, pre_logits=True)
