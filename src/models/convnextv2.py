"""Scratch ConvNeXt V2-Base with the standard timm classification path."""

import timm
from torch import nn

CONVNEXTV2_MODEL_ID = "convnextv2_base"
CONVNEXTV2_DEPTHS = (3, 3, 27, 3)
CONVNEXTV2_DIMS = (128, 256, 512, 1024)
CONVNEXTV2_FEATURE_DIM = CONVNEXTV2_DIMS[-1]


class ConvNeXtV2Encoder(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.stem = network.stem
        self.stages = network.stages
        self.feature_dim = network.num_features

    def forward(self, images):
        return self.stages(self.stem(images))


class ConvNeXtV2Classifier(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.encoder = ConvNeXtV2Encoder(network)
        self.head = network.head
        self.feature_dim = network.num_features

    def forward_features(self, images):
        return self.head(self.encoder(images), pre_logits=True)

    def forward_with_features(self, images):
        features = self.forward_features(images)
        return self.head.fc(features), features

    def forward(self, images):
        return self.forward_with_features(images)[0]

    def predict(self, images):
        logits, features = self.forward_with_features(images)
        knownness, labels = logits.float().max(dim=1)
        return {"logits": logits, "features": features, "labels": labels, "knownness": knownness}


def build_convnextv2_base(num_classes, *, drop_path_rate=0.0):
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("ConvNeXt V2 needs at least two known classes")
    return ConvNeXtV2Classifier(timm.create_model(
        CONVNEXTV2_MODEL_ID, pretrained=False, num_classes=num_classes,
        drop_path_rate=drop_path_rate,
    ))
