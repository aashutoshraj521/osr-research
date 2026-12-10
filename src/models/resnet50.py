"""Scratch TorchVision ResNet-50 V1.5 with the shared classifier interface."""

from torch import Tensor, nn
from torchvision.models import resnet50

RESNET50_MODEL_ID = "resnet50"
RESNET50_FEATURE_DIM = 2048


class ResNet50Classifier(nn.Module):
    feature_dim = RESNET50_FEATURE_DIM

    def __init__(self, num_classes: int):
        super().__init__()
        if type(num_classes) is not int or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        self.backbone = resnet50(weights=None, num_classes=num_classes)

    @property
    def grad_cam_target(self):
        return self.backbone.layer4[-1]

    def _stem(self, images: Tensor) -> Tensor:
        model = self.backbone
        return model.maxpool(model.relu(model.bn1(model.conv1(images))))

    def _stages(self):
        model = self.backbone
        return model.layer1, model.layer2, model.layer3, model.layer4

    def _pool(self, feature_map: Tensor) -> Tensor:
        return self.backbone.avgpool(feature_map).flatten(1)

    def forward_features(self, images: Tensor) -> Tensor:
        x = self._stem(images)
        for stage in self._stages():
            x = stage(x)
        return self._pool(x)

    forward_pooled_features = forward_features

    def forward_intermediates(self, images: Tensor, *, pooled: bool = False) -> dict[str, Tensor]:
        x = self._stem(images)
        outputs = {}
        for index, stage in enumerate(self._stages(), start=1):
            x = stage(x)
            outputs[f"layer{index}"] = self._pool(x) if pooled else x
        return outputs

    def forward_with_features(self, images: Tensor) -> tuple[Tensor, Tensor]:
        features = self.forward_features(images)
        return self.backbone.fc(features), features

    def forward(self, images: Tensor) -> Tensor:
        return self.backbone(images)


def build_resnet50(num_classes: int) -> ResNet50Classifier:
    return ResNet50Classifier(num_classes)
