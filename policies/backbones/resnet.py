"""Construct a ResNet-18 feature extractor for a policy's RGB observations."""
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.ops.misc import FrozenBatchNorm2d


def camera_backbone(pretrained):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights, norm_layer=FrozenBatchNorm2d)
    return nn.Sequential(*list(model.children())[:-2])
