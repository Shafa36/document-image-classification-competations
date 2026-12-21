"""Pretrained ResNet18 and EfficientNet-B0 model builders."""

import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes: int = 16, pretrained: bool = True):
    """Create a ResNet18 classifier, optionally initialized with ImageNet weights."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_efficientnet_b0(num_classes: int = 16, pretrained: bool = True):
    """Create an EfficientNet-B0 classifier with a replaced final layer."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model
