"""Factory for selecting a supported document classification model."""

from .cnn import CustomCNN
from .transfer_learning import build_resnet18, build_efficientnet_b0


def build_model(model_name: str, num_classes: int = 16, pretrained: bool = True):
    """Instantiate a model using its registered name."""
    model_name = model_name.lower()
    if model_name == "custom_cnn":
        return CustomCNN(num_classes=num_classes)
    if model_name == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    if model_name == "efficientnet_b0":
        return build_efficientnet_b0(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(
        f"Unsupported model '{model_name}'. Choose custom_cnn, resnet18, or efficientnet_b0."
    )
