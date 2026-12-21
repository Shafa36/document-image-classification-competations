"""Custom convolutional neural network baseline."""

import torch.nn as nn


class ConvBlock(nn.Module):
    """Apply two convolution, batch-normalization, and ReLU operations."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, inputs):
        """Compute the output feature map for an input image batch."""
        return self.block(inputs)


class CustomCNN(nn.Module):
    """Build a compact CNN baseline for 16-way document classification."""

    def __init__(self, num_classes: int = 16, dropout: float = 0.30) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, inputs):
        """Return raw class logits for a batch of document images."""
        features = self.features(inputs)
        pooled = self.pool(features)
        return self.classifier(pooled)
