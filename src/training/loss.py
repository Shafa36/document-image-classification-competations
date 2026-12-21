"""Loss function construction helpers."""

import torch.nn as nn


def build_criterion(class_weights=None):
    """Return cross-entropy loss, optionally with per-class weights."""
    return nn.CrossEntropyLoss(weight=class_weights)
