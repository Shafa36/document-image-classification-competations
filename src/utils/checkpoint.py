"""Checkpoint serialization helpers."""

from pathlib import Path
import torch


def save_checkpoint(path: str | Path, model, optimizer=None, epoch: int = 0,
                    best_metric: float = 0.0, model_name: str = "") -> None:
    """Save model parameters and optional optimizer state to disk."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_name": model_name,
        "model_state_dict": model.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, destination)


def load_checkpoint(path: str | Path, model, device="cpu", optimizer=None):
    """Load model parameters and optionally optimizer state from a checkpoint."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint
