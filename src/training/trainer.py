"""High-level model training orchestration."""

from pathlib import Path
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from .engine import train_one_epoch, validate_one_epoch
from ..utils.checkpoint import save_checkpoint


def fit_model(model, train_loader, validation_loader, device,
              epochs: int = 10, learning_rate: float = 1e-3,
              weight_decay: float = 1e-4, patience: int = 3,
              checkpoint_path: str | Path = "checkpoints/best_model.pth",
              use_amp: bool = True, model_name: str = "") -> dict:
    """Train a model, select the best validation-accuracy checkpoint, and return history."""
    model = model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}
    best_accuracy = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, use_amp
        )
        val_metrics = validate_one_epoch(
            model, validation_loader, criterion, device, use_amp
        )
        scheduler.step(val_metrics["loss"])
        history["train_loss"].append(train_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path, model, optimizer, epoch,
                best_accuracy, model_name
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print("Early stopping: validation accuracy did not improve.")
                break
    history["best_val_accuracy"] = best_accuracy
    history["best_checkpoint"] = str(checkpoint_path)
    return history
