"""One-epoch training and validation routines."""

import torch


def train_one_epoch(model, loader, criterion, optimizer, device,
                    scaler=None, use_amp: bool = True) -> dict:
    """Train for one epoch and return average loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    amp_enabled = bool(use_amp and device.type == "cuda")

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size
    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device,
                       use_amp: bool = True) -> dict:
    """Evaluate a model and return loss, accuracy, and target predictions."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    targets, predictions = [], []
    amp_enabled = bool(use_amp and device.type == "cuda")
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        batch_size = labels.size(0)
        predicted = logits.argmax(dim=1)
        total_loss += loss.item() * batch_size
        correct += (predicted == labels).sum().item()
        total += batch_size
        targets.extend(labels.cpu().tolist())
        predictions.extend(predicted.cpu().tolist())
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "y_true": targets,
        "y_pred": predictions,
    }
