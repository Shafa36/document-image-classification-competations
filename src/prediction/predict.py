"""Test inference and Kaggle submission file generation."""

from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from ..data.dataset import DocumentDataset


@torch.no_grad()
def predict_test(model, test_dataframe: pd.DataFrame, data_dir: str | Path,
                 transform, device, batch_size: int = 32, num_workers: int = 2,
                 output_path: str | Path | None = None) -> pd.DataFrame:
    """Predict integer labels for test images and optionally save submission CSV."""
    dataset = DocumentDataset(
        test_dataframe, data_dir=data_dir, transform=transform,
        label_col=None, id_col="id"
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda")
    )
    model = model.to(device)
    model.eval()
    ids, predictions = [], []
    for images, batch_ids in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        ids.extend(list(batch_ids))
    submission = pd.DataFrame({"id": ids, "label": predictions})
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(destination, index=False)
    return submission
