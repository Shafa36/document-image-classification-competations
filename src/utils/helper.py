"""Small reusable runtime helpers."""

from pathlib import Path
import torch


def get_device() -> torch.device:
    """Return CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_directory(path: str | Path) -> Path:
    """Create a directory recursively and return it as a Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
