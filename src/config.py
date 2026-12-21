"""Central project configuration for document image classification."""

from dataclasses import dataclass, field
from pathlib import Path
import os
import torch


@dataclass
class Config:
    """Store paths and hyperparameters used across the project.

    Environment variables DATA_DIR and PROJECT_DIR can override the Kaggle defaults.
    """

    data_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "DATA_DIR", "/kaggle/input/competitions/document-image-classification-sd234504"
    )))
    project_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "PROJECT_DIR", "/kaggle/working/document-image-classification"
    )))
    image_size: int = 224
    num_classes: int = 16
    batch_size: int = 32
    num_workers: int = 2
    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    validation_size: float = 0.20
    random_seed: int = 42
    early_stopping_patience: int = 3
    model_name: str = "custom_cnn"
    pretrained: bool = True
    use_amp: bool = True

    @property
    def train_csv(self) -> Path:
        """Return the path to the training metadata CSV."""
        return self.data_dir / "train.csv"

    @property
    def test_csv(self) -> Path:
        """Return the path to the testing metadata CSV."""
        return self.data_dir / "test.csv"

    @property
    def sample_submission_csv(self) -> Path:
        """Return the path to the sample submission CSV."""
        return self.data_dir / "sample_submission.csv"

    @property
    def output_dir(self) -> Path:
        """Return the directory used for generated project outputs."""
        return self.project_dir / "outputs"

    @property
    def checkpoint_dir(self) -> Path:
        """Return the directory used for model checkpoints."""
        return self.project_dir / "checkpoints"

    @property
    def submission_dir(self) -> Path:
        """Return the directory used for Kaggle submission files."""
        return self.project_dir / "submission"

    @property
    def device(self) -> torch.device:
        """Select CUDA when available, otherwise use CPU."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def create_directories(self) -> None:
        """Create writable project directories if they do not already exist."""
        for path in (
            self.output_dir / "figures",
            self.output_dir / "logs",
            self.output_dir / "experiments",
            self.checkpoint_dir,
            self.submission_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


CONFIG = Config()
