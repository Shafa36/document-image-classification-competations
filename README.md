# Document Image Classification

PyTorch project for 16-class scanned document image classification using the RVL-CDIP competition dataset.

## Final result

| | |
|---|---|
| **Final model** | ResNet-34 (pretrained ImageNet, 1-channel input, 288×288, 8 epochs) |
| **Validation accuracy** | 0.8685 |
| **Public score** | 0.87285 |
| **Private score** | 0.87096 |
| **Submission file** | [`submission/submission.csv`](submission/submission.csv) |

Full comparison against the earlier ResNet-50 experiment (which was trained with more EDA and 320px input, but whose submission was sent **after the competition deadline** and therefore does not count officially) is documented in [`reports/model_comparison.md`](reports/model_comparison.md).

The real, executed Kaggle notebooks for both experiments are in [`notebooks/`](notebooks/) — see `notebooks/README.md` for which is which.

## Competition setup

- 16 document categories; labels are integers 0–15.
- Training metadata: `train.csv` (32,003 rows).
- Test metadata: `test.csv` (7,994 rows).
- Evaluation metric: categorical accuracy.
- Framework: PyTorch.

## Kaggle data location

The default configuration expects the competition data at:

```text
/kaggle/input/competitions/document-image-classification-sd234504/
```

The directory should contain `train.csv`, `test.csv`, `sample_submission.csv`, `train/`, and `test/`.

Set the `DATA_DIR` environment variable or edit `src/config.py` if your Kaggle mount path differs.

## Run from a Kaggle Notebook

Extract this repository under `/kaggle/working/document-image-classification`, then run:

```python
import sys
sys.path.insert(0, "/kaggle/working/document-image-classification")

from src.config import CONFIG
from src.utils.seed import set_seed

CONFIG.create_directories()
set_seed(CONFIG.random_seed)
print(CONFIG.device)
```

Example data loading:

```python
import pandas as pd
from torch.utils.data import DataLoader
from src.data.split import stratified_split
from src.data.dataset import DocumentDataset
from src.data.transforms import build_transforms
from src.config import CONFIG

train_df = pd.read_csv(CONFIG.train_csv)
train_part, valid_part = stratified_split(
    train_df, CONFIG.validation_size, CONFIG.random_seed
)
train_ds = DocumentDataset(
    train_part, CONFIG.data_dir,
    transform=build_transforms(CONFIG.image_size, training=True)
)
valid_ds = DocumentDataset(
    valid_part, CONFIG.data_dir,
    transform=build_transforms(CONFIG.image_size, training=False)
)
train_loader = DataLoader(
    train_ds, batch_size=CONFIG.batch_size, shuffle=True,
    num_workers=CONFIG.num_workers, pin_memory=(CONFIG.device.type == "cuda")
)
valid_loader = DataLoader(
    valid_ds, batch_size=CONFIG.batch_size, shuffle=False,
    num_workers=CONFIG.num_workers, pin_memory=(CONFIG.device.type == "cuda")
)
```

Model training and prediction functions are available in `src/` as modular, documented reference implementations of the pipeline (dataset, transforms, training loop, evaluation, prediction). The two executed Kaggle notebooks in `notebooks/` are self-contained (all code inline, run directly on Kaggle with GPU) and are the actual source of the results reported here; `src/` mirrors that logic in reusable module form for local development.

## Repository structure

- `notebooks/`: the two actual executed Kaggle notebooks (EDA + ResNet-50 reference, and the final ResNet-34 training/submission run).
- `src/data/`: dataset, splitting, image inspection, and transforms.
- `src/models/`: custom CNN and transfer-learning architectures.
- `src/training/`: training/validation engine and orchestration.
- `src/evaluation/`: metrics and plots.
- `src/prediction/`: test inference and submission generation.
- `src/utils/`: seeds, checkpoints, and helpers.
- `outputs/`: generated figures, logs, and experiment results.
- `checkpoints/`: model checkpoints; excluded from Git.

## Important notes

1. Final image size is 288×288 (ResNet-34, final submission) / 320×320 (ResNet-50, reference experiment); both use grayscale 1-channel input and GPU-side affine augmentation (rotation ±3°, scale ±8%, shift ±4%, no horizontal flip).
2. Pretrained torchvision weights are downloaded automatically; on Kaggle this requires Internet access to be enabled for the notebook session.
3. The competition test set was never used for training or hyperparameter selection.
4. Checkpoints (`.pt`) are excluded from Git via `.gitignore`; only the small `submission.csv` and metadata/figures are committed.
5. Every custom function and class in `src/*.py` includes a docstring.

## Experiments and interpretation

Both experiments (ResNet-50 reference and ResNet-34 final) are fully documented in [`reports/model_comparison.md`](reports/model_comparison.md): architecture, resolution, augmentation, optimizer, learning rate, batch size, epochs, validation accuracy, Kaggle public/private score, classification report, and final interpretation (strongest/weakest classes, confusions, limitations).
