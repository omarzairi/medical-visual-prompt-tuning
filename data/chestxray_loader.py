"""ChestX-ray14 (NIH) dataset — task id 0, 14 labels, multi-label. TODO(team).

What to build
-------------
`ChestXray14Dataset(root, split, transform, split_csv=None)` yielding
`(image FloatTensor[3, 224, 224], target FloatTensor[14], 0)` where `target[k] = 1.0` if the image has
pathology `CHEST_CLASSES[k]` (column "Finding Labels" in `Data_Entry_2017.csv`, labels separated by `|`;
"No Finding" = all zeros). Register it in `data/__init__.py::build_dataset`.

Things to get right
-------------------
- **Split by patient** ("Patient ID"), never by image: use the official `train_val_list.txt` /
  `test_list.txt` (already patient-disjoint), then carve validation out of train_val by patient.
  Save the result as `data/splits/chestxray14_split.csv` and commit it.
- Images are 1024x1024 grayscale PNGs in `images_001/images/ ... images_012/images/` on Kaggle:
  index them by file name with `rglob("*.png")`. `build_transforms` already converts to 3 channels.
- Pre-resize once to 224 px into `data/processed/` (git-ignored): every later epoch gets much faster.
- Start with the Kaggle 5% sample (`nih-chest-xrays/sample`), then a 20-30k image subset.
- Main metric: mean AUC over the 14 labels (`evaluation.metrics.classification_metrics(..., multilabel=True)`).

Tests to add (tests/test_chestxray.py): a tiny synthetic copy of the layout (see tests/conftest.py);
item contract; multi-hot target; no patient in two splits.
"""

from __future__ import annotations

from torch.utils.data import Dataset

CHEST_CLASSES = (
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
)


class ChestXray14Dataset(Dataset):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(team): ChestX-ray14 loader — see data/chestxray_loader.py docstring")
