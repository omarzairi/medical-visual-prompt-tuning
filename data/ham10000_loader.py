"""HAM10000 skin-lesion dataset (task id 2, 7 classes).

Expected layout: whatever folder contains `HAM10000_metadata.csv` and the `.jpg` images, at any depth
(this matches the Kaggle copy `kmader/skin-cancer-mnist-ham10000`, which stores the images twice:
`HAM10000_images_part_*` and `ham10000_images_part_*`; rows come from the CSV, so duplicates are harmless).

Pitfalls handled here:
- several images show the same lesion -> the split is done by `lesion_id` (no leakage);
- strong imbalance (~67% `nv`) -> `class_weights` for the loss; report macro-F1, not accuracy.

Freeze the split for the whole team (then commit the CSV):
    python -m data.ham10000_loader --root data/raw/ham10000
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

from data.common import get_task

HAM_CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
TASK_ID = get_task("ham10000").task_id
METADATA_FILE = "HAM10000_metadata.csv"
DEFAULT_SPLIT_CSV = Path("data/splits/ham10000_split.csv")
SPLITS = ("train", "val", "test")


def load_metadata(root: Path, require_images: bool = True) -> pd.DataFrame:
    """Metadata rows with two extra columns: `path` (image file) and `label` (index in HAM_CLASSES).

    With `require_images=False` only the CSV is read (no `path` column), which is enough for the split.
    """
    root = Path(root)
    csv = next(root.rglob(METADATA_FILE), None) if root.exists() else None
    if csv is None:
        raise FileNotFoundError(
            f"{METADATA_FILE} not found under {root}. Download the dataset with "
            "`python -m data.download_datasets --dataset ham10000` or set data_root.ham10000 "
            "to the folder that contains it."
        )
    df = pd.read_csv(csv)
    if require_images:
        paths = {p.stem: p for p in root.rglob("*.jpg")}
        missing = set(df["image_id"]) - set(paths)
        if missing:
            raise FileNotFoundError(f"{len(missing)} images listed in {csv.name} are missing under {root}, "
                                    f"e.g. {sorted(missing)[0]}.jpg")
        df["path"] = df["image_id"].map(paths)
    df["label"] = df["dx"].map({dx: i for i, dx in enumerate(HAM_CLASSES)})
    return df


def make_lesion_split(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15,
                      seed: int = 42) -> pd.DataFrame:
    """Copy of `df` with a `split` column (train/val/test); all images of a lesion share one split."""
    df = df.copy()
    outer = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    rest_idx, test_idx = next(outer.split(df, groups=df["lesion_id"]))
    rest = df.iloc[rest_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed)
    train_idx, val_idx = next(inner.split(rest, groups=rest["lesion_id"]))
    df["split"] = "test"
    df.loc[rest.index[train_idx], "split"] = "train"
    df.loc[rest.index[val_idx], "split"] = "val"
    return df


def class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights normalised to mean 1. A class absent from `labels` gets the largest weight."""
    counts = torch.bincount(torch.as_tensor(list(labels), dtype=torch.long), minlength=num_classes).float()
    inverse = torch.where(counts > 0, 1.0 / counts.clamp(min=1), torch.zeros_like(counts))
    inverse[counts == 0] = inverse.max()
    return inverse * num_classes / inverse.sum()


class HAM10000Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: Callable | None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        image = Image.open(row["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(int(row["label"]), dtype=torch.long), TASK_ID

    @property
    def labels(self) -> list[int]:
        return self.df["label"].astype(int).tolist()


def build_ham10000(root: Path, split: str, transform: Callable | None, seed: int = 42,
                   split_csv: Path | None = None) -> HAM10000Dataset:
    """The `split` part of HAM10000: from the frozen `split_csv` if given, else a seeded lesion split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    meta = load_metadata(root)
    if split_csv is not None:
        frozen = pd.read_csv(split_csv, usecols=["image_id", "split"])
        unknown = set(meta["image_id"]) - set(frozen["image_id"])
        if unknown:
            raise ValueError(f"split file {split_csv} does not match the data in {root}: "
                             f"{len(unknown)} of {len(meta)} images are not in it")
        meta = meta.merge(frozen, on="image_id", how="inner")
    else:
        meta = make_lesion_split(meta, seed=seed)
    return HAM10000Dataset(meta[meta["split"] == split], transform)


def write_split_csv(root: Path, out: Path = DEFAULT_SPLIT_CSV, seed: int = 42) -> Path:
    """Compute the lesion-level split once and save it, so the whole team trains on the same split."""
    split = make_lesion_split(load_metadata(root, require_images=False), seed=seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    split[["image_id", "lesion_id", "label", "split"]].to_csv(out, index=False)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the frozen HAM10000 lesion-level split CSV.")
    parser.add_argument("--root", type=Path, required=True, help="folder containing HAM10000_metadata.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    path = write_split_csv(args.root, args.out, args.seed)
    print(pd.read_csv(path)["split"].value_counts().to_string(), f"\nwritten to {path}")
