"""ChestX-ray14 (NIH) dataset (task id 0, 14 labels, multi-label).

Layout: any folder holding the labels CSV and the .png images, at any depth
(Kaggle nih-chest-xrays/data or the 5% sample nih-chest-xrays/sample).

Freeze the split for the team (then commit the CSV):
    python -m data.chestxray_loader --root data/raw/chestxray14 --max-images 25000
"""
from __future__ import annotations

import argparse
import shutil
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

from data.common import get_task

CHEST_CLASSES = (
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
)
NO_FINDING = "No Finding"
TASK_ID = get_task("chestxray14").task_id
LABEL_FILES = ("Data_Entry_2017.csv", "Data_Entry_2017_v2020.csv", "sample_labels.csv")
TRAIN_VAL_LIST, TEST_LIST = "train_val_list.txt", "test_list.txt"
DEFAULT_SPLIT_CSV = Path("data/splits/chestxray14_split.csv")
SPLITS = ("train", "val", "test")


def _find(root: Path, name: str) -> Path | None:
    return next(root.rglob(name), None) if root.exists() else None


def parse_labels(finding_labels: str) -> np.ndarray:
    """"Effusion|Mass" -> multi-hot float32 over CHEST_CLASSES. "No Finding" -> all zeros."""
    target = np.zeros(len(CHEST_CLASSES), dtype=np.float32)
    for name in str(finding_labels).split("|"):
        name = name.strip()
        if not name or name == NO_FINDING:
            continue
        if name not in CHEST_CLASSES:
            raise ValueError(f"unknown ChestX-ray14 label {name!r} in {finding_labels!r}")
        target[CHEST_CLASSES.index(name)] = 1.0
    return target


def load_metadata(root: Path) -> pd.DataFrame:
    """One row per image on disk: image_id, patient_id, labels, path, + one 0/1 column per class."""
    root = Path(root)
    csv = next((p for n in LABEL_FILES if (p := _find(root, n)) is not None), None)
    if csv is None:
        raise FileNotFoundError(
            f"none of {', '.join(LABEL_FILES)} found under {root}. Download it with "
            "`python -m data.download_datasets --dataset chestxray14 [--sample]`.")
    raw = pd.read_csv(csv)
    df = pd.DataFrame({"image_id": raw["Image Index"].astype(str),
                       "patient_id": raw["Patient ID"].astype(int),
                       "labels": raw["Finding Labels"].astype(str)})
    paths = {p.name: p for p in root.rglob("*.png")}
    present = df["image_id"].isin(paths)
    if not present.any():
        raise FileNotFoundError(f"{csv.name} lists {len(df)} images but none is under {root}")
    if not present.all():
        warnings.warn(f"{(~present).sum()} of {len(df)} images are missing under {root}; left out")
    df = df[present].reset_index(drop=True)
    df["path"] = df["image_id"].map(paths)
    targets = np.stack([parse_labels(s) for s in df["labels"]])
    for k, name in enumerate(CHEST_CLASSES):
        df[name] = targets[:, k].astype(np.int8)
    return df


def read_official_test_ids(root: Path) -> set[str] | None:
    path = _find(Path(root), TEST_LIST)
    return None if path is None else {l.strip() for l in path.read_text().splitlines() if l.strip()}


def subsample_patients(df: pd.DataFrame, max_images: int | None, seed: int = 42) -> pd.DataFrame:
    """Keep whole patients, in seeded random order, until about max_images images."""
    if max_images is None or len(df) <= max_images:
        return df
    counts = df.groupby("patient_id").size()
    order = np.random.default_rng(seed).permutation(counts.index.to_numpy())
    kept = order[np.cumsum(counts.loc[order].to_numpy()) <= max_images]
    return df[df["patient_id"].isin(set(kept if len(kept) else order[:1]))].copy()


def make_patient_split(df: pd.DataFrame, test_ids: set[str] | None = None, val_frac: float = 0.1,
                       test_frac: float = 0.2, seed: int = 42) -> pd.DataFrame:
    """Add a `split` column; all images of a patient share one split."""
    df = df.copy()
    if test_ids is not None:
        is_test = df["image_id"].isin(test_ids)
        if set(df.loc[is_test, "patient_id"]) & set(df.loc[~is_test, "patient_id"]):
            raise ValueError(f"some patients are both in {TEST_LIST} and outside it")
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
        _, test_idx = next(gss.split(df, groups=df["patient_id"]))
        is_test = pd.Series(False, index=df.index)
        is_test.iloc[test_idx] = True
    rest = df[~is_test]
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(gss.split(rest, groups=rest["patient_id"]))
    df["split"] = "test"
    df.loc[rest.index[train_idx], "split"] = "train"
    df.loc[rest.index[val_idx], "split"] = "val"
    return df


class ChestXray14Dataset(Dataset):
    """dataset[i] -> (FloatTensor[3, H, W], FloatTensor[14] multi-hot, 0)."""

    def __init__(self, root: Path, split: str, transform: Callable | None,
                 split_csv: Path | None = None, seed: int = 42):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        meta = load_metadata(root)
        if split_csv is not None:
            frozen = pd.read_csv(split_csv, usecols=["image_id", "split"])
            missing = set(frozen["image_id"]) - set(meta["image_id"])
            if missing:
                raise ValueError(f"split file {split_csv} does not match the data in {root}: "
                                 f"{len(missing)} of its images are not there")
            meta = meta.merge(frozen, on="image_id", how="inner")  # the CSV also fixes the subset
        else:
            meta = make_patient_split(meta, read_official_test_ids(root), seed=seed)
        self.df = meta[meta["split"] == split].reset_index(drop=True)
        self.targets = torch.tensor(self.df[list(CHEST_CLASSES)].to_numpy(np.float32))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        image = Image.open(self.df.at[i, "path"]).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[i].clone(), TASK_ID

    def label_frequency(self) -> pd.Series:
        return pd.Series(self.targets.mean(0).numpy(), index=CHEST_CLASSES)


def write_split_csv(root: Path, out: Path = DEFAULT_SPLIT_CSV, seed: int = 42,
                    max_images: int | None = None) -> Path:
    meta = subsample_patients(load_metadata(root), max_images, seed)
    split = make_patient_split(meta, read_official_test_ids(root), seed=seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    split[["image_id", "patient_id", "labels", "split"]].to_csv(out, index=False)
    return out


def resize_dataset(root: Path, out_root: Path, size: int = 224, image_ids: set[str] | None = None) -> Path:
    """Copy of the dataset with images resized to size x size; labels CSV and lists copied too."""
    meta = load_metadata(root)
    if image_ids is not None:
        meta = meta[meta["image_id"].isin(image_ids)]
    out_root = Path(out_root)
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    for name in (*LABEL_FILES, TRAIN_VAL_LIST, TEST_LIST):
        if (src := _find(Path(root), name)) is not None:
            shutil.copy(src, out_root / name)
    for image_id, path in zip(meta["image_id"], meta["path"]):
        target = out_root / "images" / image_id
        if not target.exists():
            Image.open(path).convert("L").resize((size, size), Image.BILINEAR).save(target)
    return out_root


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Write the frozen ChestX-ray14 patient-level split CSV.")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=DEFAULT_SPLIT_CSV)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--resize-to", type=int, default=None)
    p.add_argument("--resized-root", type=Path, default=Path("data/processed/chestxray14"))
    a = p.parse_args()
    path = write_split_csv(a.root, a.out, a.seed, a.max_images)
    saved = pd.read_csv(path)
    print(saved["split"].value_counts().to_string(), f"\nwritten to {path}")
    if a.resize_to:
        print("resized copy in", resize_dataset(a.root, a.resized_root, a.resize_to, set(saved["image_id"])))