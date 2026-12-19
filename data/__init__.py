"""Datasets. Every dataset yields `(image: FloatTensor[3, H, W], label, task_id: int)`."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from torch.utils.data import Dataset

from data.common import get_task


def build_dataset(task: str, root: Path, split: str, transform: Callable | None,
                  split_csv: Path | None = None, seed: int = 42) -> Dataset:
    """Build the `split` ("train" / "val" / "test") of one task's dataset."""
    name = get_task(task).name
    if name == "ham10000":
        from data.ham10000_loader import build_ham10000
        return build_ham10000(Path(root), split, transform, seed=seed, split_csv=split_csv)
    if name == "chestxray14":
        from data.chestxray_loader import ChestXray14Dataset
        return ChestXray14Dataset(Path(root), split, transform, split_csv=split_csv)
    from data.brats_loader import BraTS2020SliceDataset
    return BraTS2020SliceDataset(Path(root), split, transform, split_csv=split_csv, seed=seed)
