"""Few-shot training sets: keep a fraction of the training *groups* (patients or lesions), never of images.

    train_fraction: 0.1     # config key; 1.0 (default) keeps the whole training split

- Groups, not images: all images of a patient (ChestX-ray14, BraTS2020 slices) or of a lesion (HAM10000)
  stay together, so "1%" means 1% of the patients, and no group is half in, half out.
- Not per class: the subset is a random draw of groups. A rare class can vanish at 1%; a warning says so.
- Same subset for every run seed (seed FEW_SHOT_SEED), and nested: the 1% subset is inside the 10% one,
  which is inside 100%, because every fraction takes the head of the same seeded order of groups.
- At least one group. Only the training split is subsampled; val and test stay complete.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

GROUP_COLUMN = {"chestxray14": "patient_id", "brats2020": "patient_id", "ham10000": "lesion_id"}
FEW_SHOT_SEED = 42


def kept_groups(groups, fraction: float, seed: int = FEW_SHOT_SEED) -> set:
    """The first ceil(fraction * n) groups (at least 1) of a seeded order of the unique groups."""
    if not 0 < fraction <= 1:
        raise ValueError(f"train_fraction must be in (0, 1], got {fraction}")
    unique = sorted(set(groups))
    order = np.random.default_rng(seed).permutation(len(unique))
    n_kept = max(1, math.ceil(fraction * len(unique)))
    return {unique[i] for i in order[:n_kept]}


class FewShotSubset(Subset):
    """`Subset` that keeps the `labels` property of the full dataset (used for the class weights)."""

    @property
    def labels(self) -> list[int]:
        labels = self.dataset.labels
        return [labels[i] for i in self.indices]


def _class_names(task: str) -> tuple[str, ...]:
    if task == "chestxray14":
        from data.chestxray_loader import CHEST_CLASSES
        return CHEST_CLASSES
    if task == "brats2020":
        from data.brats_loader import BRATS_CLASSES
        return BRATS_CLASSES
    from data.ham10000_loader import HAM_CLASSES
    return HAM_CLASSES


def _present_classes(subset: FewShotSubset, n_classes: int) -> set[int]:
    full = subset.dataset
    if hasattr(full, "labels"):                     # single-label: class index per item
        return set(subset.labels)
    targets = getattr(full, "targets", None)        # multi-label (ChestX-ray14): multi-hot per item
    if targets is None:
        return set(range(n_classes))                # unknown layout: nothing to check
    return set(np.flatnonzero(torch.as_tensor(targets)[subset.indices].sum(0).numpy()).tolist())


def few_shot_subset(dataset: Dataset, task: str, fraction: float) -> Dataset:
    """The items of `dataset` (a training split with a `df`) whose group is kept at `fraction`."""
    if fraction == 1:
        return dataset
    column = GROUP_COLUMN[task]
    groups = dataset.df[column]
    kept = kept_groups(groups, fraction)
    subset = FewShotSubset(dataset, np.flatnonzero(groups.isin(kept).to_numpy()).tolist())
    names = _class_names(task)
    missing = [names[c] for c in range(len(names)) if c not in _present_classes(subset, len(names))]
    print(f"{task}: train_fraction={fraction} keeps {len(kept)} of {groups.nunique()} {column} groups, "
          f"{len(subset)} of {len(dataset)} training images")
    if missing:
        warnings.warn(f"{task}: train_fraction={fraction} leaves no training example of "
                      f"{len(missing)} class(es): {', '.join(missing)}")
    return subset
