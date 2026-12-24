"""Few-shot training: keep only a share of a training split (the few-shot ablation: 1%, 10%, 100%).

Single-label tasks are sampled class by class, so the class shares stay the same and even the rarest class
keeps at least one image. Multi-label tasks (ChestX-ray14) are sampled at random. The subset depends only
on the seed, so every method trained with the same seed sees the same images. Only the training split is
reduced: validation and test stay whole, so few-shot scores compare directly with the full-data runs.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from torch.utils.data import Dataset, Subset


def few_shot_indices(labels: Sequence[int] | None, n: int, fraction: float, seed: int) -> list[int]:
    """Sorted indices of the kept items: `round(fraction * size)` per class (at least 1), or overall when
    `labels` is None."""
    if not 0 < fraction <= 1:
        raise ValueError(f"train fraction must be in (0, 1], got {fraction}")
    if fraction == 1:
        return list(range(n))
    rng = np.random.default_rng(seed)
    if labels is None:
        return sorted(rng.choice(n, size=max(1, round(fraction * n)), replace=False).tolist())
    labels = np.asarray(labels)
    kept: list[int] = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        kept += rng.choice(members, size=max(1, round(fraction * len(members))), replace=False).tolist()
    return sorted(kept)


class _LabelledSubset(Subset):
    """A Subset that still exposes `labels`, so class weights can be computed on what is trained on."""

    @property
    def labels(self) -> list[int]:
        full = self.dataset.labels
        return [full[i] for i in self.indices]


def few_shot_subset(dataset: Dataset, fraction: float, seed: int) -> Dataset:
    """`dataset` itself when `fraction` is 1, else the few-shot subset of it."""
    if fraction == 1:
        return dataset
    labels = getattr(dataset, "labels", None)
    indices = few_shot_indices(labels, len(dataset), fraction, seed)
    return (Subset if labels is None else _LabelledSubset)(dataset, indices)
