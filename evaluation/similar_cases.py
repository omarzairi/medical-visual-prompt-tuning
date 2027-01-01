"""Find confirmed cases that look like a new image, for one exam.

Doctors compare a case with the ones they know. This does the same with the frozen ViT features, without training:
standardise every feature on the training set, then rank the training images by cosine similarity. At most one
image per patient (or lesion), otherwise the neighbours of an MRI slice are the next slices of the same scan.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np


class CaseIndex:
    """`labels`: (N,) class indices, or (N, C) 0/1 findings. `groups`: patient or lesion. `thumbs`: (N, h, w, 3)."""

    FIELDS = ("features", "labels", "groups", "thumbs")

    def __init__(self, features: np.ndarray, labels: np.ndarray, groups: np.ndarray, thumbs: np.ndarray):
        self.features, self.labels = np.asarray(features, np.float32), np.asarray(labels).astype(int)
        self.groups, self.thumbs = np.asarray(groups).astype(str), np.asarray(thumbs, np.uint8)
        self.mean, self.std = self.features.mean(0), self.features.std(0) + 1e-6
        self._unit = self._normalise(self.features)

    def _normalise(self, features: np.ndarray) -> np.ndarray:
        z = (np.atleast_2d(features) - self.mean) / self.std
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)

    def search(self, feature: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """(rows, cosine similarities) of the `k` most similar cases, all from different patients."""
        similarity = self._unit @ self._normalise(feature)[0]
        order = np.argsort(-similarity, kind="stable")
        _, first = np.unique(self.groups[order], return_index=True)
        rows = order[np.sort(first)[:k]]
        return rows, similarity[rows]

    def state(self, prefix: str = "") -> dict[str, np.ndarray]:
        return {prefix + name: getattr(self, name) for name in self.FIELDS}

    @classmethod
    def from_state(cls, state: Mapping[str, np.ndarray], prefix: str = "") -> CaseIndex:
        return cls(*(state[prefix + name] for name in cls.FIELDS))


def _same(labels: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Same class; for several findings: at least one in common, or none in both."""
    if labels.ndim == 1:
        return labels == label
    return (labels & label).any(1) if label.any() else ~labels.any(1)


def retrieval_report(cases: CaseIndex, features: np.ndarray, labels: np.ndarray, k: int = 3) -> dict[str, float]:
    """Share of the `k` neighbours with the diagnosis of the test image, next to what a random case would give.
    Averaged per class (single label), so the most frequent diagnosis does not hide the others."""
    labels = np.asarray(labels).astype(int)
    hits = np.array([_same(cases.labels[cases.search(f, k)[0]], y).mean() for f, y in zip(features, labels)])
    chance = np.array([_same(cases.labels, y).mean() for y in labels])
    if labels.ndim == 1:
        classes = np.unique(labels)
        hits, chance = (np.array([v[labels == c].mean() for c in classes]) for v in (hits, chance))
    return {"k": k, "images": len(labels), "same_diagnosis": float(hits.mean()), "chance": float(chance.mean())}
