"""Can the model be trusted on this image? Everything here is fitted after training, on the validation split.

- `ImageRouter`: which task an image belongs to, or none of them. Mahalanobis distance (Lee et al. 2018,
  arXiv:1807.03888) between the image's frozen ViT feature and each task's training features.
- `fit_temperature`: temperature scaling (Guo et al. 2017, arXiv:1706.04599), so "80% sure" means 80%.
- `label_thresholds` / `possible_labels`: conformal prediction with one threshold per label (Vovk 2012;
  Sadinle et al. 2019, arXiv:1609.00451). The list of possible diagnoses keeps each true label with
  probability >= 1 - alpha, for rare labels too. The guarantee holds when validation and new images are
  exchangeable; several slices of one patient are not independent, so always check the coverage on test.
- `risk_coverage`: error rate when the model answers only its most confident cases.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.covariance import LedoitWolf


def _conformal_quantile(scores: np.ndarray, level: float) -> float:
    """The smallest score that a new one stays under with probability >= level; inf if there are too few."""
    rank = int(np.ceil((len(scores) + 1) * level))
    return float(np.sort(scores)[rank - 1]) if rank <= len(scores) else float("inf")


# ---------------------------------------------------------------- which task, or none

@dataclass
class ImageRouter:
    """One Gaussian per task on the image features. A score of 1 is the limit of what the task's own
    validation images look like: above it for every task, the image is rejected."""

    tasks: list[str]
    means: np.ndarray        # (T, D)
    precisions: np.ndarray   # (T, D, D)
    limits: np.ndarray       # (T,)

    @classmethod
    def fit(cls, train: Mapping[str, np.ndarray], val: Mapping[str, np.ndarray], keep: float = 0.95) -> "ImageRouter":
        """`keep`: share of each task's own images that must be accepted."""
        tasks = list(train)
        fitted = [LedoitWolf().fit(train[t]) for t in tasks]    # shrinkage: D can exceed the number of images
        router = cls(tasks, np.stack([f.location_ for f in fitted]).astype(np.float32),
                     np.stack([f.precision_ for f in fitted]).astype(np.float32), np.ones(len(tasks), np.float32))
        limits = [_conformal_quantile(router.scores(val[t])[:, i], keep) for i, t in enumerate(tasks)]
        if not np.isfinite(limits).all():
            raise ValueError(f"too few validation images to accept {keep:.0%} of each task")
        router.limits = np.array(limits, np.float32)
        return router

    def scores(self, features: np.ndarray) -> np.ndarray:
        """(N, T): distance to each task divided by the task's limit."""
        delta = np.asarray(features, np.float32)[:, None] - self.means[None]
        squared = np.einsum("ntd,tde,nte->nt", delta, self.precisions, delta, optimize=True)
        return np.sqrt(np.maximum(squared, 0)) / self.limits

    def route(self, features: np.ndarray) -> list[str | None]:
        scores = self.scores(features)
        return [self.tasks[k] if row[k] <= 1 else None for row, k in zip(scores, scores.argmin(1))]

    def state(self) -> dict[str, np.ndarray]:
        return {"router_tasks": np.array(self.tasks), "router_means": self.means,
                "router_precisions": self.precisions, "router_limits": self.limits}

    @classmethod
    def from_state(cls, state: Mapping[str, np.ndarray]) -> "ImageRouter":
        return cls([str(t) for t in state["router_tasks"]], state["router_means"],
                   state["router_precisions"], state["router_limits"])


# ---------------------------------------------------------------- honest probabilities

def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """The T that minimises the cross-entropy of softmax(logits / T). It never changes the predicted class."""
    rows = np.arange(len(labels))
    result = minimize_scalar(lambda t: -log_softmax(logits / np.exp(t), axis=1)[rows, labels].mean(),
                             bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(result.x))


def calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error: mean gap between confidence and accuracy, over confidence bins."""
    confidence, correct = probs.max(1), probs.argmax(1) == labels
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(confidence[bins == b].mean() - correct[bins == b].mean()) * (bins == b).mean()
                     for b in np.unique(bins)))


# ---------------------------------------------------------------- the list of possible diagnoses

def label_thresholds(probs: np.ndarray, targets: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Per label, the lowest probability at which it stays possible. `targets` is 0/1 with the shape of
    `probs` (one-hot for a single-label task). A label with too few positives gets 0: never ruled out."""
    limits = [_conformal_quantile(1 - probs[targets[:, k] > 0, k], 1 - alpha) for k in range(probs.shape[1])]
    return np.array([0.0 if np.isinf(limit) else 1 - limit for limit in limits])


def possible_labels(probs: np.ndarray, thresholds: np.ndarray, at_least_one: bool = False) -> np.ndarray:
    """(N, K) booleans. `at_least_one` (single-label tasks) also keeps the most likely class."""
    keep = probs >= thresholds - 1e-12
    if at_least_one:
        keep[np.arange(len(probs)), probs.argmax(1)] = True
    return keep


# ---------------------------------------------------------------- answering only when sure

def risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Answer the k most confident images, for every k: (share answered, error rate among them)."""
    order = np.argsort(-np.asarray(confidence), kind="stable")
    n = np.arange(1, len(order) + 1)
    return n / len(order), np.cumsum(1 - np.asarray(correct, float)[order]) / n
