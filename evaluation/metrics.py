"""Metrics shared by every method, so all four adaptation methods are measured the same way.

- multi-class tasks (BraTS2020, HAM10000): accuracy, balanced accuracy, macro-F1, macro one-vs-rest AUC
- multi-label task (ChestX-ray14): mean AUC over the 14 labels, macro-F1 at threshold 0.5, label accuracy
- efficiency: trainable / total parameters, wall time, peak GPU memory

AUC is undefined for a class that never (or always) occurs in the labels: such classes are skipped,
and the result is NaN only if no class can be scored. Small validation splits hit this often.
"""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from scipy.special import expit, softmax
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def _mean_auc(scores: np.ndarray, targets: np.ndarray) -> float:
    """Mean AUC over columns whose binary target has both a positive and a negative."""
    aucs = [roc_auc_score(targets[:, c], scores[:, c])
            for c in range(targets.shape[1]) if 0 < targets[:, c].sum() < len(targets)]
    return float(np.mean(aucs)) if aucs else math.nan


def classification_metrics(logits, labels, multilabel: bool) -> dict[str, float]:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    if multilabel:
        targets = labels.astype(int)
        probs = expit(logits)
        preds = (probs >= 0.5).astype(int)
        return {
            "mean_auc": _mean_auc(probs, targets),
            "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
            "accuracy": float((preds == targets).mean()),
        }
    labels = labels.astype(int)
    probs = softmax(logits, axis=1)
    preds = probs.argmax(axis=1)
    present = np.unique(labels)
    with warnings.catch_warnings():  # "y_pred contains classes not in y_true" is expected on small splits
        warnings.simplefilter("ignore", UserWarning)
        balanced = float(balanced_accuracy_score(labels, preds))
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": balanced,
        "macro_f1": float(f1_score(labels, preds, labels=present, average="macro", zero_division=0)),
        "auc": _mean_auc(probs, np.eye(logits.shape[1], dtype=int)[labels]),
    }


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable": trainable, "total": total, "trainable_pct": 100.0 * trainable / max(total, 1)}


class EfficiencyMeter:
    """`with EfficiencyMeter() as m: ...` then read `m.seconds` and `m.peak_gpu_mb` (None without CUDA)."""

    def __enter__(self) -> "EfficiencyMeter":
        self.seconds = 0.0
        self.peak_gpu_mb = None
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.seconds = time.perf_counter() - self._start
        if torch.cuda.is_available():
            self.peak_gpu_mb = torch.cuda.max_memory_allocated() / 2**20
