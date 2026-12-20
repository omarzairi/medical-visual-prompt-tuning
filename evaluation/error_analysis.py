"""Error analysis of a finished run: where each task's model goes wrong.

Reads the `test_predictions.npz` that `training.train` writes next to `results.json`
(`<task>_logits`, `<task>_labels`, rows in test-set order) and gives, per task:

- a confusion matrix (multi-class: true class x predicted class; ChestX-ray14: one 2x2 table per label)
- a per-class report: support, precision, recall, F1, one-vs-rest AUC
- the failure cases: the most confident mistakes first. `index` is the row in the test split,
  so `build_dataset(task, root, "test", transform)[index]` gives the image back.

    python -m experiments.error_analysis runs/<run_name>
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # files only, works on Kaggle and headless CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.metrics import confusion_matrix, multilabel_confusion_matrix, precision_recall_fscore_support, roc_auc_score

from data.brats_loader import BRATS_CLASSES
from data.chestxray_loader import CHEST_CLASSES
from data.common import TASKS
from data.ham10000_loader import HAM_CLASSES

CLASS_NAMES: dict[str, Sequence[str]] = {
    "chestxray14": CHEST_CLASSES,
    "brats2020": BRATS_CLASSES,
    "ham10000": HAM_CLASSES,
}
PREDICTIONS_FILE = "test_predictions.npz"


def _probs(logits: np.ndarray, multilabel: bool) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    return expit(logits) if multilabel else softmax(logits, axis=1)


def confusion(logits, labels, multilabel: bool) -> np.ndarray:
    """Multi-class: (K, K) counts, rows = true class, columns = predicted class.
    Multi-label: (L, 2, 2), one `[[tn, fp], [fn, tp]]` table per label at threshold 0.5."""
    probs = _probs(logits, multilabel)
    labels = np.asarray(labels).astype(int)
    if multilabel:
        return multilabel_confusion_matrix(labels, (probs >= 0.5).astype(int))
    return confusion_matrix(labels, probs.argmax(axis=1), labels=range(probs.shape[1]))


def per_class_report(logits, labels, class_names: Sequence[str], multilabel: bool) -> pd.DataFrame:
    probs = _probs(logits, multilabel)
    labels = np.asarray(labels).astype(int)
    n = probs.shape[1]
    if multilabel:
        targets, preds = labels, (probs >= 0.5).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(targets, preds, average=None, zero_division=0)
        support = targets.sum(axis=0)
    else:
        targets = np.eye(n, dtype=int)[labels]
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, probs.argmax(axis=1), labels=range(n), average=None, zero_division=0)
    auc = [roc_auc_score(targets[:, c], probs[:, c]) if 0 < targets[:, c].sum() < len(targets) else np.nan
           for c in range(n)]
    return pd.DataFrame({"class": list(class_names), "support": support, "precision": precision,
                         "recall": recall, "f1": f1, "auc": auc})


def failure_cases(logits, labels, class_names: Sequence[str], multilabel: bool, k: int = 20) -> pd.DataFrame:
    """The `k` most confident mistakes.

    Multi-class: wrong predictions sorted by the probability of the predicted class.
    Multi-label: wrong (image, label) decisions sorted by how far the probability is from the truth.
    """
    probs = _probs(logits, multilabel)
    labels = np.asarray(labels).astype(int)
    names = np.asarray(class_names)
    if multilabel:
        rows, cols = np.nonzero((probs >= 0.5).astype(int) != labels)
        error = np.abs(probs[rows, cols] - labels[rows, cols])
        order = np.argsort(-error, kind="stable")[:k]
        return pd.DataFrame({"index": rows[order], "label": names[cols[order]], "true": labels[rows, cols][order],
                             "prob": probs[rows, cols][order]})
    preds = probs.argmax(axis=1)
    wrong = np.nonzero(preds != labels)[0]
    confidence = probs[wrong, preds[wrong]]
    order = np.argsort(-confidence, kind="stable")[:k]
    idx = wrong[order]
    return pd.DataFrame({"index": idx, "true": names[labels[idx]], "pred": names[preds[idx]],
                         "confidence": confidence[order], "true_class_prob": probs[idx, labels[idx]]})


def plot_confusion(matrix: np.ndarray, class_names: Sequence[str], title: str) -> plt.Figure:
    """Multi-class confusion matrix, rows normalised to recall, with the counts written in each cell."""
    counts = np.asarray(matrix)
    rates = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    size = 1.0 + 0.6 * len(class_names)
    fig, ax = plt.subplots(figsize=(size + 1.5, size))
    image = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            ax.text(j, i, str(counts[i, j]), ha="center", va="center",
                    color="white" if rates[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, label="share of the true class")
    fig.tight_layout()
    return fig


def plot_label_errors(tables: np.ndarray, class_names: Sequence[str], title: str) -> plt.Figure:
    """Multi-label: false negatives and false positives per label (the 2x2 tables, side by side)."""
    fn, fp = tables[:, 1, 0], tables[:, 0, 1]
    y = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(class_names) + 1.5))
    ax.barh(y - 0.2, fn, height=0.4, label="missed (false negative)")
    ax.barh(y + 0.2, fp, height=0.4, label="false alarm (false positive)")
    ax.set_yticks(y, class_names)
    ax.invert_yaxis()
    ax.set_xlabel("test images")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    return fig


def analyse_run(run_dir: str | Path, out_dir: str | Path | None = None, top: int = 20) -> dict[str, dict]:
    """Write `<task>_confusion.png`, `<task>_per_class.csv` and `<task>_failures.csv` for every task of
    the run into `out_dir` (default `<run_dir>/error_analysis`). Returns a short summary per task."""
    run_dir = Path(run_dir)
    out = Path(out_dir) if out_dir is not None else run_dir / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    with np.load(run_dir / PREDICTIONS_FILE) as saved:
        for name, task in TASKS.items():
            if f"{name}_logits" not in saved:
                continue
            logits, labels = saved[f"{name}_logits"], saved[f"{name}_labels"]
            names = CLASS_NAMES[name]
            matrix = confusion(logits, labels, task.multilabel)
            plot = plot_label_errors if task.multilabel else plot_confusion
            fig = plot(matrix, names, f"{name}: {run_dir.name}")
            fig.savefig(out / f"{name}_confusion.png", dpi=150)
            plt.close(fig)
            report = per_class_report(logits, labels, names, task.multilabel)
            report.to_csv(out / f"{name}_per_class.csv", index=False)
            failures = failure_cases(logits, labels, names, task.multilabel, k=top)
            failures.to_csv(out / f"{name}_failures.csv", index=False)
            worst = report.sort_values("f1").iloc[0]
            summary[name] = {"n_test": len(labels), "n_failures_listed": len(failures),
                             "worst_class": worst["class"], "worst_f1": float(worst["f1"])}
    return summary
