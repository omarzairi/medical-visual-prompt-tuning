import math

import numpy as np
import torch
import torch.nn as nn

from evaluation.metrics import EfficiencyMeter, classification_metrics, count_parameters


def test_perfect_multiclass():
    labels = np.array([0, 1, 2, 1])
    m = classification_metrics(np.eye(3)[labels] * 5, labels, multilabel=False)
    assert m["accuracy"] == 1 and m["balanced_accuracy"] == 1
    assert m["macro_f1"] == 1 and m["auc"] == 1


def test_multiclass_auc_skips_class_absent_from_labels():
    rng = np.random.default_rng(0)
    m = classification_metrics(rng.normal(size=(6, 3)), np.array([0, 1, 0, 1, 0, 1]), multilabel=False)
    assert math.isfinite(m["auc"])


def test_multiclass_auc_nan_when_only_one_class_present():
    m = classification_metrics(np.zeros((3, 3)), np.array([1, 1, 1]), multilabel=False)
    assert math.isnan(m["auc"])


def test_multilabel_keys_and_perfect_scores():
    labels = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    m = classification_metrics((labels * 2 - 1) * 5.0, labels, multilabel=True)
    assert set(m) == {"mean_auc", "macro_f1", "accuracy"}
    assert m["mean_auc"] == 1 and m["macro_f1"] == 1 and m["accuracy"] == 1


def test_multilabel_absent_label_is_skipped():
    labels = np.array([[1, 0], [0, 0], [1, 0], [0, 0]])
    logits = np.array([[3.0, 0.0], [-3.0, 0.0], [3.0, 0.0], [-3.0, 0.0]])
    assert classification_metrics(logits, labels, multilabel=True)["mean_auc"] == 1


def test_multilabel_all_labels_constant_gives_nan():
    labels = np.zeros((4, 3))
    assert math.isnan(classification_metrics(np.zeros((4, 3)), labels, multilabel=True)["mean_auc"])


def test_count_parameters():
    layer = nn.Linear(10, 2)
    layer.bias.requires_grad = False
    p = count_parameters(layer)
    assert p["trainable"] == 20 and p["total"] == 22
    assert abs(p["trainable_pct"] - 100 * 20 / 22) < 1e-9


def test_efficiency_meter_measures_time_and_memory():
    with EfficiencyMeter() as meter:
        sum(range(1000))
    assert meter.seconds >= 0
    if torch.cuda.is_available():
        assert meter.peak_gpu_mb >= 0
    else:
        assert meter.peak_gpu_mb is None
