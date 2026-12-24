from collections import Counter

import pytest
import torch
from torch.utils.data import Dataset

from data.few_shot import few_shot_indices, few_shot_subset


class _Labelled(Dataset):
    def __init__(self, labels):
        self._labels = list(labels)

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, i):
        return torch.zeros(1), self._labels[i], 0

    @property
    def labels(self):
        return self._labels


class _Unlabelled(Dataset):
    def __len__(self):
        return 200

    def __getitem__(self, i):
        return torch.zeros(1), torch.zeros(14), 0


def test_few_shot_keeps_the_class_shares_and_every_class():
    labels = [0] * 90 + [1] * 9 + [2] * 1
    kept = Counter(labels[i] for i in few_shot_indices(labels, len(labels), 0.1, seed=0))
    assert kept == {0: 9, 1: 1, 2: 1}  # the rare classes keep at least one image


def test_few_shot_is_the_same_subset_for_the_same_seed():
    labels = [i % 7 for i in range(700)]
    first = few_shot_indices(labels, 700, 0.1, seed=42)
    assert first == few_shot_indices(labels, 700, 0.1, seed=42)
    assert first != few_shot_indices(labels, 700, 0.1, seed=43)
    assert first == sorted(set(first))


def test_full_fraction_keeps_everything():
    assert few_shot_indices([0, 1, 1, 2], 4, 1.0, seed=0) == [0, 1, 2, 3]


def test_without_labels_the_subset_is_drawn_at_random():
    kept = few_shot_indices(None, 200, 0.05, seed=0)
    assert len(kept) == 10 and kept == sorted(set(kept)) and 0 <= kept[0] and kept[-1] < 200


@pytest.mark.parametrize("fraction", [0.0, -0.5, 1.5])
def test_fraction_outside_zero_one_is_an_error(fraction):
    with pytest.raises(ValueError, match="fraction"):
        few_shot_indices([0, 1], 2, fraction, seed=0)


def test_subset_keeps_the_labels_of_the_kept_items():
    ds = _Labelled([0] * 90 + [1] * 10)
    sub = few_shot_subset(ds, 0.1, seed=0)
    assert len(sub) == 10
    assert sub.labels == [ds.labels[i] for i in sub.indices]
    assert Counter(sub.labels) == {0: 9, 1: 1}


def test_subset_of_a_multilabel_dataset_has_no_labels():
    sub = few_shot_subset(_Unlabelled(), 0.1, seed=0)
    assert len(sub) == 20
    assert not hasattr(sub, "labels")  # train.py then skips class weights, as for the full dataset


def test_full_fraction_returns_the_dataset_itself():
    ds = _Labelled([0, 1])
    assert few_shot_subset(ds, 1.0, seed=0) is ds
