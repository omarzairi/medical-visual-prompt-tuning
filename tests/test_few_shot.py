"""Few-shot subsets (train_fraction): whole groups, nested, seed-free, train split only."""

import warnings

import numpy as np
import pytest
import torch

from data.chestxray_loader import ChestXray14Dataset
from data.common import get_task
from data.few_shot import FEW_SHOT_SEED, few_shot_subset, kept_groups
from data.ham10000_loader import build_ham10000, class_weights
from training import train
from training.config import load_config
from training.engine import compute_loss

HAM_LP = "configs/ham10000_linear_probe.yaml"
GROUPS = [f"p{k:03d}" for k in range(200)]


def test_kept_groups_are_nested_and_at_least_one():
    small, medium, full = (kept_groups(GROUPS, f) for f in (0.01, 0.1, 1.0))
    assert (len(small), len(medium), len(full)) == (2, 20, 200)
    assert small < medium < full
    assert len(kept_groups(GROUPS[:5], 0.01)) == 1


def test_kept_groups_ignore_order_and_duplicates():
    assert kept_groups(GROUPS[::-1] + GROUPS, 0.1) == kept_groups(GROUPS, 0.1, seed=FEW_SHOT_SEED)


@pytest.mark.parametrize("fraction", [0, -0.5, 1.5])
def test_bad_fraction_fails(fraction):
    with pytest.raises(ValueError, match="train_fraction"):
        kept_groups(GROUPS, fraction)


def test_full_fraction_returns_the_dataset_itself(fake_ham_root):
    train_set = build_ham10000(fake_ham_root, "train", None)
    assert few_shot_subset(train_set, "ham10000", 1.0) is train_set


def test_ham_subset_keeps_whole_lesions(fake_ham_root):
    train_set = build_ham10000(fake_ham_root, "train", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # a missing class is fine here
        subset = few_shot_subset(train_set, "ham10000", 0.3)
    kept = train_set.df.iloc[subset.indices]
    assert 0 < len(subset) < len(train_set)
    full_sizes = train_set.df.groupby("lesion_id").size()
    assert (kept.groupby("lesion_id").size() == full_sizes[kept["lesion_id"].unique()]).all()
    assert subset.labels == kept["label"].astype(int).tolist()
    assert subset.labels == [int(subset[i][1]) for i in range(len(subset))]


def test_chest_subset_keeps_whole_patients(fake_chest_root):
    train_set = ChestXray14Dataset(fake_chest_root, "train", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        subset = few_shot_subset(train_set, "chestxray14", 0.25)
    kept = train_set.df.iloc[subset.indices]
    assert set(train_set.df[train_set.df["patient_id"].isin(kept["patient_id"])].index) == set(subset.indices)


def test_missing_class_is_reported(fake_ham_root):
    train_set = build_ham10000(fake_ham_root, "train", None)
    with pytest.warns(UserWarning, match="no training example of"):
        few_shot_subset(train_set, "ham10000", 0.01)    # a single lesion: one class out of seven


def test_absent_class_does_not_distort_the_loss():
    """An absent class gets a weight, which rescales all weights; the weighted mean loss cancels the scale."""
    labels = [0, 0, 0, 0, 1, 2, 2]                                     # class 3 absent from the subset
    with_absent, present_only = class_weights(labels, 4), class_weights(labels, 3)
    torch.testing.assert_close(with_absent[:3] / with_absent[:3].sum(), present_only / present_only.sum())
    logits, y = torch.randn(7, 4, generator=torch.Generator().manual_seed(0)), torch.tensor(labels)
    task = get_task("brats2020")
    torch.testing.assert_close(compute_loss(logits, y, task, with_absent),
                               compute_loss(logits, y, task, torch.cat([present_only, torch.tensor([9.0])])))


def test_config_key():
    assert load_config(HAM_LP).train_fraction == 1.0
    assert load_config(HAM_LP, ["train_fraction=1e-1"]).train_fraction == 0.1
    with pytest.raises(ValueError, match="train_fraction"):
        load_config(HAM_LP, ["train_fraction=0"])


def test_e2e_few_shot_keeps_val_and_test_complete(fake_ham_root, tmp_path):
    args = ["--config", HAM_LP, "--set", "backbone=vit_tiny_patch16_224", "pretrained=false", "image_size=32",
            "batch_size=8", "num_workers=0", "splits_dir=null", "epochs=1", "max_steps_per_epoch=3",
            "train_fraction=0.1", "run_name=fs", f"output_dir={tmp_path.as_posix()}",
            f"data_root.ham10000={fake_ham_root.as_posix()}"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = train.main(args)
    assert result["config"]["train_fraction"] == 0.1
    with np.load(tmp_path / "fs" / "test_predictions.npz") as predictions:
        assert len(predictions["ham10000_labels"]) == len(build_ham10000(fake_ham_root, "test", None))
