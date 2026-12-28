"""The committed split files: every task has one, and no patient or lesion is in two splits."""

from pathlib import Path

import pandas as pd
import pytest

from data.few_shot import GROUP_COLUMN

SPLITS_DIR = Path(__file__).resolve().parents[1] / "data" / "splits"


@pytest.mark.parametrize("task, group", GROUP_COLUMN.items())
def test_frozen_split_has_no_leakage(task, group):
    split = pd.read_csv(SPLITS_DIR / f"{task}_split.csv")
    assert set(split["split"]) == {"train", "val", "test"}
    assert (split.groupby(group)["split"].nunique() == 1).all()
    assert not split.iloc[:, 0].duplicated().any()


def test_frozen_chest_split_can_score_every_pathology():
    """mean AUC needs at least one positive of each of the 14 labels in every split."""
    from data.chestxray_loader import CHEST_CLASSES, parse_labels
    split = pd.read_csv(SPLITS_DIR / "chestxray14_split.csv")
    for name, rows in split.groupby("split"):
        positives = sum(parse_labels(labels) for labels in rows["labels"])
        assert (positives > 0).all(), (name, dict(zip(CHEST_CLASSES, positives)))
