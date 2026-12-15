import pytest
from PIL import Image

from data.common import TASK_BY_ID, TASKS, build_transforms, get_task


def test_registry_matches_subject():
    ordered = sorted(TASKS.values(), key=lambda t: t.task_id)
    assert [(t.name, t.task_id, t.num_classes, t.multilabel) for t in ordered] == [
        ("chestxray14", 0, 14, True),
        ("brats2020", 1, 4, False),
        ("ham10000", 2, 7, False),
    ]


def test_task_by_id_is_consistent():
    assert all(TASK_BY_ID[t.task_id] is t for t in TASKS.values())


def test_get_task_unknown_lists_names():
    with pytest.raises(KeyError, match="ham10000"):
        get_task("ham")


def test_grayscale_becomes_three_channels_at_target_size():
    transform = build_transforms(32, (0.5,) * 3, (0.5,) * 3, train=False)
    assert transform(Image.new("L", (50, 40))).shape == (3, 32, 32)


def test_train_transform_outputs_target_size():
    transform = build_transforms(32, (0.5,) * 3, (0.5,) * 3, train=True)
    assert transform(Image.new("RGB", (64, 48))).shape == (3, 32, 32)
