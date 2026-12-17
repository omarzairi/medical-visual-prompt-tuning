import pandas as pd
import pytest
import torch

from data import build_dataset
from data.common import build_transforms
from data.chestxray_loader import (
    CHEST_CLASSES, ChestXray14Dataset, load_metadata, make_patient_split, parse_labels,
    read_official_test_ids, resize_dataset, subsample_patients, write_split_csv,
)

TRANSFORM = build_transforms(32, (0.5,) * 3, (0.5,) * 3, train=False)
N_IMAGES = 90  # 30 patients x 3 images (tests/conftest.py)


def test_parse_labels_is_multi_hot():
    target = parse_labels("Effusion|Mass")
    assert target.dtype.name == "float32" and target.shape == (14,)
    assert target.sum() == 2
    assert target[CHEST_CLASSES.index("Effusion")] == 1 and target[CHEST_CLASSES.index("Mass")] == 1


def test_no_finding_is_all_zeros():
    assert parse_labels("No Finding").sum() == 0


def test_unknown_label_fails_loudly():
    with pytest.raises(ValueError, match="Pneumonnia"):
        parse_labels("Pneumonnia")


def test_metadata_finds_images_in_every_folder(fake_chest_root):
    df = load_metadata(fake_chest_root)
    assert len(df) == N_IMAGES
    assert df["path"].map(lambda p: p.exists()).all()


def test_missing_root_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m data.download_datasets"):
        load_metadata(tmp_path)


def test_missing_images_are_dropped_with_a_warning(fake_chest_root):
    next(fake_chest_root.rglob("*.png")).unlink()
    with pytest.warns(UserWarning, match="1 of 90"):
        assert len(load_metadata(fake_chest_root)) == N_IMAGES - 1


def test_official_test_list_is_the_test_set(fake_chest_root):
    test_ids = read_official_test_ids(fake_chest_root)
    df = make_patient_split(load_metadata(fake_chest_root), test_ids, seed=0)
    assert set(df.loc[df["split"] == "test", "image_id"]) == test_ids


@pytest.mark.parametrize("root", ["fake_chest_root", "fake_chest_sample_root"])
def test_no_patient_in_two_splits(root, request):
    root = request.getfixturevalue(root)
    df = make_patient_split(load_metadata(root), read_official_test_ids(root), seed=0)
    assert df.groupby("patient_id")["split"].nunique().max() == 1
    assert set(df["split"]) == {"train", "val", "test"}


def test_split_is_deterministic(fake_chest_sample_root):
    meta = load_metadata(fake_chest_sample_root)
    assert make_patient_split(meta, seed=3)["split"].tolist() == make_patient_split(meta, seed=3)["split"].tolist()


def test_subsample_keeps_whole_patients(fake_chest_root):
    meta = load_metadata(fake_chest_root)
    sub = subsample_patients(meta, max_images=31, seed=0)
    assert len(sub) == 30                                     # 10 whole patients of 3 images
    assert len(meta[meta["patient_id"].isin(sub["patient_id"])]) == len(sub)


def test_item_contract(fake_chest_root):
    x, y, task_id = ChestXray14Dataset(fake_chest_root, "train", TRANSFORM)[0]
    assert x.shape == (3, 32, 32) and x.dtype == torch.float32
    assert y.shape == (14,) and y.dtype == torch.float32
    assert set(y.unique().tolist()) <= {0.0, 1.0}
    assert task_id == 0


def test_splits_partition_the_metadata(fake_chest_root):
    sizes = [len(ChestXray14Dataset(fake_chest_root, s, TRANSFORM)) for s in ("train", "val", "test")]
    assert sum(sizes) == N_IMAGES and min(sizes) > 0


def test_split_csv_fixes_the_subset(fake_chest_root, tmp_path):
    csv = write_split_csv(fake_chest_root, tmp_path / "split.csv", seed=0, max_images=45)
    saved = pd.read_csv(csv)
    assert list(saved.columns) == ["image_id", "patient_id", "labels", "split"]
    total = sum(len(ChestXray14Dataset(fake_chest_root, s, TRANSFORM, split_csv=csv)) for s in ("train", "val", "test"))
    assert total == len(saved) <= 45


def test_split_csv_that_does_not_match_the_data_fails_loudly(fake_chest_root, tmp_path):
    csv = tmp_path / "other.csv"
    pd.DataFrame({"image_id": ["99999999_000.png"], "split": ["train"]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="does not match"):
        ChestXray14Dataset(fake_chest_root, "train", TRANSFORM, split_csv=csv)


def test_resized_copy_is_a_valid_root(fake_chest_root, tmp_path):
    out = resize_dataset(fake_chest_root, tmp_path / "resized", size=8)
    assert ChestXray14Dataset(out, "test", None)[0][0].size == (8, 8)
    assert read_official_test_ids(out) == read_official_test_ids(fake_chest_root)


def test_build_dataset_dispatches_to_chestxray(fake_chest_root):
    assert build_dataset("chestxray14", fake_chest_root, "test", TRANSFORM)[0][2] == 0