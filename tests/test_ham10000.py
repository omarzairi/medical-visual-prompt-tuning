import pandas as pd
import pytest
import torch

from data import build_dataset
from data.common import build_transforms
from data.ham10000_loader import (
    HAM_CLASSES,
    build_ham10000,
    class_weights,
    load_metadata,
    make_lesion_split,
    write_split_csv,
)

TRANSFORM = build_transforms(32, (0.5,) * 3, (0.5,) * 3, train=False)


def test_classes_are_the_seven_ham_diagnoses():
    assert HAM_CLASSES == ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")


def test_metadata_rows_not_file_count(fake_ham_root):
    df = load_metadata(fake_ham_root)
    assert len(df) == 140
    assert df["path"].map(lambda p: p.exists()).all()
    assert sorted(df["label"].unique()) == list(range(7))


def test_missing_root_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m data.download_datasets"):
        load_metadata(tmp_path)


def test_split_has_no_lesion_leak(fake_ham_root):
    df = make_lesion_split(load_metadata(fake_ham_root), seed=0)
    assert df.groupby("lesion_id")["split"].nunique().max() == 1
    assert set(df["split"]) == {"train", "val", "test"}


def test_split_is_deterministic(fake_ham_root):
    meta = load_metadata(fake_ham_root)
    a = make_lesion_split(meta, seed=3)["split"].tolist()
    b = make_lesion_split(meta, seed=3)["split"].tolist()
    assert a == b


def test_class_weights_inverse_and_finite():
    w = class_weights([0, 0, 0, 1], num_classes=3)
    assert w[1] > w[0]
    assert torch.isfinite(w).all()
    assert w[2] == w.max()


def test_item_contract(fake_ham_root):
    ds = build_ham10000(fake_ham_root, "train", TRANSFORM)
    x, y, task_id = ds[0]
    assert x.shape == (3, 32, 32) and x.dtype == torch.float32
    assert y.dtype == torch.long and y.ndim == 0
    assert task_id == 2


def test_splits_partition_the_metadata(fake_ham_root):
    sizes = [len(build_ham10000(fake_ham_root, s, TRANSFORM)) for s in ("train", "val", "test")]
    assert sum(sizes) == 140 and min(sizes) > 0


def test_split_csv_is_used_when_present(fake_ham_root, tmp_path):
    csv = tmp_path / "split.csv"
    write_split_csv(fake_ham_root, csv, seed=0)
    saved = pd.read_csv(csv)
    assert list(saved.columns) == ["image_id", "lesion_id", "label", "split"]
    n_val = int((saved["split"] == "val").sum())
    assert len(build_ham10000(fake_ham_root, "val", TRANSFORM, split_csv=csv)) == n_val


def test_split_csv_that_does_not_match_the_data_fails_loudly(fake_ham_root, tmp_path):
    csv = tmp_path / "other.csv"
    pd.DataFrame({"image_id": ["ISIC_9999999"], "lesion_id": ["HAM_x"], "label": [0], "split": ["train"]}).to_csv(csv)
    with pytest.raises(ValueError, match="does not match"):
        build_ham10000(fake_ham_root, "train", TRANSFORM, split_csv=csv)


def test_build_dataset_dispatches_to_ham(fake_ham_root):
    ds = build_dataset("ham10000", fake_ham_root, "test", TRANSFORM)
    assert ds[0][2] == 2


def test_split_csv_can_be_written_from_the_metadata_alone(fake_ham_root, tmp_path):
    """The split only needs HAM10000_metadata.csv, not the 3 GB of images."""
    meta_only = tmp_path / "meta_only"
    meta_only.mkdir()
    (meta_only / "HAM10000_metadata.csv").write_bytes((fake_ham_root / "HAM10000_metadata.csv").read_bytes())
    from_meta = pd.read_csv(write_split_csv(meta_only, tmp_path / "a.csv", seed=0))
    from_images = pd.read_csv(write_split_csv(fake_ham_root, tmp_path / "b.csv", seed=0))
    pd.testing.assert_frame_equal(from_meta, from_images)
