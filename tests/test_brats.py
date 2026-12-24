"""BraTS2020 loader, on tiny synthetic NIfTI volumes laid out like the Kaggle copy."""

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from data import brats_loader, build_dataset
from data.brats_loader import (
    BraTS2020SliceDataset, balance_slices, find_patients, label_from_counts, load_index,
    make_patient_split, normalise_volume, preprocess, region_counts, write_split_csv,
)
from data.common import build_transforms
from experiments.xai_brats import score_slices, tumour_slices
from models import build_model

SIZE, DEPTH = 16, 10
PATIENTS = [f"BraTS20_Training_{k:03d}" for k in range(1, 9)]
BRAIN_SLICES = set(range(1, DEPTH - 1))     # z=0 and z=DEPTH-1 hold no brain
EXPECTED_LABEL = {3: 3, 4: 1, 5: 3}         # z -> most severe region present; other brain slices: no tumour
TRAINING_DIR = Path("BraTS2020_TrainingData", "MICCAI_BraTS2020_TrainingData")
TRANSFORM = build_transforms(SIZE, (0.5,) * 3, (0.5,) * 3, train=False)
TRANSFORM_32 = build_transforms(32, (0.5,) * 3, (0.5,) * 3, train=False)


def _volumes(rng: np.random.Generator) -> dict[str, np.ndarray]:
    shape = (SIZE, SIZE, DEPTH)
    seg = np.zeros(shape, dtype=np.uint8)
    seg[4:8, 4:8, 3], seg[9:11, 9:11, 3] = 2, 4     # edema 16 px + enhancing 4 px    -> 3
    seg[4:7, 4:7, 4], seg[9:11, 9:11, 4] = 1, 2     # necrotic 9 px + edema 4 px      -> 1
    seg[4:8, 4:8, 5], seg[9, 9, 5] = 4, 1           # enhancing 16 px + necrotic 1 px -> 3
    brain = np.zeros(shape, dtype=bool)
    brain[2:14, 2:14, 1:DEPTH - 1] = True
    volumes = {m: np.where(brain, rng.uniform(50, 150, shape), 0).astype(np.float32)
               for m in ("flair", "t1", "t1ce", "t2")}
    volumes["flair"][seg > 0] = 1000.0              # bright tumour: lets a test check image/mask alignment
    return {**volumes, "seg": seg}


def _write_patient(folder: Path, rng: np.random.Generator) -> None:
    folder.mkdir(parents=True)
    for kind, volume in _volumes(rng).items():
        nib.save(nib.Nifti1Image(volume, np.eye(4)), folder / f"{folder.name}_{kind}.nii")


def write_raw(root: Path, patients=PATIENTS) -> Path:
    rng = np.random.default_rng(0)
    for patient in patients:
        _write_patient(root / TRAINING_DIR / patient, rng)
    return root


@pytest.fixture(scope="module")
def raw_root(tmp_path_factory) -> Path:
    return write_raw(tmp_path_factory.mktemp("brats_raw"))


@pytest.fixture(scope="module")
def processed_root(raw_root, tmp_path_factory) -> Path:
    return preprocess(raw_root, tmp_path_factory.mktemp("brats_processed"))


def all_slices(root, **kwargs) -> pd.DataFrame:
    return pd.concat([BraTS2020SliceDataset(root, s, None, **kwargs).df for s in ("train", "val", "test")])


# ---------------------------------------------------------------- labels

def test_label_is_the_most_severe_region_present():
    assert label_from_counts(0, 0, 0) == 0
    assert label_from_counts(0, 1000, 0) == 2       # edema only
    assert label_from_counts(5, 1000, 0) == 1       # a necrotic core outranks any amount of edema
    assert label_from_counts(900, 1000, 1) == 3     # enhancing tumour outranks both
    assert label_from_counts(5, 0, 0) == 1


def test_region_counts_map_mask_values_1_2_4():
    mask = np.array([[0, 1, 2], [2, 4, 4], [4, 0, 0]], dtype=np.uint8)
    assert region_counts(mask) == {"n_ncr": 1, "n_ed": 2, "n_et": 3}


# ---------------------------------------------------------------- preprocessing

def test_normalise_volume_keeps_background_at_zero():
    rng = np.random.default_rng(0)
    volume = np.zeros((8, 8, 4), dtype=np.float32)
    brain = np.zeros_like(volume, dtype=bool)
    brain[2:6, 2:6] = True
    volume[brain] = rng.normal(100, 10, brain.sum())
    volume[2, 2, 0] = 10_000                        # outlier, clipped to the top value
    out = normalise_volume(volume, brain)
    assert out.dtype == np.uint8
    assert (out[~brain] == 0).all()
    assert out[brain].min() >= 1 and out[2, 2, 0] == 255


def test_index_drops_slices_without_brain_and_stores_counts(processed_root):
    index = load_index(processed_root)
    assert list(index.columns) == ["slice_id", "patient_id", "z", "n_ncr", "n_ed", "n_et"]
    assert len(index) == len(PATIENTS) * len(BRAIN_SLICES)
    assert index.groupby("patient_id")["z"].apply(set).eq(BRAIN_SLICES).all()
    row = index[(index["patient_id"] == PATIENTS[0]) & (index["z"] == 3)].iloc[0]
    assert (row["n_ncr"], row["n_ed"], row["n_et"]) == (0, 16, 4)
    for name in index["slice_id"]:
        assert (processed_root / "images" / f"{name}.png").exists()
        assert (processed_root / "masks" / f"{name}.png").exists()


def test_preprocess_is_done_once(processed_root, tmp_path):
    assert preprocess(tmp_path / "raw_not_needed", processed_root) == processed_root


def test_unreadable_patient_is_skipped_with_a_warning(tmp_path):
    root = write_raw(tmp_path / "raw", PATIENTS[:2])
    seg_path = root / TRAINING_DIR / PATIENTS[0] / f"{PATIENTS[0]}_seg.nii"
    seg = np.asarray(nib.load(seg_path).dataobj).copy()
    seg[0, 0, 0] = 3                                # BraTS masks have no label 3
    nib.save(nib.Nifti1Image(seg, np.eye(4)), seg_path)
    with pytest.warns(UserWarning, match="unexpected mask values"):
        out = preprocess(root, tmp_path / "out")
    assert set(load_index(out)["patient_id"]) == {PATIENTS[1]}


def test_kaggle_copy_quirks(tmp_path):
    root = write_raw(tmp_path / "raw", PATIENTS[:3])
    first = root / TRAINING_DIR / PATIENTS[0]
    (first / f"{PATIENTS[0]}_seg.nii").rename(first / "W39_1998.09.19_Segm.nii")   # like Training_355
    (root / TRAINING_DIR / PATIENTS[1] / f"{PATIENTS[1]}_t2.nii").unlink()
    validation = root / "BraTS2020_ValidationData" / "BraTS20_Validation_001"
    _write_patient(validation, np.random.default_rng(1))
    (validation / "BraTS20_Validation_001_seg.nii").unlink()                         # no mask, as on Kaggle
    with pytest.warns(UserWarning) as record:
        patients = find_patients(root)
    messages = " | ".join(str(w.message) for w in record)
    assert "W39_1998.09.19_Segm.nii" in messages
    assert f"{PATIENTS[1]} (no t2)" in messages
    assert "BraTS20_Validation_001" in messages
    assert patients["patient_id"].tolist() == [PATIENTS[0], PATIENTS[2]]
    assert patients.loc[0, "seg"].name == "W39_1998.09.19_Segm.nii"


def test_missing_data_messages(raw_root, tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m data.download_datasets"):
        find_patients(tmp_path)
    with pytest.raises(FileNotFoundError, match="python -m data.download_datasets"):
        load_index(tmp_path)
    with pytest.raises(FileNotFoundError, match="raw NIfTI volumes"):
        build_dataset("brats2020", raw_root, "train", TRANSFORM)


# ---------------------------------------------------------------- dataset

def test_item_contract(processed_root):
    dataset = BraTS2020SliceDataset(processed_root, "train", TRANSFORM_32)
    x, y, task_id = dataset[0]
    assert x.shape == (3, 32, 32) and x.dtype == torch.float32
    assert y.shape == () and y.dtype == torch.long and 0 <= int(y) < 4
    assert task_id == 1


def test_labels_property_matches_the_items(processed_root):
    dataset = BraTS2020SliceDataset(processed_root, "train", TRANSFORM)
    assert dataset.labels == [int(dataset[i][1]) for i in range(len(dataset))]


def test_slice_label_is_the_most_severe_region_present(processed_root):
    df = all_slices(processed_root, balance=False)
    assert len(df) == len(PATIENTS) * len(BRAIN_SLICES)
    assert (df["label"] == df["z"].map(lambda z: EXPECTED_LABEL.get(z, 0))).all()


def test_changing_the_rule_needs_no_reprocessing(processed_root, monkeypatch):
    monkeypatch.setattr(brats_loader, "label_from_counts", lambda *counts: int(sum(counts) > 0))
    assert set(BraTS2020SliceDataset(processed_root, "train", None).labels) == {0, 1}


def test_no_patient_in_two_splits(processed_root):
    patients = {s: set(BraTS2020SliceDataset(processed_root, s, None).df["patient_id"])
                for s in ("train", "val", "test")}
    assert all(patients.values())
    assert not (patients["train"] & patients["val"] or patients["train"] & patients["test"]
                or patients["val"] & patients["test"])
    assert set.union(*patients.values()) == set(PATIENTS)


def test_split_is_seeded_and_order_free():
    assert make_patient_split(PATIENTS, seed=3).equals(make_patient_split(PATIENTS[::-1], seed=3))


def test_tumour_and_no_tumour_slices_are_balanced(processed_root):
    for split in ("train", "val", "test"):
        labels = np.array(BraTS2020SliceDataset(processed_root, split, None).labels)
        assert (labels > 0).sum() == (labels == 0).sum() > 0


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_run_seed_does_not_change_the_slices(processed_root, split):
    slices = [build_dataset("brats2020", processed_root, split, None, seed=seed).df["slice_id"].tolist()
              for seed in (42, 43)]
    assert slices[0] == slices[1] and slices[0]


def test_balance_keeps_all_slices_when_no_tumour_is_rarer():
    df = pd.DataFrame({"patient_id": "p", "z": range(4), "n_ncr": [0, 1, 1, 1], "n_ed": 0, "n_et": 0})
    assert len(balance_slices(df)) == 4


def test_mask_matches_its_slice(processed_root):
    dataset = BraTS2020SliceDataset(processed_root, "test", TRANSFORM)
    for i in range(len(dataset)):
        mask = dataset.mask(i)
        stored = Image.open(processed_root / "images" / f"{dataset.df.at[i, 'slice_id']}.png")
        assert mask.shape == (stored.height, stored.width) == (SIZE, SIZE)
        row = dataset.df.iloc[i]
        assert (mask > 0).sum() == row["n_ncr"] + row["n_ed"] + row["n_et"]
        if mask.any():                                  # the bright FLAIR tumour sits exactly on the mask
            flair = dataset[i][0][0]
            assert flair[torch.as_tensor(mask > 0)].min() > flair[torch.as_tensor(mask == 0)].max()


def test_frozen_split_csv(processed_root, tmp_path):
    csv = write_split_csv(processed_root, tmp_path / "brats2020_split.csv", seed=0)
    frozen = pd.read_csv(csv)
    assert list(frozen.columns) == ["patient_id", "split"] and len(frozen) == len(PATIENTS)
    for split in ("train", "val", "test"):
        dataset = BraTS2020SliceDataset(processed_root, split, None, split_csv=csv)
        assert set(dataset.df["patient_id"]) == set(frozen.loc[frozen["split"] == split, "patient_id"])


def test_split_csv_that_does_not_match_the_data_fails_loudly(processed_root, tmp_path):
    csv = tmp_path / "other.csv"
    pd.DataFrame({"patient_id": [PATIENTS[0]], "split": ["train"]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="does not match"):
        BraTS2020SliceDataset(processed_root, "train", None, split_csv=csv)


def test_build_dataset_dispatches_to_brats(processed_root):
    assert build_dataset("brats2020", processed_root, "test", TRANSFORM)[0][2] == 1


def test_works_with_the_h3_script(processed_root):
    dataset = BraTS2020SliceDataset(processed_root, "test", TRANSFORM_32)
    indices = tumour_slices(dataset, None)
    assert indices == [i for i, label in enumerate(dataset.labels) if label != 0]
    torch.manual_seed(0)
    model = build_model("linear_probe", "vit_tiny_patch16_224", False, 32, (14, 4, 7), 2).eval()
    scores = score_slices({"probe": model}, dataset, indices[:2])
    assert len(scores) == 2
    assert scores[["rollout_overlap", "gradcam_overlap"]].apply(lambda s: s.between(0, 1)).all().all()
