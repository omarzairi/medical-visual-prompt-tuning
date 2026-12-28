"""data/prepare_all.py: raw folders of the 3 datasets, wherever they are mounted -> folders ready for training."""

import shutil

import pandas as pd
import pytest
from PIL import Image

from data import build_dataset
from data.chestxray_loader import write_split_csv
from data.prepare_all import find_raw_roots, main, prepare
from test_brats import write_raw


@pytest.fixture
def inputs(tmp_path, fake_ham_root, fake_chest_root):
    """Like /kaggle/input: one folder per attached dataset."""
    root = tmp_path / "input"
    shutil.copytree(fake_ham_root, root / "skin-cancer-mnist-ham10000")
    shutil.copytree(fake_chest_root, root / "data")
    write_raw(root / "brats20-dataset-training-validation")
    return root


def test_finds_each_dataset_by_its_content(inputs):
    roots = find_raw_roots(inputs)
    assert {task: path.relative_to(inputs).parts[0] for task, path in roots.items()} == {
        "chestxray14": "data", "brats2020": "brats20-dataset-training-validation",
        "ham10000": "skin-cancer-mnist-ham10000"}


def test_missing_dataset_names_the_kaggle_slug(inputs):
    shutil.rmtree(inputs / "data")
    with pytest.raises(FileNotFoundError, match="nih-chest-xrays/data"):
        find_raw_roots(inputs)
    assert set(find_raw_roots(inputs, tasks=["ham10000"])) == {"ham10000"}


def test_prepared_folders_can_be_trained_on(inputs, tmp_path):
    split_csv = write_split_csv(inputs / "data", tmp_path / "chest_split.csv", max_images=45)
    roots = prepare(find_raw_roots(inputs), tmp_path / "ready", split_csv)
    ready = list((roots["chestxray14"] / "images").glob("*.png"))
    assert {p.name for p in ready} == set(pd.read_csv(split_csv)["image_id"])     # only the frozen subset
    assert Image.open(ready[0]).size == (224, 224)
    for task, root in roots.items():
        assert len(build_dataset(task, root, "train", None, split_csv if task == "chestxray14" else None)) > 0


def test_main_writes_the_data_root_arguments(inputs, tmp_path, monkeypatch):
    split_csv = write_split_csv(inputs / "data", tmp_path / "chest_split.csv")
    out = tmp_path / "ready"
    main(["--inputs", str(inputs), "--out", str(out), "--chest-split", str(split_csv)])
    pairs = dict(line.split("=", 1) for line in (out / "data_roots.txt").read_text().split())
    assert set(pairs) == {"chestxray14", "brats2020", "ham10000"}
    assert pairs["brats2020"] == (out / "brats2020").as_posix()
