"""Shared test fixtures: small synthetic datasets that mimic the real Kaggle layouts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

HAM_CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
IMAGES_PER_CLASS = 20
IMAGES_PER_LESION = 2


@pytest.fixture
def fake_ham_root(tmp_path: Path) -> Path:
    """A tiny HAM10000 copy laid out like the Kaggle dataset `kmader/skin-cancer-mnist-ham10000`.

    140 images (7 classes x 20), 2 images per lesion. Like the real Kaggle copy, part of the
    images exist twice (the real copy has `HAM10000_images_part_1/` and `ham10000_images_part_1/`;
    the duplicate is nested here because Windows folder names are case-insensitive).
    """
    root = tmp_path / "ham10000"
    upper = root / "HAM10000_images_part_1"
    lower = root / "ham10000_images_part_1" / "ham10000_images_part_1"
    upper.mkdir(parents=True)
    lower.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for c, dx in enumerate(HAM_CLASSES):
        for i in range(IMAGES_PER_CLASS):
            image_id = f"ISIC_{c:02d}{i:03d}"
            lesion_id = f"HAM_{c:02d}{i // IMAGES_PER_LESION:03d}"
            pixels = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
            image = Image.fromarray(pixels)
            image.save(upper / f"{image_id}.jpg")
            if i % 2 == 0:
                image.save(lower / f"{image_id}.jpg")
            rows.append({"lesion_id": lesion_id, "image_id": image_id, "dx": dx,
                         "dx_type": "histo", "age": 50.0, "sex": "male", "localization": "back"})
    pd.DataFrame(rows).to_csv(root / "HAM10000_metadata.csv", index=False)
    return root
CHEST_CLASSES = ("Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
                 "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia")
CHEST_PATIENTS = 30
CHEST_IMAGES_PER_PATIENT = 3
def _write_chest_root(root: Path, official_lists: bool) -> Path:
    """30 patients x 3 images, Kaggle-like folders."""
    folders = [root / "images_001" / "images", root / "images_002" / "images"]
    for folder in folders:
        folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for patient in range(1, CHEST_PATIENTS + 1):
        for visit in range(CHEST_IMAGES_PER_PATIENT):
            image_id = f"{patient:08d}_{visit:03d}.png"
            k = (patient + visit) % (len(CHEST_CLASSES) + 1)   # all labels + "No Finding"
            labels = "No Finding" if k == len(CHEST_CLASSES) else CHEST_CLASSES[k]
            if visit == 2 and k < len(CHEST_CLASSES) - 1:
                labels += "|" + CHEST_CLASSES[k + 1]           # some images have two labels
            pixels = rng.integers(0, 255, size=(16, 16), dtype=np.uint8)
            Image.fromarray(pixels, mode="L").save(folders[patient % 2] / image_id)
            rows.append({"Image Index": image_id, "Finding Labels": labels, "Follow-up #": visit,
                         "Patient ID": patient, "Patient Age": 50, "Patient Gender": "M", "View Position": "PA"})
    pd.DataFrame(rows).to_csv(root / "Data_Entry_2017.csv", index=False)
    if official_lists:
        test = [r["Image Index"] for r in rows if r["Patient ID"] > 24]   # last 6 patients
        train_val = [r["Image Index"] for r in rows if r["Patient ID"] <= 24]
        (root / "test_list.txt").write_text("\n".join(test) + "\n")
        (root / "train_val_list.txt").write_text("\n".join(train_val) + "\n")
    return root


@pytest.fixture
def fake_chest_root(tmp_path: Path) -> Path:
    """Like Kaggle nih-chest-xrays/data, with the official lists."""
    return _write_chest_root(tmp_path / "chestxray14", official_lists=True)


@pytest.fixture
def fake_chest_sample_root(tmp_path: Path) -> Path:
    """Like the 5% sample nih-chest-xrays/sample: no official lists."""
    return _write_chest_root(tmp_path / "chestxray14_sample", official_lists=False)