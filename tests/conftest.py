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
