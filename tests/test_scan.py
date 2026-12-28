import numpy as np
import pandas as pd
import pytest
from PIL import Image

from app.scan import agreement, asymmetry, hide_sequences, list_scans, load_scan, tumour_probability


@pytest.fixture
def root(tmp_path):
    rows = []
    for folder in ("images", "masks"):
        (tmp_path / folder).mkdir()
    for z in (12, 10, 11):                                     # unsorted on purpose
        name = f"P1_z{z:03d}"
        Image.fromarray(np.full((8, 8, 3), z, np.uint8)).save(tmp_path / "images" / f"{name}.png")
        Image.fromarray(np.full((8, 8), 2 * (z == 11), np.uint8)).save(tmp_path / "masks" / f"{name}.png")
        rows.append((name, "P1", z, 0, 64 * (z == 11), 0))
    pd.DataFrame(rows, columns=["slice_id", "patient_id", "z", "n_ncr", "n_ed", "n_et"]).to_csv(
        tmp_path / "index.csv", index=False)
    return tmp_path


def test_scan_is_read_in_anatomical_order_with_its_masks(root):
    assert list_scans(root) == ["P1"]
    scan = load_scan(root, "P1")
    assert scan.depths == [10, 11, 12] and [s[0, 0, 0] for s in scan.slices] == [10, 11, 12]
    assert scan.has_tumour.tolist() == [False, True, False]
    assert load_scan(root, "P1", step=2).depths == [10, 12]


def test_only_unseen_patients_are_offered(root):
    split = root / "split.csv"
    split.write_text("patient_id,split\nP1,train\n")
    assert list_scans(root, split) == []
    split.write_text("patient_id,split\nP1,test\n")
    assert list_scans(root, split) == ["P1"]


def test_hidden_sequence_is_blank_and_the_others_are_untouched():
    image = np.full((4, 4, 3), 9, np.uint8)
    hidden = hide_sequences(image, shown=["FLAIR", "T2"])
    assert hidden[..., 1].max() == 0 and hidden[..., 0].min() == 9 and hidden[..., 2].min() == 9
    assert image.min() == 9
    with pytest.raises(ValueError):
        hide_sequences(image, shown=[])


def test_asymmetry_is_zero_for_a_symmetric_brain_and_marks_a_one_sided_bright_spot():
    brain = np.zeros((64, 64, 3), np.uint8)
    brain[10:50, 12:52] = 100                                  # off-centre: the midline comes from the brain
    assert asymmetry(brain).max() == 0
    brain[14:22, 28:36] = 220
    heat = asymmetry(brain)
    row, col = np.unravel_index(heat.argmax(), heat.shape)
    assert 12 <= row < 24 and 26 <= col < 38 and heat.max() == 1
    assert heat[40, 32] < 0.05                                 # the healthy side stays dark
    assert asymmetry(np.zeros((8, 8, 3), np.uint8)).max() == 0


def test_tumour_probability_and_agreement_with_the_outlines():
    assert tumour_probability({"No tumour": 0.3, "Edema": 0.7}) == pytest.approx(0.7)
    assert agreement([0.1, 0.9, 0.2], [False, True, False]) == 1.0
    assert agreement([0.1, 0.9], [False, False]) is None       # nothing to compare with
