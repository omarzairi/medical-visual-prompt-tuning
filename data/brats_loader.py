"""BraTS2020 brain-tumour dataset as 2D slice classification — task id 1, 4 classes. TODO(team).

What to build
-------------
BraTS is 3D segmentation data: per patient, `*_flair.nii`, `*_t1.nii`, `*_t1ce.nii`, `*_t2.nii` and
`*_seg.nii` (mask). Turn it into 2D axial slices:

- input: stack FLAIR / T1ce / T2 of one slice as the 3 channels, normalise each modality per volume
  (e.g. min-max or z-score over brain voxels), save as PNG/NPY in `data/processed/brats2020/`;
- label: the tumour region with the most pixels in that slice's mask —
  0 no tumour · 1 necrotic / non-enhancing core (mask 1) · 2 edema (mask 2) · 3 enhancing tumour (mask 4);
- keep the mask of every slice: `evaluation/interpretability.py` uses it for the tumour-overlap score.

`BraTS2020SliceDataset(root, split, transform, split_csv=None)` yields `(image, LongTensor label, 1)`.
Register it in `data/__init__.py::build_dataset`. Read NIfTI with `nibabel.load(path).get_fdata()`.

Things to get right
-------------------
- **Confirm the 4-class definition with the teacher** before training at scale.
- **Split by patient**, never by slice; save `data/splits/brats2020_split.csv` and commit it.
- Drop the empty top/bottom slices (no brain) and balance tumour vs. no-tumour slices.
- Kaggle copy: `awsaf49/brats20-dataset-training-validation`; only the training part has masks.

Tests to add (tests/test_brats.py): a tiny synthetic NIfTI volume (nibabel can write one);
slice label = dominant region; no patient in two splits.
"""

from __future__ import annotations

from torch.utils.data import Dataset

BRATS_CLASSES = ("no_tumour", "necrotic_core", "edema", "enhancing_tumour")


class BraTS2020SliceDataset(Dataset):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(team): BraTS2020 slice loader — see data/brats_loader.py docstring")
