"""BraTS2020 brain-tumour dataset as 2D axial slice classification (task id 1, 4 classes).

Raw layout: one folder per patient, at any depth, holding `*_flair.nii`, `*_t1.nii`, `*_t1ce.nii`,
`*_t2.nii` and the mask `*_seg.nii` (`.nii.gz` works too). This matches the Kaggle copy
`awsaf49/brats20-dataset-training-validation`; only its training part has masks.

Two steps, because reading NIfTI volumes is slow and /kaggle/input is read-only:

1. Preprocess once (`preprocess`), from the raw folder into a writable `--out` folder:
   `images/<slice_id>.png` (240x240 RGB), `masks/<slice_id>.png` (240x240, values 0/1/2/4) and
   `index.csv` (one row per kept slice: slice_id, patient_id, z, n_ncr, n_ed, n_et).
2. Train from that folder: `BraTS2020SliceDataset(out, split, transform, split_csv=None)` yields
   `(FloatTensor[3, H, W], LongTensor label, 1)`; `mask(i)` gives the slice's tumour mask.

    python -m data.brats_loader --root /kaggle/input/brats20-dataset-training-validation \
        --out /kaggle/working/brats2020

Input: FLAIR, T1ce, T2 as the 3 channels. Brain = voxels nonzero in any of the 3, computed once per
patient. Each modality is z-scored per volume on brain voxels, clipped to [-5, 5], the brain rescaled
to [1, 255], and the background set to 0 last (0 always means "outside the brain").

Label: the most severe tumour region present in the slice's mask (enhancing > necrotic core > edema) -
0 no tumour · 1 necrotic / non-enhancing core (mask 1) · 2 edema (mask 2) · 3 enhancing tumour (mask 4).
The rule is the one function
`label_from_counts`, applied to the pixel counts stored in `index.csv` when the dataset is built:
changing the definition needs no reprocessing of the MRI volumes.

Pitfalls handled here:
- split by patient, never by slice (neighbouring slices are near-duplicates);
- slices with no brain are dropped at preprocessing; tumour / no-tumour slices are balanced in each
  split by keeping every tumour slice and a seeded sample of as many no-tumour slices;
- Kaggle copy: folders without a mask (validation data) and patients with missing files are skipped
  with a warning; a mask not named `*_seg.nii` (BraTS20_Training_355 ships `W39_1998.09.19_Segm.nii`)
  is used if it is the only other NIfTI file of its folder.

BraTS volumes are 240x240 per slice, so the test transform's Resize + CenterCrop keeps the whole
square slice and `mask(i)` (240x240) stays aligned with the image.

Freeze the split for the team (the command above writes it if absent; then commit the CSV):
`data/splits/brats2020_split.csv`, columns patient_id, split; seed 42.
"""

from __future__ import annotations

import argparse
import warnings
from itertools import combinations
from pathlib import Path
from typing import Callable, Sequence

import nibabel as nib
import numpy as np
from nibabel.filebasedimages import ImageFileError
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from data.common import get_task

BRATS_CLASSES = ("no_tumour", "necrotic_core", "edema", "enhancing_tumour")
TASK_ID = get_task("brats2020").task_id
MODALITIES = ("flair", "t1ce", "t2")            # the 3 input channels, in this order
MASK_VALUES = (1, 2, 4)                         # necrotic core, edema, enhancing tumour in *_seg.nii
REGION_COLUMNS = ("n_ncr", "n_ed", "n_et")      # pixel count of each mask value, per slice
INDEX_COLUMNS = ("slice_id", "patient_id", "z", *REGION_COLUMNS)
INDEX_FILE = "index.csv"
CLIP = 5.0                                      # z-scores are clipped to [-CLIP, CLIP]
DEFAULT_PROCESSED_ROOT = Path("data/processed/brats2020")
DEFAULT_SPLIT_CSV = Path("data/splits/brats2020_split.csv")
SPLITS = ("train", "val", "test")
SELECTION_SEED = 42     # patient split and balancing sample: the same slices whatever the run seed


# ---------------------------------------------------------------- labels

def region_counts(mask_slice: np.ndarray) -> dict[str, int]:
    """Pixel count of each tumour region in one mask slice: {"n_ncr": ..., "n_ed": ..., "n_et": ...}."""
    return {col: int((mask_slice == value).sum()) for col, value in zip(REGION_COLUMNS, MASK_VALUES)}


def label_from_counts(n_ncr: int, n_ed: int, n_et: int) -> int:
    """THE labelling rule: the most severe tumour region present in the slice.

    3 enhancing tumour if the slice has any, else 1 necrotic core if any, else 2 edema if any, else
    0 no tumour. This follows the nested regions BraTS itself evaluates (whole tumour > tumour core >
    enhancing tumour): the label is the innermost one the slice reaches. Labelling by the region with
    the most pixels made most tumour slices "edema", since edema covers the largest area, whatever core
    or enhancing tumour they also showed.
    """
    if n_et:
        return 3
    if n_ncr:
        return 1
    return 2 if n_ed else 0


# ---------------------------------------------------------------- raw files

def _kind(filename: str) -> str | None:
    """"BraTS20_Training_001_t1ce.nii" -> "t1ce"; None if the name has no known suffix."""
    stem = filename.lower().removesuffix(".gz").removesuffix(".nii")
    kind = stem.rsplit("_", 1)[-1]
    return kind if kind in ("flair", "t1", "t1ce", "t2", "seg") else None


def find_patients(root: Path) -> pd.DataFrame:
    """One row per usable patient: patient_id (folder name) and the paths of flair, t1ce, t2, seg."""
    root = Path(root)
    folders = sorted({p.parent for p in root.rglob("*.nii*")}) if root.exists() else []
    rows, no_mask, incomplete = [], [], []
    for folder in folders:
        files, others = {}, []
        for path in folder.iterdir():
            if path.name.lower().endswith((".nii", ".nii.gz")):
                kind = _kind(path.name)
                if kind is None:
                    others.append(path)
                else:
                    files[kind] = path
        if "seg" not in files and len(others) == 1 and "seg" in others[0].name.lower():
            warnings.warn(f"{folder.name}: no *_seg.nii, using {others[0].name} as its mask")
            files["seg"] = others[0]
        missing = [k for k in (*MODALITIES, "seg") if k not in files]
        if missing == ["seg"]:
            no_mask.append(folder.name)
        elif missing:
            incomplete.append(f"{folder.name} (no {', '.join(missing)})")
        else:
            rows.append({"patient_id": folder.name, **{k: files[k] for k in (*MODALITIES, "seg")}})
    if no_mask:
        warnings.warn(f"{len(no_mask)} folders have no mask and are skipped (BraTS validation data has "
                      f"none), e.g. {no_mask[0]}")
    if incomplete:
        warnings.warn(f"{len(incomplete)} patients skipped, files missing: {'; '.join(incomplete)}")
    if not rows:
        raise FileNotFoundError(
            f"no BraTS patient folder with FLAIR, T1ce, T2 and a mask under {root}. Download the dataset "
            "with `python -m data.download_datasets --dataset brats2020` or attach the Kaggle dataset "
            "awsaf49/brats20-dataset-training-validation.")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- preprocessing

def brain_mask(volumes: Sequence[np.ndarray]) -> np.ndarray:
    """Voxels that are nonzero in any modality (the background of skull-stripped MRI is exactly 0)."""
    return np.any([v > 0 for v in volumes], axis=0)


def normalise_volume(volume: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Z-score on brain voxels, clip to [-CLIP, CLIP], brain -> [1, 255] uint8, background -> 0 (last)."""
    values = volume[brain]
    std = values.std()
    z = (volume - values.mean()) / (std if std > 0 else 1.0)
    scaled = (np.clip(z, -CLIP, CLIP) + CLIP) / (2 * CLIP) * 254 + 1
    out = np.rint(scaled).astype(np.uint8)
    out[~brain] = 0
    return out


def process_patient(patient, out_root: Path) -> list[dict]:
    """Write the patient's brain slices (image + mask PNG) and return their index rows."""
    flair, t1ce, t2 = (nib.load(getattr(patient, m)).get_fdata(dtype=np.float32) for m in MODALITIES)
    seg = np.rint(nib.load(patient.seg).get_fdata(dtype=np.float32)).astype(np.uint8)
    if seg.ndim != 3 or not flair.shape == t1ce.shape == t2.shape == seg.shape:
        raise ValueError(f"volume shapes differ: {[v.shape for v in (flair, t1ce, t2, seg)]}")
    unexpected = set(np.unique(seg).tolist()) - {0, *MASK_VALUES}
    if unexpected:
        raise ValueError(f"unexpected mask values {sorted(unexpected)}")
    brain = brain_mask((flair, t1ce, t2))
    if not brain.any():
        raise ValueError("all volumes are empty")
    image = np.stack([normalise_volume(v, brain) for v in (flair, t1ce, t2)], axis=-1)  # (H, W, D, 3)
    rows = []
    for z in range(seg.shape[2]):
        if not brain[:, :, z].any():
            continue  # top / bottom of the head: no brain in this slice
        slice_id = f"{patient.patient_id}_z{z:03d}"
        Image.fromarray(np.ascontiguousarray(image[:, :, z])).save(out_root / "images" / f"{slice_id}.png")
        Image.fromarray(np.ascontiguousarray(seg[:, :, z])).save(out_root / "masks" / f"{slice_id}.png")
        rows.append({"slice_id": slice_id, "patient_id": patient.patient_id, "z": z,
                     **region_counts(seg[:, :, z])})
    return rows


def preprocess(root: Path, out_root: Path = DEFAULT_PROCESSED_ROOT, overwrite: bool = False) -> Path:
    """Turn the raw NIfTI volumes under `root` into slices under `out_root` (must be writable).

    Does nothing if `out_root/index.csv` already exists, unless `overwrite`.
    """
    out_root = Path(out_root)
    if (out_root / INDEX_FILE).exists() and not overwrite:
        return out_root
    patients = find_patients(root)
    (out_root / "images").mkdir(parents=True, exist_ok=True)
    (out_root / "masks").mkdir(parents=True, exist_ok=True)
    rows, failed = [], []
    for k, patient in enumerate(patients.itertuples(index=False), start=1):
        try:
            rows += process_patient(patient, out_root)
        except (ValueError, OSError, ImageFileError) as error:
            failed.append(f"{patient.patient_id}: {error}")
        if k % 25 == 0 or k == len(patients):
            print(f"preprocessed {k}/{len(patients)} patients")
    if failed:
        warnings.warn(f"{len(failed)} patients skipped, unreadable: {'; '.join(failed)}")
    pd.DataFrame(rows, columns=list(INDEX_COLUMNS)).to_csv(out_root / INDEX_FILE, index=False)
    return out_root


def load_index(root: Path) -> pd.DataFrame:
    """The preprocessed slice index of `root`, with a clear message if `root` is raw or empty."""
    root = Path(root)
    path = root / INDEX_FILE
    if path.exists():
        return pd.read_csv(path, dtype={"slice_id": str, "patient_id": str})
    if root.exists() and next(root.rglob("*.nii*"), None) is not None:
        raise FileNotFoundError(
            f"{root} holds raw NIfTI volumes, not preprocessed slices. Run once "
            f"`python -m data.brats_loader --root {root} --out <writable folder>` and point "
            "data_root.brats2020 to that folder.")
    raise FileNotFoundError(
        f"{INDEX_FILE} not found under {root}. Download BraTS2020 with "
        "`python -m data.download_datasets --dataset brats2020`, then preprocess it with "
        "`python -m data.brats_loader --root <raw folder> --out <writable folder>`.")


# ---------------------------------------------------------------- split and balance

def make_patient_split(patients: Sequence[str], val_frac: float = 0.15, test_frac: float = 0.15,
                       seed: int = SELECTION_SEED) -> pd.DataFrame:
    """One row per patient (patient_id, split); seeded, independent of the order of `patients`."""
    patients = sorted(set(patients))
    rest, test = train_test_split(patients, test_size=test_frac, random_state=seed)
    train, val = train_test_split(rest, test_size=val_frac / (1 - test_frac), random_state=seed)
    split = {**{p: "train" for p in train}, **{p: "val" for p in val}, **{p: "test" for p in test}}
    return pd.DataFrame({"patient_id": patients, "split": [split[p] for p in patients]})


def balance_slices(df: pd.DataFrame, seed: int = SELECTION_SEED) -> pd.DataFrame:
    """Every tumour slice, plus a seeded sample of as many no-tumour slices (all of them if fewer)."""
    has_tumour = df[list(REGION_COLUMNS)].sum(axis=1) > 0
    n_tumour, no_tumour = int(has_tumour.sum()), df[~has_tumour]
    if 0 < n_tumour < len(no_tumour):
        no_tumour = no_tumour.sample(n=n_tumour, random_state=seed)
    return pd.concat([df[has_tumour], no_tumour]).sort_values(["patient_id", "z"])


# ---------------------------------------------------------------- dataset

# Every non-empty set of sequences, the complete one first.
SEQUENCE_SETS = tuple(s for n in (3, 2, 1) for s in combinations(MODALITIES, n))


class KeepSequences:
    """PIL slice -> the same slice with the other sequences blank, as if the patient never had them."""

    def __init__(self, kept: Sequence[str]):
        self.factor = np.array([m in kept for m in MODALITIES], np.uint8)

    def __call__(self, image: Image.Image) -> Image.Image:
        return Image.fromarray(np.asarray(image) * self.factor)


class SequenceDropout:
    """Training only: with probability `p`, hide one or two of the three sequences, all cases equally likely."""

    def __init__(self, p: float):
        self.p = p

    def __call__(self, image: Image.Image) -> Image.Image:
        if torch.rand(1).item() >= self.p:
            return image
        return KeepSequences(SEQUENCE_SETS[1 + int(torch.randint(len(SEQUENCE_SETS) - 1, (1,)))])(image)


class BraTS2020SliceDataset(Dataset):
    """dataset[i] -> (FloatTensor[3, H, W], LongTensor label, 1). `root` is a preprocessed folder.

    No run seed here on purpose: the split and the balanced slices use SELECTION_SEED, so runs with
    different seeds train and evaluate on exactly the same slices.
    """

    def __init__(self, root: Path, split: str, transform: Callable | None,
                 split_csv: Path | None = None, balance: bool = True):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.root = Path(root)
        index = load_index(self.root)
        patients = set(index["patient_id"])
        if split_csv is not None:
            frozen = pd.read_csv(split_csv, usecols=["patient_id", "split"], dtype={"patient_id": str})
            unknown = patients - set(frozen["patient_id"])
            if unknown:
                raise ValueError(f"split file {split_csv} does not match the data in {root}: "
                                 f"{len(unknown)} of {len(patients)} patients are not in it")
            absent = set(frozen["patient_id"]) - patients
            if absent:
                warnings.warn(f"{len(absent)} patients of {split_csv} are not in {root}, e.g. {sorted(absent)[0]}")
        else:
            frozen = make_patient_split(sorted(patients))
        df = index.merge(frozen, on="patient_id", how="inner")
        df = df[df["split"] == split]
        if balance:
            df = balance_slices(df)
        self.df = df.reset_index(drop=True)
        self.df["label"] = [label_from_counts(*c) for c in self.df[list(REGION_COLUMNS)].itertuples(index=False)]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        image = Image.open(self.root / "images" / f"{self.df.at[i, 'slice_id']}.png").convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(int(self.df.at[i, "label"]), dtype=torch.long), TASK_ID

    @property
    def labels(self) -> list[int]:
        return self.df["label"].astype(int).tolist()

    def mask(self, i: int) -> np.ndarray:
        """Tumour mask of slice i, uint8 (H, W) like the stored slice; values 0/1/2/4, nonzero = tumour."""
        return np.array(Image.open(self.root / "masks" / f"{self.df.at[i, 'slice_id']}.png"))  # writable copy


def write_split_csv(processed_root: Path, out: Path = DEFAULT_SPLIT_CSV, seed: int = 42) -> Path:
    """Compute the patient-level split once and save it, so the whole team trains on the same split."""
    split = make_patient_split(load_index(processed_root)["patient_id"], seed=seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(out, index=False)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess BraTS2020 into 2D slices and freeze the split.")
    parser.add_argument("--root", type=Path, required=True, help="raw BraTS2020 folder (may be read-only)")
    parser.add_argument("--out", type=Path, default=DEFAULT_PROCESSED_ROOT,
                        help="writable folder for the slices (Kaggle: /kaggle/working/brats2020)")
    parser.add_argument("--split-csv", type=Path, default=DEFAULT_SPLIT_CSV)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="redo the slices even if index.csv exists")
    args = parser.parse_args()
    out = preprocess(args.root, args.out, args.overwrite)
    index = load_index(out)
    print(f"{len(index)} slices of {index['patient_id'].nunique()} patients in {out}")
    if args.split_csv.exists():
        print(f"kept the existing split {args.split_csv} (a committed split is never changed)")
    else:
        print(f"split written to {write_split_csv(out, args.split_csv, args.seed)}")
    split = pd.read_csv(args.split_csv)
    print(split["split"].value_counts().to_string())
