"""Replay a brain MRI slice by slice. Input: the slices written by `data.brats_loader.preprocess`."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

from data.brats_loader import DEFAULT_SPLIT_CSV, load_index

SEQUENCES = ("FLAIR", "T1ce", "T2")                            # the 3 image channels, in this order


@dataclass
class Scan:
    patient: str
    depths: list[int]
    slices: list[np.ndarray]                                   # (H, W, 3), uint8
    masks: list[np.ndarray]                                    # (H, W), > 0 inside the outlined tumour

    @property
    def has_tumour(self) -> np.ndarray:
        return np.array([bool((m > 0).any()) for m in self.masks])


def list_scans(root: Path, split_csv: Path = DEFAULT_SPLIT_CSV) -> list[str]:
    """Test patients only, never seen in training. All of them if the split file knows none of the patients."""
    patients = sorted(load_index(Path(root)).patient_id.unique())
    split = pd.read_csv(split_csv).set_index("patient_id").split
    if not split.index.isin(patients).any():
        return patients
    return [p for p in patients if split.get(p) == "test"]


def load_scan(root: Path, patient: str, step: int = 1) -> Scan:
    """`step=2` keeps every second slice (BraTS slices are 1 mm apart)."""
    root, index = Path(root), load_index(Path(root))
    rows = index[index.patient_id == patient].sort_values("z").iloc[::step]
    if rows.empty:
        raise ValueError(f"no slice of {patient!r} in {root}")
    read = lambda folder, name: np.asarray(Image.open(root / folder / f"{name}.png"))  # noqa: E731
    return Scan(patient, rows.z.tolist(), [read("images", s) for s in rows.slice_id],
                [read("masks", s) for s in rows.slice_id])


def hide_sequences(image: np.ndarray, shown: Sequence[str]) -> np.ndarray:
    """Blank the sequences that are not in `shown`, as if the patient never had them."""
    if not set(shown) & set(SEQUENCES):
        raise ValueError("keep at least one MRI sequence")
    return image * np.array([s in shown for s in SEQUENCES], np.uint8)


def asymmetry(image: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """(H, W) in [0, 1]: where one half of the brain is brighter than the other.

    Mirrors the first image axis (left/right in BraTS) around the middle of the brain. No model involved.
    """
    grey = image.astype(float).mean(axis=2)
    rows = np.flatnonzero(grey.any(axis=1))
    heat = np.zeros_like(grey)
    if len(rows):
        half = slice(rows[0], rows[-1] + 1)
        smooth = gaussian_filter(grey[half], sigma)
        heat[half] = np.clip(smooth - smooth[::-1], 0, None)
    return heat / heat.max() if heat.max() > 1e-6 else np.zeros_like(heat)


def tumour_probability(probabilities: dict[str, float]) -> float:
    return 1 - probabilities["No tumour"]


def agreement(probabilities: Sequence[float], has_tumour: Sequence[bool]) -> float | None:
    """AUC of the slice timeline against the outlines; None if every slice is of the same kind."""
    return None if len(set(map(bool, has_tumour))) < 2 else float(roc_auc_score(has_tumour, probabilities))
