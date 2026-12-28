"""Find the 3 raw datasets and make them ready for training, in one command (made for Kaggle).

    python -m data.prepare_all --inputs /kaggle/input --out /kaggle/temp/data
    python -m experiments.run_ablations --study all --data-root $(cat /kaggle/temp/data/data_roots.txt)

- ChestX-ray14: the images of the frozen split, resized once to 224 px.
- BraTS2020: 3D volumes -> 2D slices (`data.brats_loader`).
- HAM10000: used as it is.

The datasets are recognised by their content, so the folder names do not matter. What is already prepared
in --out is not redone. `data_roots.txt` holds one `task=folder` line per dataset.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import pandas as pd

from data import brats_loader, chestxray_loader, ham10000_loader
from data.common import TASKS

# A file or folder found only in the full raw dataset: its parent is the dataset's root.
MARKERS = {"chestxray14": "Data_Entry_2017*.csv", "brats2020": "BraTS20_Training_*",
           "ham10000": ham10000_loader.METADATA_FILE}
KAGGLE_SLUGS = {"chestxray14": "nih-chest-xrays/data", "brats2020": "awsaf49/brats20-dataset-training-validation",
                "ham10000": "kmader/skin-cancer-mnist-ham10000"}


def find_raw_roots(inputs: Path, tasks: Sequence[str] = tuple(TASKS)) -> dict[str, Path]:
    roots = {}
    for task in tasks:
        marker = next(Path(inputs).rglob(MARKERS[task]), None)
        if marker is None:
            raise FileNotFoundError(f"{task} not found under {inputs}: attach the Kaggle dataset {KAGGLE_SLUGS[task]}")
        roots[task] = marker.parent
    return roots


def _prepare_chest(raw: Path, out: Path, split_csv: Path) -> Path:
    return chestxray_loader.resize_dataset(raw, out, image_ids=set(pd.read_csv(split_csv)["image_id"]))


def prepare(raw_roots: dict[str, Path], out: Path,
            chest_split: Path = chestxray_loader.DEFAULT_SPLIT_CSV) -> dict[str, Path]:
    """The folder to train from, per task. ChestX-ray14 and BraTS2020 are processed at the same time."""
    ready, jobs = dict(raw_roots), {}
    with ProcessPoolExecutor(2) as pool:
        if "chestxray14" in raw_roots:
            jobs["chestxray14"] = pool.submit(_prepare_chest, raw_roots["chestxray14"], Path(out) / "chestxray14",
                                              Path(chest_split))
        if "brats2020" in raw_roots:
            jobs["brats2020"] = pool.submit(brats_loader.preprocess, raw_roots["brats2020"], Path(out) / "brats2020")
        ready.update({task: job.result() for task, job in jobs.items()})
    return ready


def main(argv: list[str] | None = None) -> dict[str, Path]:
    parser = argparse.ArgumentParser(description="Prepare the 3 datasets for training.")
    parser.add_argument("--inputs", type=Path, default=Path("/kaggle/input"), help="folder holding the raw datasets")
    parser.add_argument("--out", type=Path, default=Path("data/processed"), help="writable folder")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--chest-split", type=Path, default=chestxray_loader.DEFAULT_SPLIT_CSV)
    args = parser.parse_args(argv)
    roots = prepare(find_raw_roots(args.inputs, args.tasks), args.out, args.chest_split)
    args.out.mkdir(parents=True, exist_ok=True)
    lines = [f"{task}={Path(root).as_posix()}" for task, root in roots.items()]
    (args.out / "data_roots.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return roots


if __name__ == "__main__":
    main()
