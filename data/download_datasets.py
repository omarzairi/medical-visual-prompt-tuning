"""Download the project datasets with the Kaggle API.

Usage (from the repo root):
    python -m data.download_datasets --dataset ham10000
    python -m data.download_datasets --dataset chestxray14 --sample   # 5% sample to start with
    python -m data.download_datasets --dataset all --dry-run          # print the commands only

Needs a Kaggle API token in ~/.kaggle/kaggle.json (kaggle.com -> Settings -> API -> Create New Token).
On Kaggle notebooks you do not need this script: attach the datasets with "Add Input" instead.
See docs/DATASETS.md for labels, splits and licenses.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

DATASETS: dict[str, dict[str, str]] = {
    "chestxray14": {
        "kaggle": "nih-chest-xrays/data",
        "kaggle_sample": "nih-chest-xrays/sample",
        "url": "https://nihcc.app.box.com/v/ChestXray-NIHCC",
        "license": "NIH: no restrictions on use, attribution required (cite Wang et al., CVPR 2017)",
        "size": "112,120 frontal X-rays, ~45 GB (sample: 5,606 images)",
    },
    "brats2020": {
        "kaggle": "awsaf49/brats20-dataset-training-validation",
        "url": "https://www.med.upenn.edu/cbica/brats2020/data.html",
        "license": "Research use; cite the BraTS 2020 papers listed on the data page",
        "size": "369 training patients, 3D NIfTI (T1, T1ce, T2, FLAIR + tumour mask)",
    },
    "ham10000": {
        "kaggle": "kmader/skin-cancer-mnist-ham10000",
        "url": "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T",
        "license": "CC BY-NC 4.0 (non-commercial, attribution)",
        "size": "10,015 dermoscopy images, 7 classes",
    },
}


def kaggle_command(name: str, dest: Path, sample: bool = False) -> list[str]:
    """The `kaggle datasets download` command for one dataset, unzipped into dest/<name>."""
    info = DATASETS[name]
    slug = info["kaggle_sample"] if sample and "kaggle_sample" in info else info["kaggle"]
    return ["kaggle", "datasets", "download", "-d", slug, "-p", str(dest / name), "--unzip"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    parser.add_argument("--dest", type=Path, default=Path("data/raw"), help="download folder (git-ignored)")
    parser.add_argument("--sample", action="store_true", help="ChestX-ray14 only: the 5%% Kaggle sample")
    parser.add_argument("--dry-run", action="store_true", help="print the commands, download nothing")
    args = parser.parse_args(argv)

    names = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for name in names:
        info = DATASETS[name]
        cmd = kaggle_command(name, args.dest, sample=args.sample)
        print(f"\n== {name}: {info['size']}\n   license: {info['license']}\n   official: {info['url']}")
        print("   $ " + " ".join(shlex.quote(part) for part in cmd))
        if args.dry_run:
            continue
        (args.dest / name).mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(cmd, check=True)
        except FileNotFoundError:
            print("The `kaggle` command is missing: pip install kaggle", file=sys.stderr)
            return 1
        except subprocess.CalledProcessError as err:
            print(f"Download of {name} failed (exit {err.returncode}). Is ~/.kaggle/kaggle.json set up, "
                  "and did you accept the dataset's terms on kaggle.com?", file=sys.stderr)
            return err.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
