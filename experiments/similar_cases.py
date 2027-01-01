"""Index the training images of a run for "similar confirmed cases", and measure if the neighbours are useful.

    python -m experiments.similar_cases --run runs/h2_multi_s42

For each exam: how often do the 3 most similar training cases (3 different patients) share the diagnosis of a test
image, against picking cases at random? Writes similar_cases.json / .md, and cases.npz for the demo. cases.npz holds
small copies of dataset images: keep it on your machine, never commit or publish it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import Subset

from data import build_dataset
from data.common import build_transforms
from data.few_shot import GROUP_COLUMN
from evaluation.similar_cases import CaseIndex, retrieval_report
from experiments.reliability import _sample, collect
from experiments.xai_brats import load_trained_model

THUMB = 112


class Thumbs:
    """The usual transform, which also keeps a small copy of every image it sees (single process only)."""

    def __init__(self, transform):
        self.transform, self.thumbs = transform, []

    def __call__(self, image):
        self.thumbs.append(np.asarray(image.convert("RGB").resize((THUMB, THUMB))))
        return self.transform(image)


def groups_of(dataset, task: str) -> np.ndarray:
    if isinstance(dataset, Subset):
        return groups_of(dataset.dataset, task)[np.asarray(dataset.indices)]
    return dataset.df[GROUP_COLUMN[task]].astype(str).to_numpy()


def to_markdown(report: dict) -> str:
    lines = ["| Exam | Test images | Similar cases with the same diagnosis | Random cases |", "|---|---|---|---|"]
    return "\n".join(lines + [f"| {task} | {r['images']} | {r['same_diagnosis']:.0%} | {r['chance']:.0%} |"
                              for task, r in report["tasks"].items()])


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Build and test the similar-case search of a run.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-root", nargs="+", default=[], metavar="TASK=PATH", help="default: the run's folders")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--max-cases", type=int, default=1500, help="training images indexed per exam")
    parser.add_argument("--max-test", type=int, default=1000, help="test images per exam")
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_trained_model(args.run, device)
    roots = {**cfg.data_root, **dict(pair.split("=", 1) for pair in args.data_root)}
    data_cfg = timm.data.resolve_model_data_config(model.backbone)
    transform = build_transforms(cfg.image_size, data_cfg["mean"], data_cfg["std"], train=False)
    report, state = {"run": args.run.name, "tasks": {}}, {}
    for task in cfg.tasks:
        split_csv = args.splits_dir / f"{task}_split.csv"
        split_csv, keep = split_csv if split_csv.exists() else None, Thumbs(transform)
        train = _sample(build_dataset(task, roots[task], "train", keep, split_csv, cfg.seed), args.max_cases)
        test = _sample(build_dataset(task, roots[task], "test", transform, split_csv, cfg.seed), args.max_test)
        features, _, labels = collect(model, train, device)
        cases = CaseIndex(features, labels, groups_of(train, task), np.stack(keep.thumbs))
        queries, _, truth = collect(model, test, device)
        report["tasks"][task] = retrieval_report(cases, queries, truth, args.k)
        state.update(cases.state(f"{task}_"))
        print(task, report["tasks"][task], flush=True)
    np.savez_compressed(args.run / "cases.npz", **state)
    (args.run / "similar_cases.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.run / "similar_cases.md").write_text(to_markdown(report) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
