"""Incomplete MRI exams: does training with hidden sequences help when one is missing?

Compares two BraTS2020 runs that differ only by `sequence_dropout`: one trained on complete exams, one where half
of the training slices miss one or two of FLAIR, T1ce and T2. Both are tested on the 7 possible sets of sequences.

    python -m experiments.run_ablations --study sequences
    python -m experiments.missing_sequences --runs runs --data-root data/processed/brats2020

Writes missing_sequences.json in each run folder (kept if already there), then the table of all runs found.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from data import build_dataset
from data.brats_loader import SEQUENCE_SETS, KeepSequences
from data.common import build_transforms, get_task
from evaluation.metrics import classification_metrics
from experiments.xai_brats import load_trained_model

NAMES = {"h2_single_brats2020": "Trained on complete exams", "seq_dropout_brats2020": "Trained with hidden sequences"}
LABELS = {"flair": "FLAIR", "t1ce": "T1ce", "t2": "T2"}


@torch.no_grad()
def evaluate_run(run_dir: Path, data_root: Path | None, splits_dir: Path, num_workers: int = 2) -> list[dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_trained_model(run_dir, device)
    data_cfg = timm.data.resolve_model_data_config(model.backbone)
    transform = build_transforms(cfg.image_size, data_cfg["mean"], data_cfg["std"], train=False)
    split_csv, task_id = splits_dir / "brats2020_split.csv", get_task("brats2020").task_id
    rows = []
    for kept in SEQUENCE_SETS:
        dataset = build_dataset("brats2020", data_root or cfg.data_root["brats2020"], "test",
                                transforms.Compose([KeepSequences(kept), transform]),
                                split_csv if split_csv.exists() else None, cfg.seed)
        logits, labels = [], []
        for x, y, _ in DataLoader(dataset, batch_size=cfg.batch_size, num_workers=num_workers):
            logits.append(model(x.to(device), task_id).float().cpu())
            labels.append(y)
        metrics = classification_metrics(torch.cat(logits).numpy(), torch.cat(labels).numpy(), multilabel=False)
        rows.append({"kept": list(kept), "auc": metrics["auc"], "balanced_accuracy": metrics["balanced_accuracy"]})
    return rows


def find_runs(runs: Path) -> dict[str, list[Path]]:
    found = {name: sorted(runs.glob(f"{name}_s*")) for name in NAMES}
    return {name: folders for name, folders in found.items() if folders}


def summarise(runs: Path, metric: str = "auc") -> dict[str, dict[tuple[str, ...], tuple[float, float]]]:
    """run name -> set of sequences -> (mean, standard deviation) over the seeds."""
    summary = {}
    for name, folders in find_runs(runs).items():
        files = [f / "missing_sequences.json" for f in folders if (f / "missing_sequences.json").exists()]
        seeds = [{tuple(r["kept"]): r[metric] for r in json.loads(f.read_text(encoding="utf-8"))} for f in files]
        if seeds:
            summary[name] = {s: (float(np.mean([v[s] for v in seeds])), float(np.std([v[s] for v in seeds])))
                             for s in SEQUENCE_SETS}
    return summary


def to_markdown(summary: dict) -> str:
    lines = ["| Sequences available | " + " | ".join(NAMES[n] for n in summary) + " |",
             "|---" * (len(summary) + 1) + "|"]
    for kept in SEQUENCE_SETS:
        values = " | ".join("{:.3f} ± {:.3f}".format(*summary[n][kept]) for n in summary)
        lines.append(f"| {' + '.join(LABELS[k] for k in kept)} | {values} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="Test BraTS2020 runs with missing MRI sequences.")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--data-root", type=Path, default=None, help="preprocessed slices (default: the run's folder)")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(argv)
    for folder in (f for folders in find_runs(args.runs).values() for f in folders):
        out = folder / "missing_sequences.json"
        if (folder / "results.json").exists() and not out.exists():
            out.write_text(json.dumps(evaluate_run(folder, args.data_root, args.splits_dir, args.num_workers), indent=2),
                           encoding="utf-8")
    summary = summarise(args.runs)
    if not summary:
        parser.error(f"no finished {' or '.join(NAMES)} run in {args.runs}: "
                     "run `python -m experiments.run_ablations --study sequences` first")
    table = "Mean AUC on the test slices, mean ± standard deviation over the seeds.\n\n" + to_markdown(summary)
    (args.runs / "missing_sequences.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    return table


if __name__ == "__main__":
    main()
