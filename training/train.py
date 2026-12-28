"""Train and evaluate one run.

    python -m training.train --config configs/ham10000_linear_probe.yaml
    python -m training.train --config configs/ham10000_linear_probe.yaml --set method=vpt_deep n_prompts=10

Writes `<output_dir>/<run_name>/`: `results.json` (test metrics, trainable parameters, training images per
task, time, GPU memory),
`metrics.jsonl` (one line per epoch), `best.pt` (only the trained tensors) and `test_predictions.npz`
(`<task>_logits` and `<task>_labels` of the test split, read by `experiments.error_analysis`).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from data import build_dataset
from data.brats_loader import SequenceDropout
from data.common import build_transforms, get_task
from data.few_shot import few_shot_subset
from data.ham10000_loader import class_weights
from evaluation.metrics import EfficiencyMeter, count_parameters, count_task_parameters
from models import build_model
from training.config import load_config
from training.engine import evaluate, fit, set_seed
from training.tracker import Tracker


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one method on one or more tasks.")
    parser.add_argument("--config", required=True, help="YAML file in configs/")
    parser.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE", help="override config keys")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, allowed_methods: set[str] | None = None) -> dict:
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)
    if allowed_methods is not None and cfg.method not in allowed_methods:
        raise ValueError(f"this entry point trains {sorted(allowed_methods)}, but the config says "
                         f"method={cfg.method!r}; use python -m training.train instead")
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg.method, cfg.backbone, cfg.pretrained, cfg.image_size, n_prompts=cfg.n_prompts,
                        n_shared_prompts=cfg.n_shared_prompts, adapter_bottleneck=cfg.adapter_bottleneck,
                        adapter_scale=cfg.adapter_scale)
    model.to(device)
    data_cfg = timm.data.resolve_model_data_config(model.backbone)
    mean, std = data_cfg["mean"], data_cfg["std"]

    loaders: dict[str, dict[int, DataLoader]] = {"train": {}, "val": {}, "test": {}}
    weights: dict[int, torch.Tensor] = {}
    for task in map(get_task, cfg.tasks):
        split_csv = Path(cfg.splits_dir) / f"{task.name}_split.csv" if cfg.splits_dir else None
        split_csv = split_csv if split_csv is not None and split_csv.exists() else None
        for split in loaders:
            transform = build_transforms(cfg.image_size, mean, std, train=split == "train")
            if split == "train" and task.name == "brats2020" and cfg.sequence_dropout > 0:
                transform = transforms.Compose([SequenceDropout(cfg.sequence_dropout), transform])
            ds = build_dataset(task.name, cfg.data_root[task.name], split, transform, split_csv, cfg.seed)
            if split == "train":
                ds = few_shot_subset(ds, task.name, cfg.train_fraction)   # val and test stay complete
            loaders[split][task.task_id] = DataLoader(
                ds, batch_size=cfg.batch_size, shuffle=split == "train", num_workers=cfg.num_workers,
                pin_memory=device.type == "cuda")
            if split == "train" and not task.multilabel and hasattr(ds, "labels"):
                weights[task.task_id] = class_weights(ds.labels, task.num_classes)

    run_name = cfg.run_name or f"{cfg.method}_{'+'.join(cfg.tasks)}"
    tracker = Tracker(cfg, Path(cfg.output_dir) / run_name)
    params = count_parameters(model)
    print(f"{run_name}: {params['trainable']:,} trainable / {params['total']:,} parameters "
          f"({params['trainable_pct']:.3f}%) on {device}")

    with EfficiencyMeter() as meter:
        best = fit(cfg, model, loaders["train"], loaders["val"], weights, tracker)
    predictions: dict = {}
    test_metrics = evaluate(model, loaders["test"], device, predictions=predictions)
    np.savez_compressed(tracker.run_dir / "test_predictions.npz",
                        **{f"{task}_{key}": array for task, (logits, labels) in predictions.items()
                           for key, array in (("logits", logits), ("labels", labels))})

    results = {
        "method": cfg.method,
        "tasks": cfg.tasks,
        "config": asdict(cfg),
        "test_metrics": test_metrics,
        "params": params,
        "params_trained_tasks": count_task_parameters(model, [get_task(t).task_id for t in cfg.tasks]),
        "train_sizes": {task: len(loaders["train"][get_task(task).task_id].dataset) for task in cfg.tasks},
        "train_seconds": meter.seconds,
        "peak_gpu_mb": meter.peak_gpu_mb,
        **best,
    }
    (tracker.run_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    tracker.summary({"test": test_metrics})
    tracker.finish()
    print(json.dumps(test_metrics, indent=2))
    return results


if __name__ == "__main__":
    main()
