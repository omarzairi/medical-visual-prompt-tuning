"""Experiment configuration: one flat YAML file per run, with inheritance and command-line overrides.

    # configs/my_run.yaml
    base: base.yaml          # optional: load this file first (path relative to this YAML)
    method: vpt_deep
    n_prompts: 50

    python -m training.train --config configs/my_run.yaml --set lr=5e-3 data_root.ham10000=/kaggle/input/x

Unknown keys are errors, so a typo never silently falls back to a default.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Sequence

import yaml

from data.common import TASKS
from models import METHODS
from models.vit_backbone import DEFAULT_BACKBONE
from training.engine import SAMPLING_EXPONENT


@dataclass
class Config:
    method: str = "linear_probe"
    tasks: list[str] = field(default_factory=lambda: ["ham10000"])
    data_root: dict[str, str] = field(default_factory=lambda: {t: f"data/raw/{t}" for t in TASKS})
    splits_dir: str | None = "data/splits"      # uses <splits_dir>/<task>_split.csv when it exists
    backbone: str = DEFAULT_BACKBONE
    pretrained: bool = True
    image_size: int = 224
    n_prompts: int = 10
    n_shared_prompts: int = 0                   # VPT-Deep: prompts per block shared by all tasks (H2)
    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3                            # heads, prompts, adapters
    backbone_lr: float | None = None            # full fine-tuning: rate of the backbone (e.g. 1e-5)
    adapter_bottleneck: int = 64                # AdaptFormer: hidden size of each adapter
    adapter_scale: float = 0.1                  # AdaptFormer: factor on the adapter output
    weight_decay: float = 1e-4
    num_workers: int = 2
    amp: bool = True                            # mixed precision, only used on CUDA
    seed: int = 42
    max_steps_per_epoch: int | None = None      # batches per task per epoch (None: shortest loader)
    train_fraction: float = 1.0                 # few-shot: share of training patients / lesions kept
    sequence_dropout: float = 0.0               # BraTS2020: share of training slices with MRI sequences hidden
    task_sampling: str = "equal"                # multi-task: equal | sqrt | proportional to dataset size
    task_loss_weights: dict[str, float] = field(default_factory=dict)  # multi-task: loss factor per task (1)
    output_dir: str = "runs"
    run_name: str | None = None                 # default: <method>_<tasks>
    wandb: bool = False
    wandb_project: str = "medical-visual-prompt-tuning"


FIELDS = {f.name for f in fields(Config)}
DICT_FIELDS = ("data_root", "task_loss_weights")  # keyed by task; also set one entry: data_root.ham10000=...


def _merge(values: dict, key: str, value) -> None:
    head, _, sub = key.partition(".")
    if head not in FIELDS:
        raise KeyError(f"unknown config key {head!r}; valid keys: {', '.join(sorted(FIELDS))}")
    if sub:
        if head not in DICT_FIELDS:
            raise KeyError(f"only {' and '.join(DICT_FIELDS)} accept a dotted key, got {key!r}")
        values.setdefault(head, {})[sub] = value
    elif head in DICT_FIELDS:
        values.setdefault(head, {}).update(value or {})
    else:
        values[head] = value


def _read_yaml(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = raw.pop("base", None)
    values = _read_yaml(path.parent / base) if base else {}
    for key, value in raw.items():
        _merge(values, key, value)
    return values


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> Config:
    values = _read_yaml(Path(path))
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        _merge(values, key.strip(), yaml.safe_load(raw))
    data_root = Config().data_root | {k: str(v) for k, v in values.pop("data_root", {}).items()}
    for name in ("lr", "weight_decay", "backbone_lr", "adapter_scale", "train_fraction", "sequence_dropout"):  # YAML reads "1e-3" (no dot) as a string
        if values.get(name) is not None:
            values[name] = float(values[name])
    if isinstance(values.get("tasks"), str):  # "tasks=ham10000" means ["ham10000"]
        values["tasks"] = [values["tasks"]]
    loss_weights = {k: float(v) for k, v in values.pop("task_loss_weights", {}).items()}
    cfg = Config(**values, data_root=data_root, task_loss_weights=loss_weights)
    for task in [*cfg.tasks, *cfg.data_root, *cfg.task_loss_weights]:
        if task not in TASKS:
            raise KeyError(f"unknown task {task!r}; valid tasks: {', '.join(TASKS)}")
    if cfg.task_sampling not in SAMPLING_EXPONENT:
        raise KeyError(f"unknown task_sampling {cfg.task_sampling!r}; valid: {', '.join(SAMPLING_EXPONENT)}")
    if not 0 < cfg.train_fraction <= 1:
        raise ValueError(f"train_fraction must be in (0, 1], got {cfg.train_fraction}")
    if not 0 <= cfg.sequence_dropout <= 1:
        raise ValueError(f"sequence_dropout must be in [0, 1], got {cfg.sequence_dropout}")
    if cfg.method not in METHODS:
        raise KeyError(f"unknown method {cfg.method!r}; valid methods: {', '.join(METHODS)}")
    return cfg
