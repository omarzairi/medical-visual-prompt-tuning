"""Run logging: always a local `metrics.jsonl`, plus Weights & Biases when `wandb: true`."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path


def flatten(metrics: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}/"))
        else:
            flat[name] = value
    return flat


class Tracker:
    def __init__(self, cfg, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_file = self.run_dir / "metrics.jsonl"
        self.metrics_file.write_text("")
        self.wandb_run = None
        if cfg.wandb:
            import wandb
            self.wandb_run = wandb.init(project=cfg.wandb_project, name=self.run_dir.name, config=asdict(cfg))

    def log(self, metrics: dict, step: int) -> None:
        flat = flatten(metrics)
        with self.metrics_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **flat}) + "\n")
        if self.wandb_run is not None:
            self.wandb_run.log(flat, step=step)

    def summary(self, metrics: dict) -> None:
        if self.wandb_run is not None:
            self.wandb_run.summary.update(flatten(metrics))

    def finish(self) -> None:
        if self.wandb_run is not None:
            self.wandb_run.finish()
