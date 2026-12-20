"""The shared training loop: every method is trained and evaluated by exactly this code.

- AdamW on the trainable parameters only, cosine learning-rate schedule (per step)
- mixed precision (autocast + GradScaler) on CUDA only
- multi-task: round-robin batches, one task per batch (each batch uses its own prompts and head)
- keeps the best epoch (mean over tasks of macro-F1, or mean AUC for multi-label) and saves only the
  trained tensors to `<run_dir>/best.pt`
"""

from __future__ import annotations

import math
import random
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.common import TASK_BY_ID, TaskSpec
from evaluation.metrics import classification_metrics

TASK_BY_NAME = {t.name: t for t in TASK_BY_ID.values()}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


SAMPLING_EXPONENT = {"equal": 0.0, "sqrt": 0.5, "proportional": 1.0}


def task_schedule(sizes: dict[int, int], steps_per_task: int, sampling: str = "equal") -> list[int]:
    """The order of tasks for one epoch of multi-task training.

    The epoch always has `steps_per_task * n_tasks` batches, whatever the strategy, so strategies cost the
    same compute. They differ in how the batches are shared, in proportion to `size ** exponent`:
    `equal` (0: same number per task), `sqrt` (0.5) or `proportional` (1: big datasets get more).
    Every task gets at least one batch, and each task's batches are spread evenly over the epoch.
    """
    if sampling not in SAMPLING_EXPONENT:
        raise ValueError(f"unknown sampling {sampling!r}; valid: {', '.join(SAMPLING_EXPONENT)}")
    tasks = sorted(sizes)
    total = steps_per_task * len(tasks)
    weights = np.array([max(sizes[t], 1) ** SAMPLING_EXPONENT[sampling] for t in tasks], dtype=float)
    ideal = weights / weights.sum() * total
    counts = np.floor(ideal).astype(int)
    for i in np.argsort(-(ideal - counts), kind="stable")[: total - counts.sum()]:  # largest remainders
        counts[i] += 1
    for i in np.nonzero(counts == 0)[0]:  # a tiny task still gets one batch, taken from the biggest
        counts[counts.argmax()] -= 1
        counts[i] = 1
    # Smooth weighted round-robin: deterministic, and with equal counts it is plain t0, t1, t2, t0, ...
    current, schedule = np.zeros(len(tasks)), []
    for _ in range(total):
        current += counts
        pick = int(current.argmax())
        current[pick] -= total
        schedule.append(tasks[pick])
    return schedule


def round_robin(loaders: dict[int, DataLoader], steps_per_task: int | None = None,
                sampling: str = "equal") -> Iterator[tuple[int, tuple]]:
    """Yield `(task_id, batch)` following `task_schedule`: with `equal` sampling t0, t1, t2, t0, ...

    `steps_per_task` defaults to the length of the shortest loader, so with `equal` sampling a big dataset
    cannot dominate; a loader that runs out restarts.
    """
    steps = steps_per_task or min(len(loader) for loader in loaders.values())
    iterators = {t: iter(loader) for t, loader in loaders.items()}
    for t in task_schedule({t: len(loader) for t, loader in loaders.items()}, steps, sampling):
        try:
            batch = next(iterators[t])
        except StopIteration:
            iterators[t] = iter(loaders[t])
            batch = next(iterators[t])
        yield t, batch


def compute_loss(logits: torch.Tensor, labels: torch.Tensor, task: TaskSpec,
                 class_weight: torch.Tensor | None = None, task_weight: float = 1.0) -> torch.Tensor:
    """BCE for the multi-label task, (class-weighted) cross-entropy otherwise, times `task_weight`."""
    if task.multilabel:
        return task_weight * F.binary_cross_entropy_with_logits(logits, labels.float())
    return task_weight * F.cross_entropy(logits, labels, weight=class_weight)


def primary_metric(task: TaskSpec) -> str:
    return "mean_auc" if task.multilabel else "macro_f1"


@torch.no_grad()
def evaluate(model: nn.Module, loaders: dict[int, DataLoader], device: torch.device,
             predictions: dict[str, tuple[np.ndarray, np.ndarray]] | None = None) -> dict[str, dict[str, float]]:
    """Metrics per task name. If `predictions` is a dict, it also receives `{task: (logits, labels)}`
    in the loader's order (unshuffled loaders: row i is dataset item i)."""
    model.eval()
    results = {}
    for task_id, loader in loaders.items():
        task = TASK_BY_ID[task_id]
        logits, labels = [], []
        for images, y, _ in loader:
            logits.append(model(images.to(device), task_id).float().cpu())
            labels.append(y)
        logits, labels = torch.cat(logits).numpy(), torch.cat(labels).numpy()
        if predictions is not None:
            predictions[task.name] = (logits, labels)
        results[task.name] = classification_metrics(logits, labels, multilabel=task.multilabel)
    return results


def _score(metrics: dict[str, dict[str, float]]) -> float:
    values = [m[primary_metric(TASK_BY_NAME[name])] for name, m in metrics.items()]
    values = [v for v in values if not math.isnan(v)]
    return float(np.mean(values)) if values else -math.inf



def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def param_groups(model: nn.Module, lr: float, backbone_lr: float | None = None) -> list[dict]:
    """AdamW groups of the trainable parameters. With `backbone_lr`, trainable `backbone.*` weights (full
    fine-tuning) get that rate and everything else (heads, prompts, adapters) gets `lr`; else one group."""
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if backbone_lr is None:
        return [{"params": [p for _, p in trainable], "lr": lr}]
    backbone = [p for n, p in trainable if n.startswith("backbone.")]
    rest = [p for n, p in trainable if not n.startswith("backbone.")]
    return [g for g in ({"params": rest, "lr": lr}, {"params": backbone, "lr": backbone_lr}) if g["params"]]


def fit(cfg, model: nn.Module, train_loaders: dict[int, DataLoader], val_loaders: dict[int, DataLoader],
        class_weights: dict[int, torch.Tensor], tracker) -> dict:
    """Train for `cfg.epochs`, keep the best epoch's weights in the model and in `best.pt`."""
    device = next(model.parameters()).device
    use_amp = cfg.amp and device.type == "cuda"
    optimizer = torch.optim.AdamW(param_groups(model, cfg.lr, cfg.backbone_lr), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    steps_per_task = cfg.max_steps_per_epoch or min(len(loader) for loader in train_loaders.values())
    total_steps = max(1, cfg.epochs * steps_per_task * len(train_loaders))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    weights = {t: w.to(device) for t, w in class_weights.items()}

    best = {"score": -math.inf, "epoch": 0, "state": trainable_state(model)}
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for task_id, (images, labels, _) in round_robin(train_loaders, steps_per_task, cfg.task_sampling):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images, task_id)
            task = TASK_BY_ID[task_id]
            loss = compute_loss(logits.float(), labels, task, weights.get(task_id),
                                task_weight=cfg.task_loss_weights.get(task.name, 1.0))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())

        val = evaluate(model, val_loaders, device)
        score = _score(val)
        tracker.log({"epoch": epoch, "train_loss": float(np.mean(losses)), "lr": scheduler.get_last_lr()[0],
                     "val_score": score, "val": val}, step=epoch)
        print(f"epoch {epoch}/{cfg.epochs}  loss {np.mean(losses):.4f}  val score {score:.4f}")
        if score > best["score"] or best["epoch"] == 0:
            best = {"score": score, "epoch": epoch, "state": trainable_state(model)}
            torch.save(best["state"], tracker.run_dir / "best.pt")

    model.load_state_dict(best["state"], strict=False)
    return {"best_epoch": best["epoch"], "best_val_score": best["score"]}
