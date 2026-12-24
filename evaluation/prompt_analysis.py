"""What do the visual prompts learn, and how much does the frozen ViT use them? (notebook 03)

- `prompt_norms`: mean L2 norm of each task's prompt tokens, block by block. Every prompt starts at about
  the same norm (uniform init), so the blocks where the norm grew are where the task had to steer the ViT.
- `task_prompt_similarity`: cosine similarity between the tasks' *mean* prompt token, block by block.
  The mean, because token order carries no meaning: each task's tokens start from independent random
  values, so token i of one task has no counterpart in another. Close to 0 = the tasks push the ViT in
  unrelated directions at that depth; high = they share a direction (to discuss with H2).
- `attention_budget`: how the [CLS] token splits its attention between itself, the prompt tokens and the
  image patches, block by block (mean over images and heads). Works for every method: 0 on prompts
  when the model has none.

The plots return matplotlib `Figure` objects built without pyplot: a notebook shows them inline and
`fig.savefig(...)` writes them, whatever the backend.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.figure import Figure

from data.common import TASK_BY_ID
from evaluation.interpretability import _as_batch, _attention_weights
from models.visual_prompt import VPTDeep, VPTShallow

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")  # categorical slots 1-4, colour-blind safe, fixed order
GRID = "#e5e5e5"


def _check_vpt(model: nn.Module) -> None:
    if not isinstance(model, (VPTDeep, VPTShallow)):
        raise TypeError(f"{type(model).__name__} has no prompt tokens; prompt analysis needs a VPT model")


def _own_prompts(model: nn.Module, task_id: int) -> torch.Tensor:
    """The task's own tokens (shared ones excluded), as (blocks, tokens, dim): 1 block for VPT-Shallow."""
    tokens = model.prompts[task_id].detach()
    return tokens if tokens.dim() == 3 else tokens.unsqueeze(0)


def _task_name(task_id: int) -> str:
    return TASK_BY_ID[task_id].name if task_id in TASK_BY_ID else f"task {task_id}"


def prompt_tokens(model: nn.Module, task_id: int) -> torch.Tensor:
    """Every token the task inserts, as (blocks, n_prompts, dim): shared tokens first for VPT-Deep."""
    _check_vpt(model)
    if isinstance(model, VPTDeep):
        return torch.stack([model.block_prompts(task_id, i) for i in range(len(model.backbone.blocks))]).detach()
    return _own_prompts(model, task_id)


def prompt_norms(model: nn.Module) -> pd.DataFrame:
    """Mean token norm, one row per block, one column per task (+ `shared` for shared VPT-Deep tokens)."""
    _check_vpt(model)
    columns = {_task_name(t): _own_prompts(model, t).norm(dim=-1).mean(-1).cpu().numpy()
               for t in range(len(model.prompts))}
    shared = getattr(model, "shared_prompts", None)
    if shared is not None:
        columns["shared"] = shared.detach().norm(dim=-1).mean(-1).cpu().numpy()
    return pd.DataFrame(columns).rename_axis("block")


def task_prompt_similarity(model: nn.Module) -> np.ndarray:
    """(blocks, tasks, tasks) cosine similarity between the tasks' mean own prompt token per block."""
    _check_vpt(model)
    means = torch.stack([_own_prompts(model, t).mean(1) for t in range(len(model.prompts))], dim=1)
    means = F.normalize(means, dim=-1)
    return (means @ means.transpose(1, 2)).cpu().numpy()


@torch.no_grad()
def attention_budget(model: nn.Module, x: torch.Tensor, task_id: int) -> pd.DataFrame:
    """Share of the [CLS] attention on [CLS] itself, the prompt tokens and the patches: one row per block,
    columns `cls`, `prompts`, `patches` (each row sums to 1)."""
    x, _ = _as_batch(x)
    model.eval()
    n_prefix = getattr(model.backbone, "num_prefix_tokens", 1)
    n_prompts = getattr(model, "n_prompts", 0)
    rows: list[dict[str, float]] = []

    def record(module, args):
        cls_row = _attention_weights(module, args[0])[:, :, 0].mean((0, 1))  # mean over images and heads
        rows.append({"cls": cls_row[:n_prefix].sum().item(),
                     "prompts": cls_row[n_prefix:n_prefix + n_prompts].sum().item(),
                     "patches": cls_row[n_prefix + n_prompts:].sum().item()})

    hooks = [block.attn.register_forward_pre_hook(record) for block in model.backbone.blocks]
    try:
        model(x.to(next(model.parameters()).device), task_id)
    finally:
        for hook in hooks:
            hook.remove()
    return pd.DataFrame(rows, columns=["cls", "prompts", "patches"]).rename_axis("block")


def _style(ax) -> None:
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_prompt_norms(norms: pd.DataFrame):
    """One line per task (and for the shared tokens) across the blocks."""
    fig = Figure(figsize=(7, 3.6))
    ax = fig.subplots()
    for colour, column in zip(SERIES, norms.columns):
        ax.plot(norms.index, norms[column], color=colour, linewidth=2, marker="o", markersize=6, label=column)
    ax.set(xlabel="block", ylabel="mean token norm", title="Prompt token norm per block")
    _style(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(norms.columns))
    fig.tight_layout()
    return fig


def plot_task_similarity(similarity: np.ndarray):
    """One line per pair of tasks: cosine similarity of their mean prompt token across the blocks."""
    fig = Figure(figsize=(7, 3.6))
    ax = fig.subplots()
    blocks = np.arange(similarity.shape[0])
    for colour, (a, b) in zip(SERIES, combinations(range(similarity.shape[1]), 2)):
        ax.plot(blocks, similarity[:, a, b], color=colour, linewidth=2, marker="o", markersize=6,
                label=f"{_task_name(a)} · {_task_name(b)}")
    ax.axhline(0, color="#9c9c9c", linewidth=1)
    ax.set(xlabel="block", ylabel="cosine similarity", ylim=(-1, 1), title="How alike are the tasks' prompts?")
    _style(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    return fig


def plot_attention_budget(budgets: dict[str, pd.DataFrame]):
    """One panel per task (or method): stacked shares of the [CLS] attention across the blocks."""
    fig = Figure(figsize=(4.2 * len(budgets), 3.6))
    axes = fig.subplots(1, len(budgets), sharey=True, squeeze=False)
    labels = {"cls": "[CLS]", "prompts": "prompts", "patches": "image patches"}
    for ax, (name, budget) in zip(axes[0], budgets.items()):
        ax.stackplot(budget.index, *(budget[c] for c in labels), labels=list(labels.values()),
                     colors=SERIES[:3], edgecolor="white", linewidth=2)
        ax.set(title=name, xlabel="block", ylim=(0, 1), xlim=(budget.index[0], budget.index[-1]))
        _style(ax)
    axes[0, 0].set_ylabel("share of [CLS] attention")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig
