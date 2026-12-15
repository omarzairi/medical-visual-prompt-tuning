"""Interpretability: where does the model look? (hypothesis H3). TODO(team).

What to build
-------------
1. `attention_rollout(model, x, task_id)` — Abnar & Zuidema 2020 (arXiv:2005.00928).
   Collect the attention matrices of the 12 blocks for one image (register forward hooks on
   `block.attn`, or recompute softmax(q k^T / sqrt(d)) from `attn.qkv`), average the heads, add the
   identity (residual), re-normalise rows, multiply them from the first block to the last, and read
   the row of the [CLS] token over the 196 patch tokens -> a 14x14 map, upsampled to 224x224.
   With VPT the sequence also contains the prompt tokens: drop their columns before reshaping.
2. `gradcam(model, x, task_id, target=None)` — Grad-CAM (Selvaraju et al. 2017) with
   `pytorch-grad-cam` (pip package `grad-cam`); for a ViT pass a `reshape_transform` that drops the
   [CLS] (and prompt) tokens and reshapes 196 tokens to 14x14. Target layer: `blocks[-1].norm1`.
   Wrap the model so its forward takes only `x` (task fixed).
3. `mask_overlap_score(heatmap, mask, top_frac=0.2)` — the "attention quality score" on BraTS:
   share of the `top_frac` hottest pixels of the heatmap that fall inside the tumour mask
   (1.0 = all the attention is on the tumour). Compare full fine-tuning vs VPT-Deep on the same slices.

Figures for the report: image | rollout | Grad-CAM, side by side, for each task and method.
Tests to add: shapes (H, W) of the maps; mask_overlap_score is 1.0 when the heatmap equals the mask.
"""

from __future__ import annotations

import torch


def attention_rollout(model, x: torch.Tensor, task_id: int) -> torch.Tensor:
    raise NotImplementedError("TODO(team): attention rollout — see evaluation/interpretability.py docstring")


def gradcam(model, x: torch.Tensor, task_id: int, target: int | None = None) -> torch.Tensor:
    raise NotImplementedError("TODO(team): Grad-CAM — see evaluation/interpretability.py docstring")


def mask_overlap_score(heatmap: torch.Tensor, mask: torch.Tensor, top_frac: float = 0.2) -> float:
    raise NotImplementedError("TODO(team): tumour-mask overlap score — see evaluation/interpretability.py docstring")
