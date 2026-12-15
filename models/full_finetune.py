"""Baseline 1 — full fine-tuning. TODO(team).

What to build
-------------
Every weight of the ViT is trained, plus the task heads. `build_model("full_finetune", ...)` already
loads the backbone with `freeze=False`, so this can be as small as `LinearProbe` with trainable weights.

Things to get right
-------------------
- Learning rate ~100x smaller than for prompts/heads: `lr: 1.0e-5` for the backbone (a second param
  group with ~1e-3 for the heads is a common trick). Make it a config, e.g. `configs/<task>_full_finetune.yaml`.
- It is the expensive baseline: use AMP (`amp: true`), smaller batches, and data subsets
  (ChestX-ray14 20-30k images); save checkpoints, Kaggle sessions stop after 12 h.
- `best.pt` will hold the whole backbone (~330 MB): keep it out of git (`*.pt` is ignored).

Tests to add (tests/test_models.py): output shapes for the three tasks; all parameters trainable.
"""

from __future__ import annotations

from models.base import MultiTaskModel


class FullFineTune(MultiTaskModel):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(team): full fine-tuning — see models/full_finetune.py docstring")
