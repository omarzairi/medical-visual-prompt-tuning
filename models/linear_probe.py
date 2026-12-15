"""Baseline 2 — linear probing: the backbone stays frozen, only the task heads are trained."""

from __future__ import annotations

import torch

from models.base import MultiTaskModel


class LinearProbe(MultiTaskModel):
    def features(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.backbone(x)  # [CLS] features of the frozen ViT
