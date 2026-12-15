"""The interface every adaptation method implements."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from models.multi_task_head import MultiTaskHead

DEFAULT_NUM_CLASSES = (14, 4, 7)  # ChestX-ray14, BraTS2020, HAM10000 (task ids 0, 1, 2)


class MultiTaskModel(nn.Module):
    """A pretrained `backbone` + one head per task.

    Subclasses implement `features(x, task_id) -> (B, embed_dim)` and decide what is trainable;
    `forward(x, task_id)` returns the logits of that task's head.
    """

    def __init__(self, backbone: nn.Module, num_classes: Sequence[int] = DEFAULT_NUM_CLASSES):
        super().__init__()
        self.backbone = backbone
        self.head = MultiTaskHead(backbone.embed_dim, num_classes)

    def features(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.head(self.features(x, task_id), task_id)
