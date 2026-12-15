"""One small classification head per task, identical for every method so comparisons stay fair."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class MultiTaskHead(nn.Module):
    """Head `t` = LayerNorm + Linear(embed_dim, num_classes[t]). Heads are indexed by task id."""

    def __init__(self, embed_dim: int, num_classes: Sequence[int]):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, c)) for c in num_classes
        )

    def forward(self, features: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.heads[task_id](features)
