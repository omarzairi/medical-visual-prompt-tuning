"""Baseline 3 — adapter layers (AdaptFormer, Chen et al., NeurIPS 2022).

The ViT stays frozen. Next to the MLP of each of the 12 blocks sits a small trainable bottleneck, in
parallel (AdaptFormer's "parallel" design):

    a = up(ReLU(down(norm2(x)))) * scale            # down: 768 -> 64, up: 64 -> 768
    x = x + attn(norm1(x)) ;  x = x + mlp(norm2(x)) + a

- The adapter reads the block's own (frozen) `norm2(x)`, the same LayerNorm-ed input as the MLP.
- `up` starts at zero, so before training the model is exactly the frozen ViT (tested).
- **One set of adapters per task**, like the prompts of VPT-Deep: tasks share no trainable weight
  except through the frozen backbone, which keeps the adapter vs. VPT comparison like for like.
  ~99K parameters per block, ~1.19M per task, ~3.6M for the three tasks (~4% of ViT-B).
- Trainable: adapters + heads. The backbone is never modified: blocks are called step by step in
  `features`, so the same backbone object can serve every task.

Reference code: https://github.com/ShoufaChen/AdaptFormer
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from models.base import DEFAULT_NUM_CLASSES, MultiTaskModel


class Adapter(nn.Module):
    """Bottleneck `up(ReLU(down(x))) * scale`; `up` initialised to zero."""

    def __init__(self, dim: int, bottleneck: int = 64, scale: float = 0.1):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.act = nn.ReLU()
        self.up = nn.Linear(bottleneck, dim)
        self.scale = scale
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.act(self.down(x))) * self.scale


class AdapterViT(MultiTaskModel):
    def __init__(self, backbone: nn.Module, num_classes: Sequence[int] = DEFAULT_NUM_CLASSES,
                 bottleneck: int = 64, scale: float = 0.1):
        super().__init__(backbone, num_classes)
        for p in self.backbone.parameters():   # also when the caller passed a trainable backbone
            p.requires_grad = False
        if not hasattr(backbone.blocks[0], "drop_path1") or getattr(backbone, "rope", None) is not None:
            raise ValueError("adapter: only for backbones without rotary positions (not DINOv3)")
        dim, n_layers = backbone.embed_dim, len(backbone.blocks)
        # adapters[task][layer]; one ModuleList per task so an absent task gets no gradient at all.
        self.adapters = nn.ModuleList(
            nn.ModuleList(Adapter(dim, bottleneck, scale) for _ in range(n_layers))
            for _ in range(len(num_classes)))

    @staticmethod
    def _block(block: nn.Module, adapter: Adapter, x: torch.Tensor) -> torch.Tensor:
        # timm Block.forward, with the adapter branch added next to the MLP.
        x = x + block.drop_path1(block.ls1(block.attn(block.norm1(x))))
        h = block.norm2(x)
        return x + block.drop_path2(block.ls2(block.mlp(h))) + adapter(h)

    def features(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        vit = self.backbone
        # Same steps as timm's VisionTransformer.forward_features.
        x = vit.patch_embed(x)
        x = vit._pos_embed(x)
        x = vit.patch_drop(x)
        x = vit.norm_pre(x)
        for block, adapter in zip(vit.blocks, self.adapters[task_id]):
            x = self._block(block, adapter, x)
        x = vit.norm(x)
        return x[:, 0]
