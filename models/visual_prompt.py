"""The proposed method — Visual Prompt Tuning (Jia et al., ECCV 2022): VPT-Deep, plus VPT-Shallow below.

The ViT stays frozen. Each task owns a set of learnable prompt tokens for every block:
`prompts[task][layer]` has shape (n_prompts, embed_dim). Before block 0 the task's prompts are inserted
right after the [CLS] token; before every later block the previous prompts are *replaced* by that
block's fresh prompts (VPT-Deep). Only prompts and task heads are trained (~0.3M of ~86M for 3 tasks).

Fix of the subject's sample code: it concatenated [CLS, prompts, patches] straight after `patch_embed`
and never added the positional embeddings, which breaks a pretrained ViT. Here the token sequence goes
through the backbone's own `_pos_embed` first (adds [CLS] + positions), and prompts are inserted after
it (prompts get no position). `tests/test_visual_prompt.py` checks that with 0 prompts the model
reproduces the backbone exactly.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from models.base import DEFAULT_NUM_CLASSES, MultiTaskModel
from models.vit_backbone import embed, rope_with_prompts, run_block


class VPTDeep(MultiTaskModel):
    """`n_prompts` tokens per block: the first `n_shared_prompts` are shared by every task (trained by all
    of them, so knowledge can move between tasks, hypothesis H2), the rest belong to the task.
    `n_shared_prompts=0` (default) is plain VPT-Deep with fully separate prompts per task.
    """

    def __init__(self, backbone: nn.Module, num_classes: Sequence[int] = DEFAULT_NUM_CLASSES,
                 n_prompts: int = 10, init_range: float = 0.1, n_shared_prompts: int = 0):
        super().__init__(backbone, num_classes)
        if not 0 <= n_shared_prompts <= n_prompts:
            raise ValueError(f"n_shared_prompts must be between 0 and n_prompts={n_prompts}, got {n_shared_prompts}")
        self.n_prompts = n_prompts
        self.n_shared_prompts = n_shared_prompts
        n_tasks, n_layers, dim = len(num_classes), len(backbone.blocks), backbone.embed_dim
        n_task_prompts = n_prompts - n_shared_prompts
        # One Parameter per task (not one shared tensor): a task absent from the batch gets no gradient
        # at all, so AdamW's momentum and weight decay leave its prompts untouched.
        self.prompts = nn.ParameterList(
            nn.Parameter(torch.empty(n_layers, n_task_prompts, dim).uniform_(-init_range, init_range))
            for _ in range(n_tasks))
        self.shared_prompts = (
            nn.Parameter(torch.empty(n_layers, n_shared_prompts, dim).uniform_(-init_range, init_range))
            if n_shared_prompts else None)

    def block_prompts(self, task_id: int, layer: int) -> torch.Tensor:
        """The (n_prompts, dim) tokens inserted before `layer`: shared ones first, then the task's."""
        own = self.prompts[task_id][layer]
        return own if self.shared_prompts is None else torch.cat([self.shared_prompts[layer], own])

    def features(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        vit = self.backbone
        # Same steps as timm's forward_features, with prompts added per block after [CLS] (and the registers).
        x, rope = embed(vit, x)
        rope, batch, prefix = rope_with_prompts(rope, self.n_prompts), x.shape[0], vit.num_prefix_tokens
        for i, block in enumerate(vit.blocks):
            prompt = self.block_prompts(task_id, i).expand(batch, -1, -1)
            rest = x[:, prefix:] if i == 0 else x[:, prefix + self.n_prompts:]  # drop the previous block's prompts
            x = run_block(block, torch.cat([x[:, :prefix], prompt, rest], dim=1), rope)
        x = vit.norm(x)
        return x[:, 0]


class VPTShallow(MultiTaskModel):
    """VPT-Shallow: each task's prompts are inserted once, before block 0, and carried through every block.

    Only `n_prompts x embed_dim` parameters per task (7.7K for ViT-B with 10 prompts), against
    `n_blocks` times more for VPT-Deep. Reported next to VPT-Deep; the VPT paper finds Deep stronger.
    """

    def __init__(self, backbone: nn.Module, num_classes: Sequence[int] = DEFAULT_NUM_CLASSES,
                 n_prompts: int = 10, init_range: float = 0.1):
        super().__init__(backbone, num_classes)
        self.n_prompts = n_prompts
        dim = backbone.embed_dim
        # One Parameter per task, for the same reason as VPTDeep.
        self.prompts = nn.ParameterList(
            nn.Parameter(torch.empty(n_prompts, dim).uniform_(-init_range, init_range))
            for _ in range(len(num_classes)))

    def features(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        vit = self.backbone
        x, rope = embed(vit, x)
        rope, prefix = rope_with_prompts(rope, self.n_prompts), vit.num_prefix_tokens
        prompt = self.prompts[task_id].expand(x.shape[0], -1, -1)
        x = torch.cat([x[:, :prefix], prompt, x[:, prefix:]], dim=1)
        for block in vit.blocks:
            x = run_block(block, x, rope)
        x = vit.norm(x)
        return x[:, 0]
