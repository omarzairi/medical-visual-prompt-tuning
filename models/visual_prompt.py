"""The proposed method — Visual Prompt Tuning (Jia et al., ECCV 2022), VPT-Deep variant.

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


class VPTDeep(MultiTaskModel):
    def __init__(self, backbone: nn.Module, num_classes: Sequence[int] = DEFAULT_NUM_CLASSES,
                 n_prompts: int = 10, init_range: float = 0.1):
        super().__init__(backbone, num_classes)
        self.n_prompts = n_prompts
        n_tasks, n_layers, dim = len(num_classes), len(backbone.blocks), backbone.embed_dim
        # One Parameter per task (not one shared tensor): a task absent from the batch gets no gradient
        # at all, so AdamW's momentum and weight decay leave its prompts untouched.
        self.prompts = nn.ParameterList(
            nn.Parameter(torch.empty(n_layers, n_prompts, dim).uniform_(-init_range, init_range))
            for _ in range(n_tasks))

    def features(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        vit = self.backbone
        # Same steps as timm's VisionTransformer.forward_features, with prompts added per block.
        x = vit.patch_embed(x)
        x = vit._pos_embed(x)          # prepends [CLS] and adds positional embeddings
        x = vit.patch_drop(x)
        x = vit.norm_pre(x)
        batch = x.shape[0]
        for i, block in enumerate(vit.blocks):
            prompt = self.prompts[task_id][i].expand(batch, -1, -1)
            rest = x[:, 1:] if i == 0 else x[:, 1 + self.n_prompts:]  # drop the previous block's prompts
            x = block(torch.cat([x[:, :1], prompt, rest], dim=1))
        x = vit.norm(x)
        return x[:, 0]


class VPTShallow(MultiTaskModel):
    """TODO(team): VPT-Shallow — prompts inserted once, before block 0, then kept through all blocks.

    Same as `VPTDeep` but with `prompts` of shape (n_tasks, n_prompts, embed_dim) and no replacement
    inside the loop. Report it next to VPT-Deep (the VPT paper shows Deep is clearly stronger).
    Tests to add: shapes, trainable parameters = prompts + heads, 0 prompts reproduces the backbone.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(team): VPT-Shallow — see VPTShallow in models/visual_prompt.py")
