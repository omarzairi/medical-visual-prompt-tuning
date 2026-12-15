"""Baseline 3 — adapter layers (AdaptFormer, Chen et al., NeurIPS 2022). TODO(team).

What to build
-------------
Keep the ViT frozen and add a small trainable bottleneck next to the MLP of each of the 12 blocks:

    adapter(x) = up(ReLU(down(LayerNorm-ed x))) * scale        # down: 768 -> 64, up: 64 -> 768
    block output = x + attn(...) ;  x = x + mlp(norm2(x)) + adapter(x)

- bottleneck 64, scale 0.1, `up` initialised to zero (the model starts as the frozen ViT);
- one set of adapters per task (like prompts) or one shared set — decide and document it;
- trainable: adapters + heads only (~99k parameters per block, ~1.2M per set).

Implementation hint: wrap each `self.backbone.blocks[i]` in a module whose forward calls the original
block's `attn`, `mlp`, `norm1`, `norm2`, `ls1`, `ls2` (timm `Block`) and adds the adapter branch.
Reference code: https://github.com/ShoufaChen/AdaptFormer

Tests to add (tests/test_models.py): output shapes for the three tasks; only adapter + head
parameters trainable; with `up` at zero the features equal the frozen backbone's.
"""

from __future__ import annotations

from models.base import MultiTaskModel


class AdapterViT(MultiTaskModel):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("TODO(team): AdaptFormer adapters — see models/adapter_layers.py docstring")
