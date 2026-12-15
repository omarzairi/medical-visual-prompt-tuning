"""The pretrained Vision Transformer shared by every method.

Default: ViT-B/16 pretrained on ImageNet-21k (`vit_base_patch16_224.augreg_in21k` in timm),
12 blocks, embedding size 768, ~86M parameters.
"""

from __future__ import annotations

import timm
import torch.nn as nn

DEFAULT_BACKBONE = "vit_base_patch16_224.augreg_in21k"


def load_backbone(name: str = DEFAULT_BACKBONE, pretrained: bool = True, img_size: int | None = None,
                  freeze: bool = True) -> nn.Module:
    """A timm ViT without its classifier: `backbone(x)` returns the [CLS] features, shape (B, embed_dim)."""
    kwargs = {"img_size": img_size} if img_size else {}
    backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, **kwargs)
    if freeze:
        for p in backbone.parameters():
            p.requires_grad = False
    return backbone
