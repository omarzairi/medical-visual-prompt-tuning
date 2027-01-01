"""The pretrained Vision Transformer shared by every method.

Default: ViT-B/16 pretrained on ImageNet-21k (`vit_base_patch16_224.augreg_in21k` in timm),
12 blocks, embedding size 768, ~86M parameters. Two foundation models of the same size can replace it:

- DINOv3 (Simeoni et al. 2025, arXiv:2508.10104): self-supervised on 1.7 billion web images. Rotary positions and
  4 register tokens. DINOv3 licence: read it before any use outside this course.
- BiomedCLIP (Zhang et al. 2023, arXiv:2303.00915): image-text training on 15 million figures of medical
  articles. Only its image encoder is used. MIT licence.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

DEFAULT_BACKBONE = "vit_base_patch16_224.augreg_in21k"
DINOV3 = "vit_base_patch16_dinov3.lvd1689m"
BIOMEDCLIP = "biomedclip"
BIOMEDCLIP_FILE = ("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "open_clip_pytorch_model.bin")
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def load_backbone(name: str = DEFAULT_BACKBONE, pretrained: bool = True, img_size: int | None = None,
                  freeze: bool = True) -> nn.Module:
    """A timm ViT without its classifier: `backbone(x)` returns the [CLS] features, shape (B, embed_dim)."""
    kwargs = {"img_size": img_size} if img_size else {}
    if name == BIOMEDCLIP:
        backbone = _biomedclip(pretrained, kwargs)
    else:
        backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="token", **kwargs)
    if freeze:
        for p in backbone.parameters():
            p.requires_grad = False
    return backbone


def _biomedclip(pretrained: bool, kwargs: dict) -> nn.Module:
    vit = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, **kwargs)
    vit.pretrained_cfg = {**vit.pretrained_cfg, "mean": CLIP_MEAN, "std": CLIP_STD}
    if pretrained:
        from huggingface_hub import hf_hub_download
        from timm.models.vision_transformer import checkpoint_filter_fn
        state = torch.load(hf_hub_download(*BIOMEDCLIP_FILE), map_location="cpu", weights_only=True)
        prefix = "visual.trunk."
        state = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
        vit.load_state_dict(checkpoint_filter_fn(state, vit))         # strict: a missing tensor is an error
    return vit


def embed(vit: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Image -> (tokens with [CLS], registers and positions; rotary embedding or None)."""
    x = vit._pos_embed(vit.patch_embed(x))
    x, rope = x if isinstance(x, tuple) else (x, None)
    if hasattr(vit, "patch_drop") and rope is None:
        x = vit.patch_drop(x)
    return vit.norm_pre(x), rope


def rope_with_prompts(rope: torch.Tensor | None, n_prompts: int) -> torch.Tensor | None:
    """Add a zero rotation (sin 0, cos 1) for each prompt. timm rotates every token after [CLS] and the
    registers; without these rows the prompts would take the positions of the first patches."""
    if rope is None or n_prompts == 0:
        return rope
    half = rope.shape[-1] // 2
    still = torch.cat([rope.new_zeros(n_prompts, half), rope.new_ones(n_prompts, half)], dim=-1)
    return torch.cat([still, rope])


def run_block(block: nn.Module, x: torch.Tensor, rope: torch.Tensor | None) -> torch.Tensor:
    return block(x) if rope is None else block(x, rope=rope)
