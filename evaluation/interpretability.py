"""Interpretability: where does the model look? (hypothesis H3).

- `attention_rollout`: Abnar & Zuidema 2020 (arXiv:2005.00928). Uses only the attention weights, so it
  explains the frozen ViT + prompts, not one class.
- `gradcam`: Grad-CAM (Selvaraju et al. 2017) through the `grad-cam` package, for one class.
- `mask_overlap_score`: the BraTS "attention quality score": share of the hottest pixels inside the tumour.

Every method of this repo works: the [CLS] token, then `model.n_prompts` prompt tokens (VPT only),
then the 14x14 patch tokens. Maps are returned in [0, 1] at the input size: `(H, W)` for one image
`(3, H, W)`, `(B, H, W)` for a batch.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import apply_rot_embed_cat


def _prefix_tokens(model) -> int:
    """[CLS] (+ registers, if any) + the prompt tokens of VPT models."""
    return getattr(model.backbone, "num_prefix_tokens", 1) + getattr(model, "n_prompts", 0)


def _as_batch(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    return (x.unsqueeze(0), True) if x.dim() == 3 else (x, False)


def _normalise(maps: torch.Tensor) -> torch.Tensor:
    """Scale each map of a (B, H, W) batch to [0, 1]."""
    flat = maps.flatten(1)
    low, high = flat.min(1, keepdim=True).values, flat.max(1, keepdim=True).values
    return ((flat - low) / (high - low).clamp(min=1e-8)).view_as(maps)


def _attention_weights(attn: nn.Module, x: torch.Tensor, rope: torch.Tensor | None = None) -> torch.Tensor:
    """softmax(q k^T / sqrt(d)) of a timm `Attention` for its input x, shape (B, heads, N, N).

    Recomputed from `attn.qkv` because timm's fused attention never materialises the matrix.
    """
    batch, n_tokens, _ = x.shape
    head_dim = getattr(attn, "head_dim", attn.qkv.out_features // 3 // attn.num_heads)
    qkv = attn.qkv(x)
    if getattr(attn, "q_bias", None) is not None:
        qkv = qkv + torch.cat((attn.q_bias, attn.k_bias, attn.v_bias))
    qkv = qkv.reshape(batch, n_tokens, 3, attn.num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, _ = qkv.unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    if rope is not None:                                        # DINOv3: rotate all tokens after the prefix
        n, half = attn.num_prefix_tokens, getattr(attn, "rotate_half", False)
        q, k = (torch.cat([t[:, :, :n], apply_rot_embed_cat(t[:, :, n:], rope, half=half)], dim=2) for t in (q, k))
    return ((q * attn.scale) @ k.transpose(-2, -1)).softmax(dim=-1)


@torch.no_grad()
def attention_rollout(model, x: torch.Tensor, task_id: int, head_fusion: str = "mean") -> torch.Tensor:
    """Attention rollout of the [CLS] token over the image patches, upsampled to the input size.

    Per block: fuse the heads (mean or max), add the identity for the residual connection, re-normalise
    the rows, and multiply the blocks from first to last. The [CLS] row, restricted to the patch tokens
    (prompt columns dropped), is the map. With VPT-Deep the prompts are replaced at every block, so the
    flow through prompt positions is approximate; the patch columns are exact.
    """
    x, single = _as_batch(x)
    model.eval()
    captured: list[torch.Tensor] = []
    hooks = [block.attn.register_forward_pre_hook(
        lambda module, args, kwargs: captured.append(_attention_weights(module, args[0], kwargs.get("rope"))),
        with_kwargs=True)
        for block in model.backbone.blocks]
    try:
        model(x, task_id)
    finally:
        for hook in hooks:
            hook.remove()

    rollout = None
    for weights in captured:
        fused = weights.mean(1) if head_fusion == "mean" else weights.amax(1)
        fused = fused + torch.eye(fused.shape[-1], device=fused.device)
        fused = fused / fused.sum(-1, keepdim=True)
        rollout = fused if rollout is None else fused @ rollout
    grid = model.backbone.patch_embed.grid_size
    cls_to_patches = rollout[:, 0, _prefix_tokens(model):]
    maps = cls_to_patches.reshape(-1, 1, *grid)
    maps = F.interpolate(maps, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    maps = _normalise(maps)
    return maps[0] if single else maps


class _FixedTask(nn.Module):
    """`model(x, task_id)` as a one-argument module, as the grad-cam package expects."""

    def __init__(self, model: nn.Module, task_id: int):
        super().__init__()
        self.model, self.task_id = model, task_id

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x, self.task_id)


def gradcam(model, x: torch.Tensor, task_id: int, target: int | None = None) -> torch.Tensor:
    """Grad-CAM for class `target` (default: the highest logit) at the last block's `norm1`.

    The tokens there are [CLS], prompts, patches; the reshape keeps only the patches as a 14x14 map.
    """
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    x, single = _as_batch(x)
    # With a frozen backbone (linear probe) nothing before the head needs a gradient, so the
    # activations would have none: asking for the input's gradient makes them flow.
    x = x.detach().clone().requires_grad_(True)
    model.eval()
    n_prefix = _prefix_tokens(model)
    grid = model.backbone.patch_embed.grid_size

    def reshape_transform(tokens: torch.Tensor) -> torch.Tensor:
        patches = tokens[:, n_prefix:, :]
        return patches.reshape(tokens.shape[0], *grid, tokens.shape[-1]).permute(0, 3, 1, 2)

    targets = None if target is None else [ClassifierOutputTarget(target)] * x.shape[0]
    with GradCAM(model=_FixedTask(model, task_id), target_layers=[model.backbone.blocks[-1].norm1],
                 reshape_transform=reshape_transform) as cam:
        maps = torch.from_numpy(np.ascontiguousarray(cam(input_tensor=x, targets=targets))).float()
    maps = _normalise(maps)
    return maps[0] if single else maps


def mask_overlap_score(heatmap: torch.Tensor, mask: torch.Tensor, top_frac: float = 0.2) -> float:
    """Share of the hottest pixels of `heatmap` that fall inside the tumour `mask` (1.0 = all of them).

    Hottest pixels = the top `top_frac` of the image, capped at the tumour's area: a small tumour
    cannot hold 20% of the image, and a perfect heatmap must still score 1.0. The heatmap is resized
    to the mask if needed. Returns NaN for an empty mask (no tumour): leave those slices out.
    """
    heatmap = torch.as_tensor(heatmap, dtype=torch.float32)
    mask = torch.as_tensor(mask) > 0
    if heatmap.shape != mask.shape:
        heatmap = F.interpolate(heatmap[None, None], size=mask.shape, mode="bilinear", align_corners=False)[0, 0]
    area = int(mask.sum())
    if area == 0:
        return float("nan")
    k = min(math.ceil(top_frac * mask.numel()), area)
    hottest = heatmap.flatten().topk(k).indices
    return float(mask.flatten()[hottest].float().mean())
