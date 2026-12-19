"""Adaptation methods. Every model is a `MultiTaskModel`: `model(x, task_id) -> logits`."""

from __future__ import annotations

from typing import Sequence

from models.base import DEFAULT_NUM_CLASSES, MultiTaskModel
from models.vit_backbone import DEFAULT_BACKBONE, load_backbone

METHODS = ("linear_probe", "vpt_deep", "vpt_shallow", "full_finetune", "adapter")


def build_model(method: str, backbone_name: str = DEFAULT_BACKBONE, pretrained: bool = True,
                img_size: int | None = None, num_classes: Sequence[int] = DEFAULT_NUM_CLASSES,
                n_prompts: int = 10, n_shared_prompts: int = 0, adapter_bottleneck: int = 64,
                adapter_scale: float = 0.1) -> MultiTaskModel:
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; valid methods: {', '.join(METHODS)}")
    # Full fine-tuning is the only method that trains the backbone.
    backbone = load_backbone(backbone_name, pretrained, img_size, freeze=method != "full_finetune")
    if method == "linear_probe":
        from models.linear_probe import LinearProbe
        return LinearProbe(backbone, num_classes)
    if method == "full_finetune":
        from models.full_finetune import FullFineTune
        return FullFineTune(backbone, num_classes)
    if method == "adapter":
        from models.adapter_layers import AdapterViT
        return AdapterViT(backbone, num_classes, bottleneck=adapter_bottleneck, scale=adapter_scale)
    from models.visual_prompt import VPTDeep, VPTShallow
    if method == "vpt_deep":
        return VPTDeep(backbone, num_classes, n_prompts=n_prompts, n_shared_prompts=n_shared_prompts)
    if n_shared_prompts:
        raise ValueError("n_shared_prompts is only implemented for vpt_deep")
    return VPTShallow(backbone, num_classes, n_prompts=n_prompts)
