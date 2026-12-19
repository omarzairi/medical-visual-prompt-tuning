"""Baseline 1 — full fine-tuning: every weight of the ViT is trained, plus the task heads.

`build_model("full_finetune", ...)` loads the backbone with `freeze=False`; the model itself is the
linear probe's forward with a trainable backbone. In multi-task runs the three tasks share (and all
update) the one backbone; only the heads are per task.

Learning rates: the backbone needs a rate ~100x smaller than the heads, or the pretrained features are
destroyed in the first steps. `training.engine.fit` puts the `backbone.*` parameters in their own AdamW
group with `backbone_lr` (configs/*_full_finetune.yaml: 1e-5) and the heads at `lr` (1e-3). Both groups
follow the same cosine schedule.

Cost: ~86M trainable parameters, so use AMP, batch 32 and data subsets on Kaggle. `best.pt` holds the
whole backbone (~330 MB) and stays out of git (`*.pt` is ignored).
"""

from __future__ import annotations

import torch

from models.base import MultiTaskModel


class FullFineTune(MultiTaskModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for p in self.parameters():   # also when the caller passed a frozen backbone
            p.requires_grad = True

    def features(self, x: torch.Tensor, task_id: int) -> torch.Tensor:
        return self.backbone(x)  # [CLS] features, backbone trained
