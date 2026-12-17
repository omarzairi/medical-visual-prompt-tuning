import math

import pytest
import torch

from evaluation.interpretability import attention_rollout, gradcam, mask_overlap_score
from models import build_model

TINY = "vit_tiny_patch16_224"
METHODS = ["linear_probe", "vpt_deep", "vpt_shallow"]


@pytest.fixture(params=METHODS)
def model(request):
    torch.manual_seed(0)
    return build_model(request.param, TINY, False, 32, (14, 4, 7), 3)


def test_rollout_shape_and_range(model):
    heatmap = attention_rollout(model, torch.randn(3, 32, 32), task_id=1)
    assert heatmap.shape == (32, 32)
    assert heatmap.min() >= 0 and math.isclose(float(heatmap.max()), 1.0, rel_tol=1e-5)


def test_rollout_batch(model):
    assert attention_rollout(model, torch.randn(2, 3, 32, 32), task_id=0).shape == (2, 32, 32)


def test_rollout_matches_timms_own_attention():
    """The recomputed attention must equal the matrix timm computes on its non-fused path."""
    model = build_model("vpt_deep", TINY, False, 32, (14, 4, 7), 3).eval()
    attn = model.backbone.blocks[0].attn
    from evaluation.interpretability import _attention_weights
    x = torch.randn(1, 1 + 3 + 4, attn.qkv.in_features)
    attn.fused_attn = False
    captured = {}
    handle = attn.attn_drop.register_forward_hook(lambda m, i, o: captured.setdefault("w", o))
    with torch.no_grad():
        attn(x)
        torch.testing.assert_close(_attention_weights(attn, x), captured["w"])
    handle.remove()


def test_rollout_removes_its_hooks(model):
    attention_rollout(model, torch.randn(3, 32, 32), task_id=2)
    assert all(not block.attn._forward_pre_hooks for block in model.backbone.blocks)


@pytest.mark.parametrize("target", [None, 3])
def test_gradcam_shape_and_range(model, target):
    heatmap = gradcam(model, torch.randn(3, 32, 32), task_id=1, target=target)
    assert heatmap.shape == (32, 32)
    assert heatmap.min() >= 0 and heatmap.max() <= 1


def test_gradcam_multilabel_task(model):
    assert gradcam(model, torch.randn(2, 3, 32, 32), task_id=0, target=13).shape == (2, 32, 32)


def test_overlap_is_one_when_heatmap_equals_mask():
    mask = torch.zeros(20, 20)
    mask[5:9, 5:9] = 1                                  # 4% of the image, less than top_frac
    assert mask_overlap_score(mask, mask) == 1.0


def test_overlap_is_zero_when_heatmap_misses_the_tumour():
    mask = torch.zeros(20, 20)
    mask[:5, :5] = 1
    heatmap = torch.zeros(20, 20)
    heatmap[10:, 10:] = 1
    assert mask_overlap_score(heatmap, mask) == 0.0


def test_overlap_counts_the_top_fraction():
    mask = torch.zeros(10, 10)
    mask[:5] = 1                                        # tumour = top half (50 pixels)
    heatmap = torch.arange(100, 0, -1).float().view(10, 10)   # hottest = first rows
    assert mask_overlap_score(heatmap, mask, top_frac=0.2) == 1.0       # top 20 = rows 0-1, in the tumour
    assert mask_overlap_score(-heatmap, mask, top_frac=0.2) == 0.0      # top 20 = rows 8-9, outside
    heatmap[0, :5] = -1                                 # 5 of the hottest 20 pixels now outside the tumour
    heatmap[9, :5] = 1000
    assert mask_overlap_score(heatmap, mask, top_frac=0.2) == 0.75


def test_overlap_resizes_the_heatmap():
    mask = torch.zeros(32, 32)
    mask[:16] = 1
    heatmap = torch.zeros(8, 8)
    heatmap[:4] = 1
    assert mask_overlap_score(heatmap, mask) == 1.0


def test_overlap_of_empty_mask_is_nan():
    assert math.isnan(mask_overlap_score(torch.rand(8, 8), torch.zeros(8, 8)))