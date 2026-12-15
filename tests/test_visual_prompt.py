import pytest
import torch

from models import build_model
from models.visual_prompt import VPTDeep
from models.vit_backbone import load_backbone

TINY = "vit_tiny_patch16_224"


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    return load_backbone(TINY, pretrained=False, img_size=32)


def test_zero_prompts_reproduce_backbone_cls(tiny):
    """Regression test for the subject's sample code, which skipped the positional embeddings."""
    model = VPTDeep(tiny, n_prompts=0).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(model.features(x, 2), tiny.forward_features(x)[:, 0])


def test_only_prompts_and_heads_are_trainable(tiny):
    model = VPTDeep(tiny)
    trainable = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"prompts", "head"}


def test_prompt_parameter_count(tiny):
    # 3 tasks x 12 blocks x 10 prompt tokens x 192 dims (ViT-Tiny)
    assert sum(p.numel() for p in VPTDeep(tiny, n_prompts=10).prompts) == 3 * 12 * 10 * 192


def test_tasks_use_different_prompts(tiny):
    model = VPTDeep(tiny).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert not torch.allclose(model.features(x, 1), model.features(x, 2))


def test_output_shapes(tiny):
    model = VPTDeep(tiny, n_prompts=4)
    x = torch.randn(2, 3, 32, 32)
    assert [model(x, t).shape for t in (0, 1, 2)] == [(2, 14), (2, 4), (2, 7)]


def test_prompts_receive_gradients(tiny):
    model = VPTDeep(tiny, n_prompts=4)
    model(torch.randn(2, 3, 32, 32), 2).sum().backward()
    assert model.prompts[2].grad.abs().sum() > 0
    assert model.prompts[0].grad is None


def test_build_model_vpt_deep():
    model = build_model("vpt_deep", TINY, False, 32, (14, 4, 7), 5)
    assert isinstance(model, VPTDeep) and model.n_prompts == 5


def test_vpt_shallow_is_a_team_todo():
    with pytest.raises(NotImplementedError, match="visual_prompt.py"):
        build_model("vpt_shallow", TINY, False, 32, (14, 4, 7), 5)


def test_training_step_leaves_other_tasks_prompts_unchanged(tiny):
    """AdamW momentum / weight decay must not move the prompts of a task that is not in the batch."""
    model = VPTDeep(tiny, n_prompts=2)
    before = model.prompts[2].detach().clone()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        model(torch.randn(2, 3, 32, 32), 0).sum().backward()
        optimizer.step()
    torch.testing.assert_close(model.prompts[2].detach(), before)
