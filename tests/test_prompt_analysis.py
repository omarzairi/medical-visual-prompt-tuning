import numpy as np
import pytest
import torch

from evaluation.interpretability import _attention_weights
from evaluation.prompt_analysis import (attention_budget, plot_attention_budget, plot_prompt_norms,
                                        plot_task_similarity, prompt_norms, prompt_tokens, task_prompt_similarity)
from models import build_model

TINY = "vit_tiny_patch16_224"
TASK_NAMES = ["chestxray14", "brats2020", "ham10000"]


def _model(method, **kwargs):
    torch.manual_seed(0)
    return build_model(method, TINY, False, 32, **kwargs).eval()


def test_deep_prompts_have_one_set_per_block_with_shared_tokens_first():
    model = _model("vpt_deep", n_prompts=4, n_shared_prompts=1)
    tokens = prompt_tokens(model, 2)
    assert tokens.shape == (12, 4, 192)
    torch.testing.assert_close(tokens[5, 0], model.shared_prompts[5, 0])
    torch.testing.assert_close(tokens[5, 1:], model.prompts[2][5])


def test_shallow_prompts_are_one_set_before_block_zero():
    model = _model("vpt_shallow", n_prompts=3)
    assert prompt_tokens(model, 0).shape == (1, 3, 192)


def test_models_without_prompts_are_rejected():
    with pytest.raises(TypeError, match="VPT"):
        prompt_tokens(_model("linear_probe"), 0)


def test_prompt_norms_are_the_mean_token_norm_per_layer_and_task():
    model = _model("vpt_deep", n_prompts=2)
    with torch.no_grad():
        model.prompts[0].fill_(1.0)
    norms = prompt_norms(model)
    assert list(norms.columns) == TASK_NAMES and list(norms.index) == list(range(12))
    np.testing.assert_allclose(norms["chestxray14"], 192 ** 0.5, rtol=1e-6)


def test_prompt_norms_show_the_shared_tokens_as_their_own_column():
    norms = prompt_norms(_model("vpt_deep", n_prompts=4, n_shared_prompts=2))
    assert list(norms.columns) == [*TASK_NAMES, "shared"]


def test_task_similarity_is_one_for_identical_prompts():
    model = _model("vpt_deep", n_prompts=3)
    with torch.no_grad():
        model.prompts[1].copy_(model.prompts[0])
    sim = task_prompt_similarity(model)
    assert sim.shape == (12, 3, 3)
    np.testing.assert_allclose(sim[:, 0, 1], 1.0, atol=1e-6)
    np.testing.assert_allclose(np.diagonal(sim, axis1=1, axis2=2), 1.0, atol=1e-6)
    np.testing.assert_allclose(sim, sim.transpose(0, 2, 1), atol=1e-6)


def test_task_similarity_ignores_the_order_of_the_prompt_tokens():
    model = _model("vpt_deep", n_prompts=3)
    with torch.no_grad():
        model.prompts[1].copy_(model.prompts[0].flip(1))  # same tokens, other order
    np.testing.assert_allclose(task_prompt_similarity(model)[:, 0, 1], 1.0, atol=1e-6)


@pytest.mark.parametrize("method", ["vpt_deep", "vpt_shallow"])
def test_attention_budget_splits_the_cls_attention_of_every_block(method):
    model = _model(method, n_prompts=4)
    budget = attention_budget(model, torch.randn(2, 3, 32, 32), task_id=2)
    assert list(budget.columns) == ["cls", "prompts", "patches"] and len(budget) == 12
    np.testing.assert_allclose(budget.sum(axis=1), 1.0, rtol=1e-5)
    assert (budget["prompts"] > 0).all()


def test_attention_budget_without_prompts_has_none_on_prompts():
    budget = attention_budget(_model("linear_probe"), torch.randn(2, 3, 32, 32), task_id=0)
    assert (budget["prompts"] == 0).all()
    np.testing.assert_allclose(budget.sum(axis=1), 1.0, rtol=1e-5)


def test_attention_budget_matches_the_cls_row_of_block_zero():
    model = _model("vpt_shallow", n_prompts=4)
    x = torch.randn(2, 3, 32, 32)
    vit = model.backbone
    with torch.no_grad():
        tokens = vit.norm_pre(vit._pos_embed(vit.patch_embed(x)))
        tokens = torch.cat([tokens[:, :1], model.prompts[0].expand(2, -1, -1), tokens[:, 1:]], dim=1)
        cls_row = _attention_weights(vit.blocks[0].attn, vit.blocks[0].norm1(tokens))[:, :, 0].mean((0, 1))
    first = attention_budget(model, x, task_id=0).iloc[0]
    assert first["cls"] == pytest.approx(cls_row[0].item(), rel=1e-5)
    assert first["prompts"] == pytest.approx(cls_row[1:5].sum().item(), rel=1e-5)
    assert first["patches"] == pytest.approx(cls_row[5:].sum().item(), rel=1e-5)


def test_plots_return_figures():
    model = _model("vpt_deep", n_prompts=2)
    norms_fig = plot_prompt_norms(prompt_norms(model))
    budgets = {name: attention_budget(model, torch.randn(1, 3, 32, 32), i) for i, name in enumerate(TASK_NAMES)}
    budget_fig = plot_attention_budget(budgets)
    sim_fig = plot_task_similarity(task_prompt_similarity(model))
    assert norms_fig.axes and len(budget_fig.axes) == 3
    assert len(sim_fig.axes[0].get_legend_handles_labels()[1]) == 3  # one line per pair of tasks
