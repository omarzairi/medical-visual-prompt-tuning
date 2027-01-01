import json

import pytest
import torch

from evaluation.interpretability import attention_rollout, gradcam
from experiments.backbones import to_markdown
from experiments.run_ablations import plan, study_runs
from models import build_model
from models.vit_backbone import load_backbone
from models.visual_prompt import VPTDeep, VPTShallow

DINO = "vit_tiny_patch16_dinov3_qkvb"          # same family as DINOv3 ViT-B: rotary positions + 4 register tokens


@pytest.fixture(scope="module")
def dino():
    torch.manual_seed(0)
    return load_backbone(DINO, pretrained=False, img_size=64).eval()


@pytest.mark.parametrize("method", [VPTDeep, VPTShallow])
def test_zero_prompts_reproduce_dinov3_exactly(dino, method):
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(method(dino, n_prompts=0).eval().features(x, 0), dino(x), atol=1e-5)


@pytest.mark.parametrize("method", [VPTDeep, VPTShallow])
def test_prompts_do_not_move_the_patches(dino, method):
    """Prompts that attention cannot see must leave the features unchanged: patches keep their own positions."""
    x, model = torch.randn(2, 3, 64, 64), method(dino, n_prompts=3).eval()
    hide = torch.zeros(1, 1, 1, 5 + 3 + 16)
    hide[..., 5:8] = float("-inf")
    forwards = [(b.attn, b.attn.forward) for b in dino.blocks]
    try:
        for attn, forward in forwards:
            attn.forward = lambda t, rope=None, attn_mask=None, is_causal=False, f=forward: f(t, rope, hide)
        with torch.no_grad():
            features = model.features(x, 0)
    finally:
        for attn, _ in forwards:
            del attn.forward
    with torch.no_grad():
        assert torch.allclose(features, dino(x), atol=1e-4)


def test_heatmaps_work_with_registers_and_rotary_positions(dino):
    model, x = VPTDeep(dino, n_prompts=3).eval(), torch.randn(3, 64, 64)
    assert attention_rollout(model, x, 0).shape == (64, 64) and gradcam(model, x, 1).shape == (64, 64)


def test_adapters_say_they_do_not_support_dinov3():
    with pytest.raises(ValueError, match="adapter"):
        build_model("adapter", DINO, pretrained=False, img_size=64)


def test_unpretrained_biomedclip_is_a_vit_with_clip_normalisation():
    vit = load_backbone("biomedclip", pretrained=False)
    assert vit.embed_dim == 768 and len(vit.blocks) == 12 and vit.pretrained_cfg["mean"][0] == pytest.approx(0.48145466)


def test_backbone_study_changes_only_the_backbone_and_stays_out_of_all():
    runs = plan("backbones", [42])
    assert [r.name for r in runs] == ["h2_multi_s42", "bb_dinov3_s42", "bb_biomedclip_s42"]
    assert len({r.config for r in runs}) == 1
    assert not any(r.name.startswith("bb_") for r in study_runs("all"))


def test_table_compares_the_encoders(tmp_path):
    for name, seed, value in (("h2_multi_s42", 42, .7), ("h2_multi_s43", 43, .8), ("bb_dinov3_s42", 42, .9)):
        (tmp_path / name).mkdir()
        metrics = {"ham10000": {"balanced_accuracy": value, "macro_f1": value, "macro_auroc": value, "auroc": value}}
        (tmp_path / name / "results.json").write_text(json.dumps({"config": {"seed": seed}, "test_metrics": metrics}))
    table = to_markdown(tmp_path)
    assert "| ViT-B/16 (ImageNet) | 2 | 0.750 ± 0.071 |" in table and "| DINOv3 | 1 | 0.900 |" in table
    assert "BiomedCLIP" not in table
