import pytest
import torch

from models import build_model
from models.linear_probe import LinearProbe
from models.vit_backbone import DEFAULT_BACKBONE, load_backbone

TINY = "vit_tiny_patch16_224"


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    return load_backbone(TINY, pretrained=False, img_size=32)


def test_default_backbone_is_the_subjects_vit():
    assert DEFAULT_BACKBONE == "vit_base_patch16_224.augreg_in21k"


def test_backbone_is_frozen_and_headless(tiny):
    assert not any(p.requires_grad for p in tiny.parameters())
    assert tiny(torch.randn(2, 3, 32, 32)).shape == (2, tiny.embed_dim)


def test_linear_probe_output_shape_per_task(tiny):
    model = LinearProbe(tiny)
    x = torch.randn(2, 3, 32, 32)
    assert [model(x, t).shape for t in (0, 1, 2)] == [(2, 14), (2, 4), (2, 7)]


def test_linear_probe_trains_only_heads(tiny):
    trainable = [n for n, p in LinearProbe(tiny).named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("head.") for n in trainable)


def test_build_model_linear_probe():
    model = build_model("linear_probe", TINY, False, 32, (14, 4, 7), 10)
    assert isinstance(model, LinearProbe)


def test_unknown_method_lists_valid_ones():
    with pytest.raises(KeyError, match="vpt_deep"):
        build_model("lora", TINY, False, 32, (14, 4, 7), 10)


def test_stub_loaders_export_class_names():
    from data.brats_loader import BRATS_CLASSES
    from data.chestxray_loader import CHEST_CLASSES

    assert len(CHEST_CLASSES) == 14 and "Hernia" in CHEST_CLASSES
    assert BRATS_CLASSES == ("no_tumour", "necrotic_core", "edema", "enhancing_tumour")

# --- Full fine-tuning ---------------------------------------------------------------------------------

def test_full_finetune_output_shape_per_task():
    model = build_model("full_finetune", TINY, False, 32, (14, 4, 7))
    x = torch.randn(2, 3, 32, 32)
    assert [model(x, t).shape for t in (0, 1, 2)] == [(2, 14), (2, 4), (2, 7)]


def test_full_finetune_trains_every_parameter(tiny):
    from models.full_finetune import FullFineTune

    model = FullFineTune(tiny)  # even from a frozen backbone
    assert all(p.requires_grad for p in model.parameters())


# --- Adapters (AdaptFormer) -----------------------------------------------------------------------------

def test_adapter_output_shape_per_task():
    model = build_model("adapter", TINY, False, 32, (14, 4, 7))
    x = torch.randn(2, 3, 32, 32)
    assert [model(x, t).shape for t in (0, 1, 2)] == [(2, 14), (2, 4), (2, 7)]


def test_adapter_trains_only_adapters_and_heads(tiny):
    from models.adapter_layers import AdapterViT

    trainable = [n for n, p in AdapterViT(tiny).named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith(("adapters.", "head.")) for n in trainable)
    assert any(n.startswith("adapters.") for n in trainable)


def test_adapter_starts_as_the_frozen_backbone(tiny):
    from models.adapter_layers import AdapterViT

    model = AdapterViT(tiny).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(model.features(x, 1), tiny(x), atol=1e-6)


def test_adapter_parameter_count_matches_adaptformer():
    from models.adapter_layers import Adapter

    per_block = sum(p.numel() for p in Adapter(768, 64).parameters())
    assert per_block == 768 * 64 + 64 + 64 * 768 + 768  # ~99K, so ~1.19M per task over 12 blocks


def test_adapter_task_only_updates_its_own_adapters(tiny):
    from models.adapter_layers import AdapterViT

    model = AdapterViT(tiny)
    model(torch.randn(2, 3, 32, 32), 2).sum().backward()
    got_grad = {i for i, task in enumerate(model.adapters) if any(p.grad is not None for p in task.parameters())}
    assert got_grad == {2}


def test_build_model_passes_adapter_settings():
    model = build_model("adapter", TINY, False, 32, (14, 4, 7), adapter_bottleneck=8, adapter_scale=0.5)
    adapter = model.adapters[0][0]
    assert adapter.down.out_features == 8 and adapter.scale == 0.5
