import pytest
import torch

from data import build_dataset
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


@pytest.mark.parametrize("method, filename", [
    ("adapter", "adapter_layers.py"),
    ("full_finetune", "full_finetune.py"),
])
def test_stub_methods_point_to_their_file(method, filename):
    with pytest.raises(NotImplementedError, match=filename):
        build_model(method, TINY, False, 32, (14, 4, 7), 10)


def test_unknown_method_lists_valid_ones():
    with pytest.raises(KeyError, match="vpt_deep"):
        build_model("lora", TINY, False, 32, (14, 4, 7), 10)


@pytest.mark.parametrize("task, filename", [
    ("chestxray14", "chestxray_loader.py"),
    ("brats2020", "brats_loader.py"),
])
def test_stub_datasets_point_to_their_file(task, filename, tmp_path):
    with pytest.raises(NotImplementedError, match=filename):
        build_dataset(task, tmp_path, "train", None)


def test_stub_loaders_export_class_names():
    from data.brats_loader import BRATS_CLASSES
    from data.chestxray_loader import CHEST_CLASSES

    assert len(CHEST_CLASSES) == 14 and "Hernia" in CHEST_CLASSES
    assert BRATS_CLASSES == ("no_tumour", "necrotic_core", "edema", "enhancing_tumour")
