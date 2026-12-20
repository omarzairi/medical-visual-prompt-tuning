"""Parameter count of the trained tasks only (results.json key `params_trained_tasks`)."""

import json

import pytest

from evaluation.metrics import count_parameters, count_task_parameters
from models import build_model
from training import train

TINY, DIM, BLOCKS = "vit_tiny_patch16_224", 192, 12
HEAD_BRATS = 2 * DIM + DIM * 4 + 4                       # LayerNorm + Linear(192, 4)


def _model(method, **kwargs):
    return build_model(method, TINY, False, 32, (14, 4, 7), **kwargs)


@pytest.mark.parametrize("method, own_trainable", [
    ("linear_probe", HEAD_BRATS),
    ("vpt_deep", HEAD_BRATS + BLOCKS * 10 * DIM),
    ("vpt_shallow", HEAD_BRATS + 10 * DIM),
    ("adapter", HEAD_BRATS + BLOCKS * (DIM * 8 + 8 + 8 * DIM + DIM)),
])
def test_single_task_counts_only_its_own_modules(method, own_trainable):
    model = _model(method, n_prompts=10, adapter_bottleneck=8)
    counted = count_task_parameters(model, [1])
    assert counted["trainable"] == own_trainable
    assert counted["trainable"] < count_parameters(model)["trainable"]
    backbone = sum(p.numel() for p in model.backbone.parameters())
    assert counted["total"] == backbone + own_trainable


def test_shared_prompts_count_for_every_task():
    model = _model("vpt_deep", n_prompts=10, n_shared_prompts=5)
    assert count_task_parameters(model, [1])["trainable"] == HEAD_BRATS + BLOCKS * 10 * DIM   # 5 shared + 5 own


def test_full_finetune_counts_the_backbone_and_one_head():
    model = _model("full_finetune")
    counted = count_task_parameters(model, [1])
    assert counted["trainable"] == counted["total"] == sum(p.numel() for p in model.backbone.parameters()) + HEAD_BRATS


@pytest.mark.parametrize("method", ["linear_probe", "vpt_deep", "adapter", "full_finetune"])
def test_all_tasks_equals_the_existing_count(method):
    model = _model(method, adapter_bottleneck=8)
    assert count_task_parameters(model, [0, 1, 2]) == count_parameters(model)


def test_results_json_has_both_counts(fake_ham_root, tmp_path):
    train.main(["--config", "configs/ham10000_linear_probe.yaml", "--set", f"backbone={TINY}", "pretrained=false",
                "image_size=32", "batch_size=8", "num_workers=0", "splits_dir=null", "epochs=1",
                "max_steps_per_epoch=2", "method=vpt_deep", "n_prompts=2", "run_name=p",
                f"output_dir={tmp_path.as_posix()}", f"data_root.ham10000={fake_ham_root.as_posix()}"])
    saved = json.loads((tmp_path / "p" / "results.json").read_text())
    assert saved["params"]["trainable"] == 3 * BLOCKS * 2 * DIM + (2 * DIM + DIM * 14 + 14) + HEAD_BRATS + (2 * DIM + DIM * 7 + 7)
    assert saved["params_trained_tasks"]["trainable"] == BLOCKS * 2 * DIM + 2 * DIM + DIM * 7 + 7
