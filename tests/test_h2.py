import json

import pytest
import torch

from experiments.h2_multitask_vs_single import h2_table, load_h2_runs, to_markdown
from models import build_model
from models.visual_prompt import VPTDeep
from models.vit_backbone import load_backbone
from training.config import load_config

TINY = "vit_tiny_patch16_224"


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    return load_backbone(TINY, pretrained=False, img_size=32)


def test_shared_prompts_count(tiny):
    model = VPTDeep(tiny, n_prompts=10, n_shared_prompts=4)
    assert model.shared_prompts.shape == (12, 4, 192)
    assert all(p.shape == (12, 6, 192) for p in model.prompts)


def test_block_prompts_put_shared_first(tiny):
    model = VPTDeep(tiny, n_prompts=10, n_shared_prompts=4)
    tokens = model.block_prompts(1, 3)
    assert tokens.shape == (10, 192)
    torch.testing.assert_close(tokens[:4], model.shared_prompts[3])
    torch.testing.assert_close(tokens[4:], model.prompts[1][3])


def test_every_task_updates_the_shared_prompts(tiny):
    model = VPTDeep(tiny, n_prompts=4, n_shared_prompts=2)
    for task_id in (0, 1, 2):
        model.zero_grad()
        model(torch.randn(2, 3, 32, 32), task_id).sum().backward()
        assert model.shared_prompts.grad.abs().sum() > 0
        assert model.prompts[task_id].grad.abs().sum() > 0


def test_no_shared_prompts_keeps_the_old_model(tiny):
    model = VPTDeep(tiny, n_prompts=10)
    assert model.shared_prompts is None
    assert {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad} == {"prompts", "head"}


def test_fully_shared_prompts_are_allowed(tiny):
    model = VPTDeep(tiny, n_prompts=3, n_shared_prompts=3).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(model.features(x, 0), model.features(x, 2))   # same prompts, same features


def test_too_many_shared_prompts_fail(tiny):
    with pytest.raises(ValueError, match="n_shared_prompts"):
        VPTDeep(tiny, n_prompts=4, n_shared_prompts=5)


def test_build_model_passes_shared_prompts():
    model = build_model("vpt_deep", TINY, False, 32, (14, 4, 7), 6, n_shared_prompts=2)
    assert model.shared_prompts.shape[1] == 2
    with pytest.raises(ValueError, match="vpt_deep"):
        build_model("vpt_shallow", TINY, False, 32, (14, 4, 7), 6, n_shared_prompts=2)


@pytest.mark.parametrize("task", ["chestxray14", "brats2020", "ham10000"])
def test_single_task_configs_match_the_multitask_one(task):
    multi = load_config("configs/h2_multitask.yaml")
    single = load_config(f"configs/h2_single_{task}.yaml")
    assert single.tasks == [task] and len(multi.tasks) == 3
    for key in ("method", "n_prompts", "n_shared_prompts", "epochs", "max_steps_per_epoch", "lr"):
        assert getattr(single, key) == getattr(multi, key)
    assert 0 < multi.n_shared_prompts < multi.n_prompts


def _fake_run(runs, name, tasks, seed, values):
    run = runs / name
    run.mkdir(parents=True)
    metrics = {t: {"mean_auc" if t == "chestxray14" else "macro_f1": v} for t, v in zip(tasks, values)}
    (run / "results.json").write_text(json.dumps({"tasks": tasks, "config": {"seed": seed}, "test_metrics": metrics}))


def test_h2_table(tmp_path):
    tasks = ["chestxray14", "brats2020", "ham10000"]
    for seed, shift in ((42, 0.0), (43, 0.02)):
        _fake_run(tmp_path, f"h2_multi_s{seed}", tasks, seed, [0.80 + shift, 0.70 + shift, 0.60 + shift])
        for task, value in zip(tasks, (0.78, 0.71, 0.55)):
            _fake_run(tmp_path, f"h2_single_{task}_s{seed}", [task], seed, [value + shift])
    _fake_run(tmp_path, "vpt_deep_ham10000", ["ham10000"], 42, [0.99])          # not an H2 run: ignored
    table = h2_table(load_h2_runs(tmp_path))
    assert table["task"].tolist() == tasks
    assert table["metric"].tolist() == ["mean_auc", "macro_f1", "macro_f1"]
    assert table["delta"].round(3).tolist() == [0.02, -0.01, 0.05]
    assert (table["single_count"] == 2).all() and (table["multi_count"] == 2).all()
    assert "| chestxray14 | mean_auc |" in to_markdown(table)


def test_h2_table_with_only_one_setting(tmp_path):
    _fake_run(tmp_path, "h2_single_ham10000_s42", ["ham10000"], 42, [0.5])
    table = h2_table(load_h2_runs(tmp_path))
    assert table["multi_mean"].isna().all() and "—" in to_markdown(table)