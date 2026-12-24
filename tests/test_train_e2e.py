"""End-to-end smoke runs of the real CLI on synthetic HAM10000 data (CPU, tiny ViT, no network)."""

import json

import numpy as np
import pytest
import torch

from training import train, train_adapter, train_baseline, train_prompt

HAM_LP = "configs/ham10000_linear_probe.yaml"


def _args(config, fake_ham_root, tmp_path, *extra):
    return ["--config", config, "--set",
            "backbone=vit_tiny_patch16_224", "pretrained=false", "image_size=32",
            "batch_size=8", "num_workers=0", "amp=true",  # amp must switch itself off on CPU
            "splits_dir=null",  # synthetic data: never use the committed split files in data/splits/
            f"output_dir={tmp_path.as_posix()}", f"data_root.ham10000={fake_ham_root.as_posix()}",
            *extra]


def test_e2e_linear_probe_cpu(fake_ham_root, tmp_path):
    result = train.main(_args(HAM_LP, fake_ham_root, tmp_path, "epochs=2", "run_name=smoke"))
    run_dir = tmp_path / "smoke"
    assert (run_dir / "best.pt").exists()
    saved = json.loads((run_dir / "results.json").read_text())
    assert saved["method"] == "linear_probe"
    assert {"accuracy", "balanced_accuracy", "macro_f1", "auc"} <= set(result["test_metrics"]["ham10000"])
    assert 0 < result["params"]["trainable"] < result["params"]["total"]
    assert result["train_seconds"] > 0
    assert len((run_dir / "metrics.jsonl").read_text().splitlines()) == 2
    with np.load(run_dir / "test_predictions.npz") as predictions:  # input of experiments.error_analysis
        n_test = len(predictions["ham10000_labels"])
        assert n_test > 0 and predictions["ham10000_logits"].shape == (n_test, 7)


def test_checkpoint_holds_only_trainable_tensors(fake_ham_root, tmp_path):
    train.main(_args(HAM_LP, fake_ham_root, tmp_path, "epochs=1", "run_name=ckpt"))
    state = torch.load(tmp_path / "ckpt" / "best.pt", map_location="cpu")
    assert state and all(k.startswith("head.") for k in state)


@pytest.mark.parametrize("method", ["vpt_deep", "vpt_shallow"])
def test_e2e_vpt_cpu(method, fake_ham_root, tmp_path):
    result = train_prompt.main(_args(HAM_LP, fake_ham_root, tmp_path,
                                     f"method={method}", "n_prompts=2", "epochs=1", "run_name=vpt"))
    assert result["method"] == method
    assert (tmp_path / "vpt" / "results.json").exists()


def test_e2e_full_finetune_cpu(fake_ham_root, tmp_path):
    result = train_baseline.main(_args(HAM_LP, fake_ham_root, tmp_path, "method=full_finetune",
                                       "backbone_lr=1e-5", "epochs=1", "run_name=ft"))
    assert result["params"]["trainable"] == result["params"]["total"]
    state = torch.load(tmp_path / "ft" / "best.pt", map_location="cpu")
    assert any(k.startswith("backbone.") for k in state)


def test_e2e_adapter_cpu(fake_ham_root, tmp_path):
    result = train_adapter.main(_args(HAM_LP, fake_ham_root, tmp_path, "method=adapter",
                                      "adapter_bottleneck=8", "epochs=1", "run_name=ad"))
    assert 0 < result["params"]["trainable"] < result["params"]["total"]
    state = torch.load(tmp_path / "ad" / "best.pt", map_location="cpu")
    assert state and all(k.startswith(("adapters.", "head.")) for k in state)


def test_wrapper_rejects_wrong_method():
    with pytest.raises(ValueError, match="adapter"):
        train_adapter.main(["--config", HAM_LP])


def test_repeated_set_flags_are_all_kept():
    args = train.parse_args(["--config", HAM_LP, "--set", "epochs=1", "--set", "lr=0.1", "seed=3"])
    assert args.set == ["epochs=1", "lr=0.1", "seed=3"]


def test_e2e_task_loss_weight_reaches_the_training_loop(fake_ham_root, tmp_path):
    train.main(_args(HAM_LP, fake_ham_root, tmp_path, "epochs=1", "run_name=w0",
                     "task_sampling=sqrt", "task_loss_weights.ham10000=0"))
    epoch = json.loads((tmp_path / "w0" / "metrics.jsonl").read_text().splitlines()[0])
    assert epoch["train_loss"] == 0.0


def test_e2e_few_shot_trains_on_a_share_of_the_training_split(fake_ham_root, tmp_path):
    full = train.main(_args(HAM_LP, fake_ham_root, tmp_path, "epochs=1", "run_name=full"))
    few = train.main(_args(HAM_LP, fake_ham_root, tmp_path, "epochs=1", "run_name=few", "train_fraction=0.25"))
    n_full, n_few = full["train_sizes"]["ham10000"], few["train_sizes"]["ham10000"]
    assert 0 < n_few < n_full and abs(n_few - 0.25 * n_full) <= 7  # whole lesions (2 images each), so not exact
    saved = json.loads((tmp_path / "few" / "results.json").read_text())
    assert saved["train_sizes"] == {"ham10000": n_few} and saved["config"]["train_fraction"] == 0.25
