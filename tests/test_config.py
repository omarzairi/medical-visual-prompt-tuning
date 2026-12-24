import pytest

from training.config import Config, load_config

HAM_LP = "configs/ham10000_linear_probe.yaml"


def test_base_inheritance():
    cfg = load_config(HAM_LP)
    assert isinstance(cfg, Config)
    assert cfg.method == "linear_probe" and cfg.tasks == ["ham10000"]
    assert cfg.lr == 1e-3 and cfg.seed == 42


def test_overrides_are_typed():
    cfg = load_config(HAM_LP, ["lr=0.01", "amp=false", "epochs=3", "data_root.ham10000=/kaggle/input/x"])
    assert cfg.lr == 0.01 and cfg.amp is False and cfg.epochs == 3
    assert cfg.data_root["ham10000"] == "/kaggle/input/x"
    assert cfg.data_root["brats2020"] == "data/raw/brats2020"


def test_typo_key_in_yaml_fails_loudly(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("method: vpt_deep\nn_prompt: 5\n")
    with pytest.raises(KeyError, match="n_prompts"):
        load_config(path)


def test_typo_override_fails_loudly():
    with pytest.raises(KeyError, match="lr"):
        load_config("configs/base.yaml", ["lrr=1"])


def test_unknown_task_fails_loudly():
    with pytest.raises(KeyError, match="ham10000"):
        load_config("configs/base.yaml", ["tasks=[skin]"])


def test_override_without_equals_fails():
    with pytest.raises(ValueError):
        load_config("configs/base.yaml", ["lr"])


def test_multitask_template_lists_all_tasks():
    cfg = load_config("configs/vpt_deep_multitask.yaml")
    assert cfg.method == "vpt_deep" and cfg.tasks == ["chestxray14", "brats2020", "ham10000"]


def test_scientific_notation_override_is_a_float():
    cfg = load_config(HAM_LP, ["lr=1e-3", "weight_decay=5e-2", "epochs=3"])
    assert cfg.lr == 0.001 and isinstance(cfg.lr, float) and cfg.weight_decay == 0.05


def test_single_task_without_brackets_is_a_list():
    """`--set tasks=ham10000` (or `tasks: ham10000` in YAML) used to fail with "unknown task 'h'"."""
    cfg = load_config("configs/base.yaml", ["tasks=ham10000"])
    assert cfg.tasks == ["ham10000"]


def test_full_finetune_config_has_a_small_backbone_rate():
    cfg = load_config("configs/full_finetune_multitask.yaml")
    assert cfg.method == "full_finetune" and cfg.backbone_lr == 1e-5 and cfg.lr == 1e-3
    assert load_config("configs/base.yaml").backbone_lr is None


def test_adapter_config():
    cfg = load_config("configs/adapter_multitask.yaml", ["adapter_scale=1e-1"])
    assert cfg.method == "adapter" and cfg.adapter_bottleneck == 64 and cfg.adapter_scale == 0.1


def test_multitask_sampling_and_loss_weights_from_overrides():
    cfg = load_config(HAM_LP, ["task_sampling=sqrt", "task_loss_weights.ham10000=2", "task_loss_weights.brats2020=0.5"])
    assert cfg.task_sampling == "sqrt"
    assert cfg.task_loss_weights == {"ham10000": 2.0, "brats2020": 0.5}


def test_defaults_are_equal_sampling_and_no_loss_weights():
    cfg = load_config(HAM_LP)
    assert cfg.task_sampling == "equal" and cfg.task_loss_weights == {}


def test_unknown_sampling_fails_loudly():
    with pytest.raises(KeyError, match="proportional"):
        load_config(HAM_LP, ["task_sampling=random"])


def test_loss_weight_for_unknown_task_fails_loudly():
    with pytest.raises(KeyError, match="unknown task"):
        load_config(HAM_LP, ["task_loss_weights.skin=2"])


def test_train_fraction_defaults_to_the_whole_training_split():
    assert load_config(HAM_LP).train_fraction == 1.0


def test_train_fraction_reads_scientific_notation_as_a_number():
    assert load_config(HAM_LP, ["train_fraction=1e-2"]).train_fraction == 0.01


@pytest.mark.parametrize("fraction", ["0", "1.5"])
def test_train_fraction_outside_zero_one_fails_loudly(fraction):
    with pytest.raises(ValueError, match="train_fraction"):
        load_config(HAM_LP, [f"train_fraction={fraction}"])
