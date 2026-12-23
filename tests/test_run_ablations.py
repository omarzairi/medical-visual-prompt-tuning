"""experiments/run_ablations.py: the run plans, their configs, and the skip / continue / summary logic."""

import re
from pathlib import Path

import pytest

from experiments.run_ablations import (
    Run, ablation_runs, command, data_root_overrides, h1_runs, main, plan, run_all,
)
from training import train
from training.config import load_config

ABLATION_NAMES = [
    "abl_vpt_deep_p1_f100", "abl_vpt_deep_p5_f100", "abl_vpt_deep_p10_f100", "abl_vpt_deep_p50_f100",
    "abl_vpt_shallow_p10_f100",
    "abl_vpt_deep_p10_f1", "abl_vpt_deep_p10_f10",
    "abl_linear_probe_f1", "abl_linear_probe_f10", "abl_linear_probe_f100",
    "abl_full_finetune_f1", "abl_full_finetune_f10", "abl_full_finetune_f100",
]


def _config(run: Run, output_dir: Path = Path("runs")):
    """The Config that `python -m training.train` builds from the runner's command line."""
    args = train.parse_args(command(run, output_dir)[3:])
    return load_config(args.config, args.set)


def test_ablation_runs_are_unique_and_share_the_reference_run():
    assert sorted(r.name for r in ablation_runs()) == sorted(ABLATION_NAMES)


@pytest.mark.parametrize("run", ablation_runs(), ids=lambda r: r.name)
def test_ablation_configs(run):
    cfg = _config(run)
    assert cfg.tasks == ["brats2020"] and cfg.n_shared_prompts == 0 and cfg.max_steps_per_epoch == 100
    assert cfg.run_name == run.name
    method, n_prompts, pct = re.fullmatch(r"abl_(.+?)(?:_p(\d+))?_f(\d+)", run.name).groups()
    assert cfg.method == method
    assert cfg.train_fraction == float(pct) / 100
    if method.startswith("vpt"):
        assert cfg.n_prompts == int(n_prompts)
    if method == "full_finetune":       # the full fine-tuning baseline's settings
        assert (cfg.epochs, cfg.batch_size, cfg.lr, cfg.backbone_lr) == (10, 32, 1e-3, 1e-5)
    else:
        assert cfg.epochs == 30


def test_h1_runs_are_three_task_runs():
    configs = {r.name: _config(r) for r in h1_runs()}
    assert {n: c.method for n, c in configs.items()} == {
        "h1_linear_probe": "linear_probe", "h1_adapter": "adapter",
        "h1_full_finetune": "full_finetune", "h2_multi": "vpt_deep"}
    assert all(c.tasks == ["chestxray14", "brats2020", "ham10000"] for c in configs.values())
    vpt = configs["h2_multi"]
    assert (vpt.n_prompts, vpt.n_shared_prompts) == (10, 5)


def test_vpt_deep_of_h1_is_the_h2_multitask_run(tmp_path):
    """Same name and config as H2's run (configs/h2_multitask.yaml), so it is trained once and skipped after."""
    names = [r.name for r in plan("h1", [42, 43])]
    assert "h2_multi_s42" in names and "h2_multi_s43" in names
    assert not any(n.startswith("h1_vpt") for n in names)
    (tmp_path / "h2_multi_s42").mkdir()
    (tmp_path / "h2_multi_s42" / "results.json").write_text("{}")
    summary = run_all([r for r in plan("h1", [42]) if r.name == "h2_multi_s42"], tmp_path,
                      runner=lambda cmd: pytest.fail("must not retrain"))
    assert summary["skipped"] == ["h2_multi_s42"]


def test_plan_names_seeds_and_filter():
    runs = plan("ablation", [42, 43])
    assert len(runs) == 2 * len(ABLATION_NAMES)
    assert all(r.name.startswith("abl_") and r.name.endswith(("_s42", "_s43")) for r in runs)
    assert _config(runs[-1]).seed == 43
    assert [r.name for r in plan("h1", [7], only=["adapter"])] == ["h1_adapter_s7"]
    with pytest.raises(ValueError, match="h1"):
        plan("h3", [42])


def test_data_root_overrides():
    assert data_root_overrides(["brats2020=/kaggle/working/brats2020"]) == ["data_root.brats2020=/kaggle/working/brats2020"]
    with pytest.raises(ValueError, match="task=path"):
        data_root_overrides(["brats=/x"])


def test_run_all_skips_finished_runs_and_continues_after_a_failure(tmp_path):
    runs = [Run("a_s42", "c.yaml"), Run("b_s42", "c.yaml"), Run("c_s42", "c.yaml")]
    (tmp_path / "a_s42").mkdir()
    (tmp_path / "a_s42" / "results.json").write_text("{}")
    called = []

    def runner(cmd):
        name = next(a.split("=", 1)[1] for a in cmd if a.startswith("run_name="))
        called.append(name)
        if name == "b_s42":
            return 1                                    # crashes
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.json").write_text("{}")
        return 0

    summary = run_all(runs, tmp_path, runner=runner)
    assert called == ["b_s42", "c_s42"]
    assert summary == {"done": ["c_s42"], "skipped": ["a_s42"], "failed": ["b_s42"]}


def test_main_returns_1_when_a_run_fails(tmp_path, capsys):
    code = main(["--study", "h1", "--seeds", "42", "--only", "linear", "--output-dir", str(tmp_path)],
                runner=lambda cmd: 1)
    assert code == 1 and "failed: h1_linear_probe_s42" in capsys.readouterr().out


def test_dry_run_trains_nothing(tmp_path, capsys):
    def runner(cmd):
        raise AssertionError("dry run must not train")

    assert main(["--study", "ablation", "--seeds", "42", "--dry-run", "--output-dir", str(tmp_path),
                 "--data-root", "brats2020=/kaggle/working/brats2020"], runner=runner) == 0
    out = capsys.readouterr().out
    assert "13 runs" in out and "data_root.brats2020=/kaggle/working/brats2020" in out
