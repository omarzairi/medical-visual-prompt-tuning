"""experiments/run_ablations.py: the run plans, their configs, and the skip / continue / summary logic."""

import re
from pathlib import Path

import pytest

from experiments.run_ablations import (
    Run, ablation_runs, command, data_root_overrides, h1_runs, main, parse_shard, plan, run_all,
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
        plan("h9", [42])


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


def test_h2_h3_and_balancing_runs():
    h2 = {r.name: _config(r) for r in plan("h2", [42])}
    assert set(h2) == {"h2_multi_s42", "h2_single_chestxray14_s42", "h2_single_brats2020_s42", "h2_single_ham10000_s42"}
    assert all((c.n_prompts, c.n_shared_prompts, c.max_steps_per_epoch) == (10, 5, 100) for c in h2.values())
    h3 = {r.name: _config(r) for r in plan("h3", [42])}
    assert {n: (c.method, c.tasks) for n, c in h3.items()} == {
        "h3_full_finetune_brats2020_s42": ("full_finetune", ["brats2020"]),
        "h2_single_brats2020_s42": ("vpt_deep", ["brats2020"])}
    balancing = {r.name: _config(r) for r in plan("balancing", [43])}
    assert {n: c.task_sampling for n, c in balancing.items()} == {
        "mts_equal_s43": "equal", "mts_sqrt_s43": "sqrt", "mts_proportional_s43": "proportional"}
    assert all(len(c.tasks) == 3 and c.seed == 43 for c in balancing.values())


def test_all_studies_train_every_run_once_and_one_seed_at_a_time():
    runs = plan("all", [42, 43])
    names = [r.name for r in runs]
    assert len(names) == len(set(names))                  # runs shared by two studies appear once
    expected = {r.name for study in ("h1", "h2", "h3", "balancing", "ablation", "sequences")
                for r in plan(study, [42, 43])}
    assert set(names) == expected
    half = len(names) // 2
    assert all(n.endswith("_s42") for n in names[:half])  # a full first seed before the second


def test_shards_cover_all_runs_without_overlap():
    names = [r.name for r in plan("all", [42, 43, 44])]
    shards = [[r.name for r in plan("all", [42, 43, 44], shard=(k, 4))] for k in range(1, 5)]
    assert sorted(n for shard in shards for n in shard) == sorted(names)
    assert max(map(len, shards)) - min(map(len, shards)) <= 1


def test_parse_shard():
    assert parse_shard("2/4") == (2, 4)
    for bad in ("0/4", "5/4", "2", "a/b"):
        with pytest.raises(ValueError, match="shard"):
            parse_shard(bad)


def test_run_all_stops_before_the_time_limit(tmp_path):
    """Each run lasts 4 h: with an 11 h limit a third run would end at 12 h, so it is not started."""
    now = [0.0]

    def runner(cmd):
        now[0] += 4 * 3600
        name = next(a.split("=", 1)[1] for a in cmd if a.startswith("run_name="))
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.json").write_text("{}")
        return 0

    runs = [Run(f"{x}_s42", "c.yaml") for x in "abcd"]
    summary = run_all(runs, tmp_path, runner=runner, max_hours=11, clock=lambda: now[0])
    assert summary["done"] == ["a_s42", "b_s42"] and summary["left"] == ["c_s42", "d_s42"]
