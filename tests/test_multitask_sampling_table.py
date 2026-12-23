import json

import pandas as pd
import pytest

from experiments.multitask_sampling import load_sampling_runs, main, sampling_table, setting_name, to_markdown

TASKS = ["chestxray14", "brats2020", "ham10000"]


def _fake_run(runs, name, tasks, seed, values, sampling="equal", loss_weights=None):
    run = runs / name
    run.mkdir(parents=True)
    metrics = {t: {"mean_auc" if t == "chestxray14" else "macro_f1": v} for t, v in zip(tasks, values)}
    config = {"seed": seed, "task_sampling": sampling, "task_loss_weights": loss_weights or {}}
    (run / "results.json").write_text(json.dumps({"tasks": tasks, "config": config, "test_metrics": metrics}))


def test_setting_name_shows_the_sampling_and_the_changed_loss_weights():
    assert setting_name({"task_sampling": "sqrt", "task_loss_weights": {}}) == "sqrt"
    assert setting_name({"task_sampling": "equal", "task_loss_weights": {"ham10000": 1.0, "brats2020": 2.0}}) \
        == "equal, loss brats2020×2"


def test_sampling_table_averages_seeds_per_setting(tmp_path):
    for seed, shift in ((42, 0.0), (43, 0.02)):
        _fake_run(tmp_path, f"mts_sqrt_s{seed}", TASKS, seed, [0.80 + shift, 0.70 + shift, 0.60 + shift], "sqrt")
        _fake_run(tmp_path, f"mts_equal_s{seed}", TASKS, seed, [0.78 + shift, 0.72 + shift, 0.50 + shift])
    _fake_run(tmp_path, "mts_single_s42", ["ham10000"], 42, [0.99])           # one task: nothing to balance
    _fake_run(tmp_path, "vpt_deep_multitask", TASKS, 42, [0.9, 0.9, 0.9])     # not an mts_ run: ignored
    table = sampling_table(load_sampling_runs(tmp_path))
    assert table["setting"].tolist() == ["equal", "sqrt"]                    # in the order of SAMPLING_EXPONENT
    sqrt = table.set_index("setting").loc["sqrt"]
    assert sqrt["chestxray14_mean"] == pytest.approx(0.81)
    assert sqrt["ham10000_std"] == pytest.approx(0.02 / 2 ** 0.5)
    assert sqrt["brats2020_count"] == 2
    assert sqrt["average"] == pytest.approx((0.81 + 0.71 + 0.61) / 3)


def test_loss_weighted_runs_are_their_own_setting(tmp_path):
    _fake_run(tmp_path, "mts_equal_s42", TASKS, 42, [0.8, 0.7, 0.6])
    _fake_run(tmp_path, "mts_brats2x_s42", TASKS, 42, [0.8, 0.75, 0.6], loss_weights={"brats2020": 2.0})
    table = sampling_table(load_sampling_runs(tmp_path))
    assert table["setting"].tolist() == ["equal", "equal, loss brats2020×2"]


def test_average_is_missing_when_a_task_has_no_score(tmp_path):
    _fake_run(tmp_path, "mts_equal_s42", TASKS, 42, [0.8, 0.7, 0.6])
    _fake_run(tmp_path, "mts_sqrt_s42", TASKS[1:], 42, [0.7, 0.6], "sqrt")
    table = sampling_table(load_sampling_runs(tmp_path)).set_index("setting")
    assert pd.isna(table.loc["sqrt", "average"]) and not pd.isna(table.loc["equal", "average"])


def test_markdown_puts_the_best_setting_of_each_task_in_bold(tmp_path):
    _fake_run(tmp_path, "mts_equal_s42", TASKS, 42, [0.8, 0.7, 0.6])
    _fake_run(tmp_path, "mts_sqrt_s42", TASKS, 42, [0.7, 0.8, 0.6], "sqrt")
    markdown = to_markdown(sampling_table(load_sampling_runs(tmp_path)))
    assert "| equal | **0.800** | 0.700 |" in markdown
    assert "| sqrt | 0.700 | **0.800** |" in markdown
    assert "ChestX-ray14 mean AUC" in markdown


def test_cli_writes_the_csv(tmp_path, capsys):
    _fake_run(tmp_path / "runs", "mts_equal_s42", TASKS, 42, [0.8, 0.7, 0.6])
    out = tmp_path / "sampling.csv"
    main(["--runs", str(tmp_path / "runs"), "--out", str(out)])
    assert pd.read_csv(out)["setting"].tolist() == ["equal"]
    assert "| equal |" in capsys.readouterr().out


def test_cli_without_runs_says_so(tmp_path):
    with pytest.raises(SystemExit, match="mts_"):
        main(["--runs", str(tmp_path), "--out", str(tmp_path / "x.csv")])
