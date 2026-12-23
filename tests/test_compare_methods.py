"""experiments/compare_methods.py on fake results.json files: values are averaged, never invented."""

import json

import pandas as pd
import pytest

from experiments.compare_methods import (
    ablation_markdown, build_ablation_table, build_results_table, results_markdown, write_all,
)

TASKS = ["chestxray14", "brats2020", "ham10000"]


def _run(runs, name, method, seed, values, tasks=TASKS, trainable=1000, n_prompts=10, fraction=1.0, **extra):
    """values: main metric per task (mean_auc for chestxray14, macro_f1 otherwise)."""
    metrics = {t: {("mean_auc" if t == "chestxray14" else "macro_f1"): v, "accuracy": 0.5}
               for t, v in zip(tasks, values)}
    (runs / name).mkdir(parents=True)
    (runs / name / "results.json").write_text(json.dumps({
        "method": method, "tasks": tasks, "test_metrics": metrics,
        "config": {"method": method, "seed": seed, "n_prompts": n_prompts, "train_fraction": fraction},
        "params": {"trainable": trainable * 3, "total": 10**6, "trainable_pct": 0.3},
        "params_trained_tasks": {"trainable": trainable, "total": 10**6, "trainable_pct": 0.1},
        "train_seconds": 7200.0, "peak_gpu_mb": 2048.0, **extra}))


@pytest.fixture
def h1_runs(tmp_path):
    for seed, shift in ((42, 0.0), (43, 0.02)):
        _run(tmp_path, f"h1_full_finetune_s{seed}", "full_finetune", seed, [0.80 + shift, 0.70 + shift, 0.60 + shift],
             trainable=86_000_000)
        _run(tmp_path, f"h2_multi_s{seed}", "vpt_deep", seed, [0.76 + shift, 0.70 + shift, 0.54 + shift])
    _run(tmp_path, "h1_linear_probe_s42", "linear_probe", 42, [0.70, 0.50, 0.40], trainable=20_000)
    _run(tmp_path, "vpt_deep_ham10000", "vpt_deep", 42, [0.99], tasks=["ham10000"])        # not H1: ignored
    _run(tmp_path, "h2_single_ham10000_s42", "vpt_deep", 42, [0.99], tasks=["ham10000"])   # H2 single: ignored
    return tmp_path


def test_results_table_means_std_and_seeds(h1_runs):
    table = build_results_table(h1_runs).set_index(["method", "task"])
    assert len(table) == 4 * 3
    vpt = table.loc[("vpt_deep", "chestxray14")]                # from the h2_multi_s42 / s43 runs only
    assert vpt["metric"] == "mean_auc" and vpt["n_seeds"] == 2
    assert vpt["value_mean"] == pytest.approx(0.77) and vpt["value_std"] == pytest.approx(0.0141, abs=1e-4)
    assert table.loc[("vpt_deep", "brats2020"), "metric"] == "macro_f1"
    assert table.loc[("vpt_deep", "ham10000"), "pct_of_full_finetune"] == pytest.approx(100 * 0.55 / 0.61)
    assert table.loc[("full_finetune", "brats2020"), "pct_of_full_finetune"] == pytest.approx(100)
    assert table.loc[("vpt_deep", "ham10000"), "trainable_params"] == 1000      # trained tasks, not all heads
    assert table.loc[("linear_probe", "ham10000"), "n_seeds"] == 1
    assert pd.isna(table.loc[("linear_probe", "ham10000"), "value_std"])


def test_missing_method_is_never_invented(h1_runs):
    table = build_results_table(h1_runs).set_index(["method", "task"])
    adapter = table.loc["adapter"]
    assert (adapter["n_seeds"] == 0).all() and adapter["value_mean"].isna().all()
    row = next(line for line in results_markdown(build_results_table(h1_runs)).splitlines()
               if line.startswith("| Adapters"))
    assert row == "| Adapters (AdaptFormer) | — | — | — | — | — | — |"


def test_markdown_follows_the_readme_format(h1_runs):
    lines = results_markdown(build_results_table(h1_runs)).splitlines()
    assert lines[0].startswith("| Method | Trainable params | ChestX-ray14<br/>mean AUC |")
    assert [l.split("|")[1].strip() for l in lines[2:]] == [
        "Full fine-tuning", "Linear probing", "Adapters (AdaptFormer)", "**VPT-Deep (ours)**"]
    vpt = lines[-1]
    assert "0.770 ± 0.014 (n=2), 95% of FT" in vpt and "2.0 h" in vpt and "2.0 GB" in vpt
    assert "| 1.0K (0.10%) |" in vpt and "| 86M (0.10%) |" in lines[2]


def test_ablation_table(tmp_path):
    _run(tmp_path, "abl_vpt_deep_p10_f100_s42", "vpt_deep", 42, [0.70], tasks=["brats2020"])
    _run(tmp_path, "abl_vpt_deep_p10_f100_s43", "vpt_deep", 43, [0.72], tasks=["brats2020"])
    _run(tmp_path, "abl_vpt_deep_p1_f100_s42", "vpt_deep", 42, [0.60], tasks=["brats2020"], n_prompts=1)
    _run(tmp_path, "abl_linear_probe_f1_s42", "linear_probe", 42, [0.30], tasks=["brats2020"], fraction=0.01)
    _run(tmp_path, "h1_vpt_deep_s42", "vpt_deep", 42, [0.9, 0.9, 0.9])                      # not abl_: ignored
    table = build_ablation_table(tmp_path)
    assert len(table) == 4 + 2 + 9
    shared = table[(table["method"] == "vpt_deep") & (table["n_prompts"] == 10) & (table["train_fraction"] == 1.0)]
    assert set(shared["study"]) == {"prompt_count", "shallow_vs_deep", "few_shot"}
    assert shared["value_mean"].tolist() == pytest.approx([0.71] * 3) and (shared["n_seeds"] == 2).all()
    probe = table[(table["method"] == "linear_probe") & (table["train_fraction"] == 0.01)].iloc[0]
    assert probe["value_mean"] == pytest.approx(0.30) and pd.isna(probe["n_prompts"])
    shallow = table[table["method"] == "vpt_shallow"].iloc[0]
    assert pd.isna(shallow["value_mean"]) and shallow["n_seeds"] == 0
    markdown = ablation_markdown(table)
    assert "| shallow vs deep | VPT-Shallow | 10 | 100% | — | — |" in markdown


@pytest.mark.parametrize("with_runs", [True, False])
def test_write_all(h1_runs, tmp_path, with_runs):
    runs = h1_runs if with_runs else tmp_path / "empty"
    runs.mkdir(exist_ok=True)
    paths = write_all(runs, tmp_path / "out")
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    if not with_runs:
        assert pd.read_csv(tmp_path / "out" / "results.csv")["value_mean"].isna().all()
