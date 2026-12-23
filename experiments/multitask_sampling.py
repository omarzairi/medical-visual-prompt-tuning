"""Multi-task balancing ablation: how should the 3 tasks share the training batches and the loss?

Reads every `runs/*/results.json` of a multi-task run whose name starts with `mts_` and returns one row per
setting (`task_sampling`, plus any `task_loss_weights` other than 1): each task's main test metric (mean AUC
for ChestX-ray14, macro-F1 otherwise) as mean and std over seeds, and their average over the tasks. Every
strategy trains for the same number of batches, so the rows compare at equal compute.

    for s in equal sqrt proportional; do for seed in 42 43 44; do
      python -m training.train --config configs/vpt_deep_multitask.yaml \
          --set task_sampling=$s seed=$seed run_name=mts_${s}_s${seed}
    done; done
    # optional: weight one task's loss, e.g. the smallest dataset
    python -m training.train --config configs/vpt_deep_multitask.yaml \
        --set task_loss_weights.brats2020=2 seed=42 run_name=mts_brats2x_s42
    python -m experiments.multitask_sampling --runs runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data.common import TASKS
from training.engine import SAMPLING_EXPONENT, primary_metric

RUN_PREFIX = "mts_"
HEADERS = {"chestxray14": "ChestX-ray14 mean AUC", "brats2020": "BraTS2020 macro-F1", "ham10000": "HAM10000 macro-F1"}
STATS = ("mean", "std", "count")


def setting_name(config: dict) -> str:
    """`sqrt`, or `equal, loss brats2020×2` when the run changes a task's loss weight."""
    name = config.get("task_sampling", "equal")
    weights = {task: w for task, w in sorted(config.get("task_loss_weights", {}).items()) if w != 1}
    if weights:
        name += ", loss " + " ".join(f"{task}×{w:g}" for task, w in weights.items())
    return name


def load_sampling_runs(runs_dir: str | Path = "runs") -> pd.DataFrame:
    """One row per (run, task): setting, task, seed, metric name and value. Single-task runs are skipped."""
    rows = []
    for path in sorted(Path(runs_dir).glob(f"{RUN_PREFIX}*/results.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if len(result["tasks"]) < 2:
            continue
        setting = setting_name(result["config"])
        for task, metrics in result["test_metrics"].items():
            metric = primary_metric(TASKS[task])
            rows.append({"run": path.parent.name, "setting": setting, "task": task,
                         "seed": result["config"]["seed"], "metric": metric, "value": metrics[metric]})
    return pd.DataFrame(rows, columns=["run", "setting", "task", "seed", "metric", "value"])


def _order(setting: str) -> tuple[int, str]:
    sampling = setting.split(",")[0]
    return list(SAMPLING_EXPONENT).index(sampling) if sampling in SAMPLING_EXPONENT else len(SAMPLING_EXPONENT), setting


def sampling_table(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per setting: `<task>_mean`, `<task>_std`, `<task>_count` per task, and `average` of the task
    means (missing when a task has no score for that setting)."""
    tasks = [task for task in TASKS if task in set(runs["task"])]
    stats = runs.groupby(["setting", "task"])["value"].agg(list(STATS)).unstack("task")
    stats.columns = [f"{task}_{stat}" for stat, task in stats.columns]
    table = stats.reindex(columns=[f"{task}_{stat}" for task in tasks for stat in STATS])
    table["average"] = table[[f"{task}_mean" for task in tasks]].mean(axis=1, skipna=False)
    table = table.loc[sorted(table.index, key=_order)]
    return table.rename_axis("setting").reset_index()


def to_markdown(table: pd.DataFrame) -> str:
    """Mean ± std over seeds; the best setting of each column in bold."""
    tasks = [task for task in TASKS if f"{task}_mean" in table]
    best = {col: table[col].max() for col in [f"{task}_mean" for task in tasks] + ["average"]}

    def cell(mean, std, col):
        if pd.isna(mean):
            return "—"
        value = f"**{mean:.3f}**" if mean == best[col] else f"{mean:.3f}"
        return value if pd.isna(std) else f"{value} ± {std:.3f}"

    lines = ["| Setting | " + " | ".join(HEADERS[task] for task in tasks) + " | Average |",
             "|---" * (len(tasks) + 2) + "|"]
    for _, row in table.iterrows():
        cells = [cell(row[f"{task}_mean"], row[f"{task}_std"], f"{task}_mean") for task in tasks]
        lines.append(f"| {row['setting']} | " + " | ".join(cells) + f" | {cell(row['average'], None, 'average')} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Multi-task sampling / loss-weight ablation table.")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("experiments/multitask_sampling.csv"))
    args = parser.parse_args(argv)
    runs = load_sampling_runs(args.runs)
    if runs.empty:
        raise SystemExit(f"no multi-task {RUN_PREFIX}* runs with a results.json under {args.runs}")
    table = sampling_table(runs)
    table.to_csv(args.out, index=False)
    print(to_markdown(table), f"\n\nwritten to {args.out}")
    return table


if __name__ == "__main__":
    main()
