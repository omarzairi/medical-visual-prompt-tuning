"""H2: does training the 3 tasks together help each task? Multi-task VPT vs 3 single-task VPT models.

Reads every `runs/*/results.json` whose run name starts with `h2_` (see `configs/h2_*.yaml`) and returns
one row per task: the task's main test metric (mean AUC for ChestX-ray14, macro-F1 otherwise) for the
single-task and the multi-task models, as mean and std over seeds, and the difference multi - single.
H2 holds for a task when the difference is positive and larger than the spread between seeds.

    python -m experiments.h2_multitask_vs_single --runs runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from data.common import TASKS
from training.engine import primary_metric

RUN_PREFIX = "h2_"


def load_h2_runs(runs_dir: str | Path = "runs") -> pd.DataFrame:
    """One row per (run, task): setting ("multi" / "single"), task, seed, metric name and value."""
    rows = []
    for path in sorted(Path(runs_dir).glob("*/results.json")):
        if not path.parent.name.startswith(RUN_PREFIX):
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        setting = "multi" if len(result["tasks"]) > 1 else "single"
        for task, metrics in result["test_metrics"].items():
            metric = primary_metric(TASKS[task])
            rows.append({"run": path.parent.name, "setting": setting, "task": task,
                         "seed": result["config"]["seed"], "metric": metric, "value": metrics[metric]})
    return pd.DataFrame(rows, columns=["run", "setting", "task", "seed", "metric", "value"])


def h2_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per task: single and multi mean/std/n over seeds, and delta = multi_mean - single_mean."""
    stats = runs.groupby(["task", "metric", "setting"])["value"].agg(["mean", "std", "count"]).unstack("setting")
    stats.columns = [f"{setting}_{stat}" for stat, setting in stats.columns]
    columns = [f"{setting}_{stat}" for setting in ("single", "multi") for stat in ("mean", "std", "count")]
    table = stats.reindex(columns=columns).reset_index()   # a setting with no run yet -> NaN columns
    table["delta"] = table["multi_mean"] - table["single_mean"]
    order = {name: i for i, name in enumerate(TASKS)}
    return table.sort_values("task", key=lambda s: s.map(order)).reset_index(drop=True)


def to_markdown(table: pd.DataFrame) -> str:
    def cell(mean, std):
        if pd.isna(mean):
            return "—"
        return f"{mean:.3f}" if pd.isna(std) else f"{mean:.3f} ± {std:.3f}"

    lines = ["| Task | Metric | Single-task | Multi-task | Δ (multi − single) |", "|---|---|---|---|---|"]
    for r in table.itertuples():
        delta = "—" if pd.isna(r.delta) else f"{r.delta:+.3f}"
        lines.append(f"| {r.task} | {r.metric} | {cell(r.single_mean, r.single_std)} | "
                     f"{cell(r.multi_mean, r.multi_std)} | {delta} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="H2 table: multi-task vs single-task VPT.")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("experiments/h2_results.csv"))
    args = parser.parse_args()
    runs = load_h2_runs(args.runs)
    if runs.empty:
        raise SystemExit(f"no {RUN_PREFIX}* runs with a results.json under {args.runs}")
    table = h2_table(runs)
    table.to_csv(args.out, index=False)
    print(to_markdown(table), f"\n\nwritten to {args.out}")