"""Results tables and figures: H1 (4 methods x 3 tasks) and the BraTS ablations.

Reads `runs/*/results.json` (written by `training/train.py`; the runs come from
`experiments/run_ablations.py`). Values are only ever read from runs: a missing run is "—" in the
markdown tables and empty in the CSV files, never filled in.

H1 (`h1_*` runs, plus H2's `h2_multi_*` runs as the VPT-Deep row): `build_results_table` -> one row per (method, task): main metric (mean AUC for
ChestX-ray14, macro-F1 otherwise) as mean, std and number of seeds, the other metrics, trainable
parameters of the trained tasks and their %, train time, peak GPU memory, and the % of full
fine-tuning's main metric reached. The figure that answers H1 ("VPT reaches ~95% of full
fine-tuning with ~1% of the parameters") plots performance vs. trainable parameters (log x-axis).

Ablations (`abl_*` runs, BraTS2020 macro-F1): `build_ablation_table` -> prompt count (VPT-Deep 1/5/10/50),
shallow vs deep (10 prompts), few-shot curves (train_fraction 1% / 10% / 100% for VPT-Deep, the linear
probe and full fine-tuning). The shared VPT-Deep 10 / 100% run appears in all three.

    python -m experiments.compare_methods --runs runs --out experiments

Writes to --out: results.csv, results.md, h1_performance_vs_params.png, ablations.csv, ablations.md,
ablations.png.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from data.common import TASKS
from experiments.run_ablations import PROMPT_COUNTS, TRAIN_FRACTIONS
from training.engine import primary_metric

H1_METHODS = ("full_finetune", "linear_probe", "adapter", "vpt_deep")      # README order
H1_PREFIXES = ("h1_", "h2_multi_")      # VPT-Deep of H1 is H2's multi-task run (5 shared + 5 own prompts)
LABELS = {"full_finetune": "Full fine-tuning", "linear_probe": "Linear probing",
          "adapter": "Adapters (AdaptFormer)", "vpt_deep": "VPT-Deep (ours)", "vpt_shallow": "VPT-Shallow"}
METRICS = ("mean_auc", "macro_f1", "accuracy", "balanced_accuracy", "auc")
TASK_TITLES = {"chestxray14": "ChestX-ray14", "brats2020": "BraTS2020", "ham10000": "HAM10000"}
METRIC_TITLES = {"mean_auc": "mean AUC", "macro_f1": "macro-F1"}
# Colour follows the method in every figure (checked for colour-blind separation on all pairs that are
# drawn together); markers and direct labels carry identity too.
COLORS = {"vpt_deep": "#257de0", "full_finetune": "#ec4647", "linear_probe": "#00b894",
          "adapter": "#f2a600", "vpt_shallow": "#ee7fac"}
MARKERS = {"vpt_deep": "o", "full_finetune": "s", "linear_probe": "^", "adapter": "D", "vpt_shallow": "v"}
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
MISSING = "—"


# ---------------------------------------------------------------- reading runs

def load_runs(runs_dir: str | Path = "runs", prefix: str | tuple[str, ...] = H1_PREFIXES) -> pd.DataFrame:
    """One row per (run, task) for runs whose folder name starts with `prefix` (one or several)."""
    rows = []
    for path in sorted(Path(runs_dir).glob("*/results.json")):
        if not path.parent.name.startswith(prefix):
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        config = result.get("config", {})
        params = result.get("params_trained_tasks") or result.get("params") or {}
        for task, metrics in result.get("test_metrics", {}).items():
            metric = primary_metric(TASKS[task])
            rows.append({
                "run": path.parent.name, "method": result.get("method", config.get("method")), "task": task,
                "seed": config.get("seed"), "n_prompts": config.get("n_prompts"),
                "train_fraction": float(config.get("train_fraction", 1.0)),
                "metric": metric, "value": metrics.get(metric, math.nan),
                **{m: metrics.get(m, math.nan) for m in METRICS},
                "trainable_params": params.get("trainable", math.nan),
                "trainable_pct": params.get("trainable_pct", math.nan),
                "train_seconds": result.get("train_seconds", math.nan),
                "peak_gpu_mb": result.get("peak_gpu_mb", math.nan),
            })
    columns = ["run", "method", "task", "seed", "n_prompts", "train_fraction", "metric", "value", *METRICS,
               "trainable_params", "trainable_pct", "train_seconds", "peak_gpu_mb"]
    return pd.DataFrame(rows, columns=columns).astype({"peak_gpu_mb": float, "train_seconds": float})


def _aggregate(runs: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    means = ["value", *METRICS, "trainable_params", "trainable_pct", "train_seconds", "peak_gpu_mb"]
    grouped = runs.groupby(keys, dropna=False)
    table = grouped[means].mean()
    table["value_std"] = grouped["value"].std()                 # NaN with a single seed
    table["n_seeds"] = grouped["seed"].nunique()
    return table.rename(columns={"value": "value_mean"}).reset_index()


# ---------------------------------------------------------------- H1

def build_results_table(runs_dir: str | Path = "runs",
                        prefix: str | tuple[str, ...] = H1_PREFIXES) -> pd.DataFrame:
    """One row per (method, task) of the H1 grid, mean / std / number of seeds; missing runs are NaN."""
    runs = load_runs(runs_dir, prefix)
    methods = [*H1_METHODS, *sorted(set(runs["method"].dropna()) - set(H1_METHODS))]
    grid = pd.DataFrame([(m, t) for m in methods for t in TASKS], columns=["method", "task"])
    columns = ["method", "task", "metric", "value_mean", "value_std", "n_seeds", *METRICS,
               "trainable_params", "trainable_pct", "train_seconds", "peak_gpu_mb", "pct_of_full_finetune"]
    table = grid if runs.empty else grid.merge(_aggregate(runs, ["method", "task"]), on=["method", "task"], how="left")
    table = table.reindex(columns=columns)
    table["metric"] = table["task"].map(lambda t: primary_metric(TASKS[t]))
    table["n_seeds"] = table["n_seeds"].fillna(0).astype(int)
    full = table[table["method"] == "full_finetune"].set_index("task")["value_mean"]
    table["pct_of_full_finetune"] = 100 * table["value_mean"].astype(float) / table["task"].map(full).astype(float)
    return table


def _num(value, fmt: str) -> str:
    return MISSING if value is None or pd.isna(value) else format(value, fmt)


def format_params(n) -> str:
    if n is None or pd.isna(n):
        return MISSING
    if n >= 10e6:
        return f"{n / 1e6:.0f}M"
    return f"{n / 1e6:.2f}M" if n >= 1e5 else f"{n / 1e3:.1f}K"


def format_seconds(s) -> str:
    if s is None or pd.isna(s):
        return MISSING
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def _score(mean, std, n, pct=None) -> str:
    if pd.isna(mean):
        return MISSING
    text = f"{mean:.3f}" + ("" if pd.isna(std) else f" ± {std:.3f}") + f" (n={n})"
    return text if pct is None or pd.isna(pct) else f"{text}, {pct:.0f}% of FT"


def results_markdown(table: pd.DataFrame) -> str:
    """The README "Results" table: one row per method, the 3 tasks' main metric as columns."""
    header = ("| Method | Trainable params | ChestX-ray14<br/>mean AUC | BraTS2020<br/>macro-F1 | "
              "HAM10000<br/>macro-F1 | Train time | Peak GPU mem |")
    lines = [header, "|---|---|---|---|---|---|---|"]
    for method, rows in table.groupby("method", sort=False):
        rows = rows.set_index("task")
        cells = [_score(rows.at[t, "value_mean"], rows.at[t, "value_std"], rows.at[t, "n_seeds"],
                        None if method == "full_finetune" else rows.at[t, "pct_of_full_finetune"])
                 for t in TASKS]
        # One 3-task run trains all tasks at once: params, time and memory are the run's, the same on every row.
        first = {c: rows[c].dropna().iloc[0] if rows[c].notna().any() else None
                 for c in ("trainable_params", "trainable_pct", "train_seconds", "peak_gpu_mb")}
        param_cell = (MISSING if first["trainable_params"] is None
                      else f"{format_params(first['trainable_params'])} ({first['trainable_pct']:.2f}%)")
        gpu_cell = MISSING if first["peak_gpu_mb"] is None else f"{first['peak_gpu_mb'] / 1024:.1f} GB"
        name = LABELS.get(method, method)
        name = f"**{name}**" if method == "vpt_deep" else name
        lines.append(f"| {name} | {param_cell} | {' | '.join(cells)} | "
                     f"{format_seconds(first['train_seconds'])} | {gpu_cell} |")
    return "\n".join(lines)


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_performance_vs_params(table: pd.DataFrame, out: Path) -> Path:
    """One panel per task: main metric (mean ± std over seeds) vs trainable parameters, log x-axis."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(TASKS), figsize=(11, 3.6))
    for ax, task in zip(axes, TASKS):
        rows = table[(table["task"] == task) & table["value_mean"].notna() & table["trainable_params"].notna()]
        for r in rows.itertuples():
            ax.errorbar(r.trainable_params, r.value_mean, yerr=0 if pd.isna(r.value_std) else r.value_std,
                        fmt=MARKERS.get(r.method, "o"), color=COLORS.get(r.method, INK_2), markersize=8,
                        markeredgecolor="white", markeredgewidth=1.5, elinewidth=1.5, capsize=3)
            ax.annotate(LABELS.get(r.method, r.method).replace(" (AdaptFormer)", "").replace(" (ours)", ""),
                        (r.trainable_params, r.value_mean), xytext=(6, 4), textcoords="offset points",
                        fontsize=7.5, color=INK)
        ax.set_xscale("log")
        ax.margins(x=0.35, y=0.12)                      # room for the direct labels
        metric = METRIC_TITLES[primary_metric(TASKS[task])]
        ax.set_title(f"{TASK_TITLES[task]}: test {metric}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("trainable parameters (log scale)", fontsize=8, color=INK_2)
        if rows.empty:
            ax.text(0.5, 0.5, "no runs yet", transform=ax.transAxes, ha="center", color=INK_2)
        _style(ax)
    fig.suptitle("Test performance vs trainable parameters (mean ± std over seeds)", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- ablations

def _ablation_grid() -> pd.DataFrame:
    """Every (study, method, n_prompts, train_fraction) the ablation study expects."""
    rows = [("prompt_count", "vpt_deep", n, 1.0) for n in PROMPT_COUNTS]
    rows += [("shallow_vs_deep", m, 10, 1.0) for m in ("vpt_deep", "vpt_shallow")]
    rows += [("few_shot", m, 10 if m == "vpt_deep" else None, f)
             for m in ("vpt_deep", "linear_probe", "full_finetune") for f in TRAIN_FRACTIONS]
    return pd.DataFrame(rows, columns=["study", "method", "n_prompts", "train_fraction"])


def build_ablation_table(runs_dir: str | Path = "runs", prefix: str = "abl_") -> pd.DataFrame:
    """One row per expected ablation setting: BraTS2020 macro-F1 mean / std / number of seeds."""
    runs = load_runs(runs_dir, prefix)
    runs = runs[runs["task"] == "brats2020"].copy()
    runs["n_prompts"] = [n if str(m).startswith("vpt") else None for m, n in zip(runs["method"], runs["n_prompts"])]
    grid = _ablation_grid()
    if runs.empty:
        table = grid.assign(value_mean=math.nan, value_std=math.nan, n_seeds=0, trainable_params=math.nan)
    else:
        stats = _aggregate(runs.assign(n_prompts=runs["n_prompts"].astype(float)),
                           ["method", "n_prompts", "train_fraction"])
        table = grid.assign(n_prompts=grid["n_prompts"].astype(float)).merge(
            stats, on=["method", "n_prompts", "train_fraction"], how="left")
        table["n_seeds"] = table["n_seeds"].fillna(0).astype(int)
    table["n_prompts"] = table["n_prompts"].astype("Int64")
    table["metric"] = "macro_f1"
    return table[["study", "method", "n_prompts", "train_fraction", "metric", "value_mean", "value_std",
                  "n_seeds", "trainable_params"]]


def ablation_markdown(table: pd.DataFrame) -> str:
    lines = ["| Study | Method | Prompts | Train fraction | BraTS2020 macro-F1 | Trainable params |",
             "|---|---|---|---|---|---|"]
    for r in table.itertuples():
        prompts = MISSING if pd.isna(r.n_prompts) else str(r.n_prompts)
        lines.append(f"| {r.study.replace('_', ' ')} | {LABELS.get(r.method, r.method)} | {prompts} | "
                     f"{r.train_fraction:.0%} | {_score(r.value_mean, r.value_std, r.n_seeds)} | "
                     f"{format_params(r.trainable_params)} |")
    return "\n".join(lines)


def plot_ablations(table: pd.DataFrame, out: Path) -> Path:
    """Left: macro-F1 vs number of prompts (VPT-Deep line, VPT-Shallow point). Right: few-shot curves."""
    plt = _plt()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = ((left, table[table["study"].isin(["prompt_count", "shallow_vs_deep"])], "n_prompts",
               "prompt tokens per block (log scale)", "BraTS2020: macro-F1 vs number of prompts"),
              (right, table[table["study"] == "few_shot"], "train_fraction",
               "share of training patients (log scale)", "BraTS2020: macro-F1 vs training data"))
    for ax, rows, x, xlabel, title in panels:
        rows = rows.drop_duplicates(["method", "n_prompts", "train_fraction"])
        for method, points in rows.groupby("method", sort=False):
            points = points.sort_values(x)
            xs = points[x].astype(float) * (100 if x == "train_fraction" else 1)
            ax.errorbar(xs, points["value_mean"], yerr=points["value_std"].fillna(0),
                        fmt=f"-{MARKERS[method]}", color=COLORS[method], linewidth=2, markersize=8,
                        markeredgecolor="white", markeredgewidth=1.5, elinewidth=1.5, capsize=3,
                        label=LABELS[method].replace(" (ours)", ""))
        ax.set_xscale("log")
        if x == "train_fraction":
            ticks = [f * 100 for f in TRAIN_FRACTIONS]
            ax.set_xticks(ticks, [f"{t:g}%" for t in ticks])
        else:
            ax.set_xticks(list(PROMPT_COUNTS), [str(n) for n in PROMPT_COUNTS])
        ax.set_xlabel(xlabel, fontsize=8, color=INK_2)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        if rows["value_mean"].isna().all():
            ax.text(0.5, 0.5, "no runs yet", transform=ax.transAxes, ha="center", color=INK_2)
        else:
            ax.legend(fontsize=7.5, frameon=False, labelcolor=INK)
        _style(ax)
    fig.suptitle("Ablations on BraTS2020 (test macro-F1, mean ± std over seeds)", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def write_all(runs_dir: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h1, ablations = build_results_table(runs_dir), build_ablation_table(runs_dir)
    h1.to_csv(out_dir / "results.csv", index=False)
    (out_dir / "results.md").write_text(results_markdown(h1) + "\n", encoding="utf-8")
    ablations.to_csv(out_dir / "ablations.csv", index=False)
    (out_dir / "ablations.md").write_text(ablation_markdown(ablations) + "\n", encoding="utf-8")
    return [out_dir / "results.csv", out_dir / "results.md",
            plot_performance_vs_params(h1, out_dir / "h1_performance_vs_params.png"),
            out_dir / "ablations.csv", out_dir / "ablations.md", plot_ablations(ablations, out_dir / "ablations.png")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="H1 results table and BraTS ablation tables and figures.")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("experiments"))
    args = parser.parse_args()
    paths = write_all(args.runs, args.out)
    print((args.out / "results.md").read_text(encoding="utf-8"))
    print((args.out / "ablations.md").read_text(encoding="utf-8"))
    print("written:", *paths, sep="\n  ")
