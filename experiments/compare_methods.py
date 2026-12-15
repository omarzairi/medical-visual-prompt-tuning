"""Build the final comparison table (hypothesis H1). TODO(team).

What to build
-------------
`build_results_table(runs_dir="runs") -> pandas.DataFrame`: read every `runs/*/results.json`
(written by `training/train.py`) and return one row per (method, task) with: accuracy,
balanced_accuracy, macro_f1, auc / mean_auc, trainable parameters, trainable %, train_seconds,
peak_gpu_mb. Average over seeds (group by method + tasks + n_prompts) and show the std.

Then: save it as `experiments/results.csv` and a markdown table for the README "Results" section,
and plot performance vs. trainable parameters (log x-axis) — the figure that answers H1
("VPT reaches ~95% of full fine-tuning with ~1% of the parameters").

    python -m experiments.compare_methods --runs runs
"""

from __future__ import annotations


def build_results_table(runs_dir="runs"):
    raise NotImplementedError("TODO(team): results table — see experiments/compare_methods.py docstring")
