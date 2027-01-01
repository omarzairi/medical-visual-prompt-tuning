"""Compare the frozen encoders of `run_ablations --study backbones`: same prompts, same images, other encoder.

    python -m experiments.backbones --runs runs        # writes experiments/backbones.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.compare_methods import load_runs

NAMES = (("h2_multi_", "ViT-B/16 (ImageNet)"), ("bb_dinov3_", "DINOv3"), ("bb_biomedclip_", "BiomedCLIP"))


def to_markdown(runs_dir: str | Path) -> str:
    """Mean ± std over the seeds of each task's main metric, one row per encoder."""
    runs = load_runs(runs_dir, tuple(prefix for prefix, _ in NAMES))
    if runs.empty:
        raise SystemExit(f"no backbone run in {runs_dir}: python -m experiments.run_ablations --study backbones")
    tasks = {task: rows["metric"].iloc[0] for task, rows in runs.groupby("task")}
    lines = ["| Encoder | Seeds | " + " | ".join(f"{t} ({m})" for t, m in tasks.items()) + " |",
             "|---" * (len(tasks) + 2) + "|"]
    for prefix, name in NAMES:
        mine = runs[runs["run"].str.startswith(prefix)]
        if mine.empty:
            continue
        cells = []
        for task in tasks:
            values = mine.loc[mine["task"] == task, "value"]
            spread = f" ± {values.std():.3f}" if len(values) > 1 else ""
            cells.append(f"{values.mean():.3f}{spread}" if len(values) else "missing")
        lines.append(f"| {name} | {mine['seed'].nunique()} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the frozen encoders.")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("experiments"))
    args = parser.parse_args(argv)
    table = to_markdown(args.runs)
    (args.out / "backbones.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
