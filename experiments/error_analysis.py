"""Confusion matrices, per-class scores and the worst mistakes of a finished run.

    python -m experiments.error_analysis runs/vpt_deep_ham10000
    python -m experiments.error_analysis runs/vpt_deep_multitask --top 50 --out reports/errors

Needs `test_predictions.npz` in the run folder (written by `training.train`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.error_analysis import analyse_run


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="runs/<run_name>, containing test_predictions.npz")
    parser.add_argument("--out", type=Path, default=None, help="default: <run_dir>/error_analysis")
    parser.add_argument("--top", type=int, default=20, help="failure cases listed per task")
    args = parser.parse_args(argv)
    summary = analyse_run(args.run_dir, args.out, args.top)
    for task, s in summary.items():
        print(f"{task}: {s['n_test']} test images, weakest class {s['worst_class']} (F1 {s['worst_f1']:.3f}), "
              f"{s['n_failures_listed']} failure cases listed")
    print(f"written to {args.out or args.run_dir / 'error_analysis'}")
    return summary


if __name__ == "__main__":
    main()
