"""Run the H1 comparison or the BraTS ablations, one training run at a time.

    python -m experiments.run_ablations --study ablation --dry-run          # list the runs, train nothing
    python -m experiments.run_ablations --study ablation --seeds 42 43 44 \
        --data-root brats2020=/kaggle/working/brats2020 --output-dir /kaggle/working/runs
    python -m experiments.run_ablations --study h1 --seeds 42 --only h1_adapter \
        --data-root chestxray14=... brats2020=... ham10000=...

- h1: one 3-task run per method: h1_linear_probe, h1_adapter, h1_full_finetune (_s<seed>), and for
  VPT-Deep (5 shared + 5 own prompts) H2's multi-task run h2_multi_s<seed>, which is not trained twice.
- ablation (BraTS2020 only, no shared prompts): VPT-Deep with 1/5/10/50 prompts, VPT-Shallow with 10,
  and train_fraction 0.01/0.1/1.0 for VPT-Deep (10 prompts), the linear probe and full fine-tuning.
  VPT-Deep / 10 prompts / 100% is one run used by both studies. Named abl_..._s<seed>.

Each run is `python -m training.train` in its own process (a crash or out-of-memory error does not stop
the others). A run whose `results.json` exists is skipped, so an interrupted Kaggle session can simply
be restarted with the same command. Ends with a summary; exit code 1 if a run failed.
Results: `python -m experiments.compare_methods --runs <output-dir>`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from data.common import TASKS

REPO = Path(__file__).resolve().parents[1]
STUDIES = ("h1", "ablation")
DEFAULT_SEEDS = (42, 43, 44)
PROMPT_COUNTS = (1, 5, 10, 50)
TRAIN_FRACTIONS = (0.01, 0.1, 1.0)

H1_CONFIGS = {          # run name prefix -> config (reused from the baselines and H2 where possible)
    "h1_linear_probe": "configs/linear_probe_multitask.yaml",
    "h1_adapter": "configs/adapter_multitask.yaml",
    "h1_full_finetune": "configs/full_finetune_multitask.yaml",
    # VPT-Deep (5 shared + 5 own prompts) is H2's multi-task run itself, not a copy of it: skipped if
    # H2 already trained it, and the H1 table reads it under this name.
    "h2_multi": "configs/h2_multitask.yaml",
}
ABLATION_CONFIGS = {
    "vpt_deep": "configs/abl_vpt_deep_brats2020.yaml",
    "vpt_shallow": "configs/abl_vpt_shallow_brats2020.yaml",
    "linear_probe": "configs/abl_linear_probe_brats2020.yaml",
    "full_finetune": "configs/abl_full_finetune_brats2020.yaml",
}


@dataclass(frozen=True)
class Run:
    name: str
    config: str
    overrides: tuple[str, ...] = field(default=())


def percent(fraction: float) -> str:
    """0.01 -> "1", 0.1 -> "10", 1.0 -> "100" (used in run names)."""
    return f"{fraction * 100:g}"


def ablation_runs() -> list[Run]:
    """The unique ablation runs of one seed (the shared VPT-Deep 10 / 100% run appears once)."""
    runs: dict[str, Run] = {}

    def add(method: str, n_prompts: int | None, fraction: float) -> None:
        name = f"abl_{method}" + (f"_p{n_prompts}" if n_prompts else "") + f"_f{percent(fraction)}"
        overrides = ((f"n_prompts={n_prompts}",) if n_prompts else ()) + (f"train_fraction={fraction}",)
        runs.setdefault(name, Run(name, ABLATION_CONFIGS[method], overrides))

    for n in PROMPT_COUNTS:
        add("vpt_deep", n, 1.0)
    add("vpt_shallow", 10, 1.0)
    for method, n_prompts in (("vpt_deep", 10), ("linear_probe", None), ("full_finetune", None)):
        for fraction in TRAIN_FRACTIONS:
            add(method, n_prompts, fraction)
    return list(runs.values())


def h1_runs() -> list[Run]:
    return [Run(name, config) for name, config in H1_CONFIGS.items()]


def plan(study: str, seeds: Sequence[int], only: Sequence[str] = ()) -> list[Run]:
    """Every run of `study` for every seed, named <name>_s<seed>; `only` keeps names containing one of them."""
    if study not in STUDIES:
        raise ValueError(f"unknown study {study!r}; valid: {', '.join(STUDIES)}")
    base = h1_runs() if study == "h1" else ablation_runs()
    runs = [Run(f"{r.name}_s{seed}", r.config, (*r.overrides, f"seed={seed}")) for seed in seeds for r in base]
    return [r for r in runs if not only or any(text in r.name for text in only)]


def data_root_overrides(pairs: Sequence[str]) -> list[str]:
    """["brats2020=/kaggle/working/brats2020"] -> ["data_root.brats2020=/kaggle/working/brats2020"]."""
    overrides = []
    for pair in pairs:
        task, sep, path = pair.partition("=")
        if not sep or task not in TASKS:
            raise ValueError(f"--data-root expects task=path with task in {', '.join(TASKS)}, got {pair!r}")
        overrides.append(f"data_root.{task}={Path(path).as_posix()}")
    return overrides


def command(run: Run, output_dir: Path, extra: Sequence[str] = ()) -> list[str]:
    return [sys.executable, "-m", "training.train", "--config", run.config, "--set", *run.overrides,
            f"run_name={run.name}", f"output_dir={output_dir.as_posix()}", *extra]


def _subprocess_runner(cmd: list[str]) -> int:
    return subprocess.run(cmd, cwd=REPO).returncode


def run_all(runs: Sequence[Run], output_dir: Path, extra: Sequence[str] = (),
            runner: Callable[[list[str]], int] = _subprocess_runner) -> dict[str, list[str]]:
    """Train each run unless its results.json exists; keep going after a failure. Returns the summary."""
    summary: dict[str, list[str]] = {"done": [], "skipped": [], "failed": []}
    for k, run in enumerate(runs, start=1):
        if (output_dir / run.name / "results.json").exists():
            print(f"[{k}/{len(runs)}] {run.name}: results.json exists, skipped")
            summary["skipped"].append(run.name)
            continue
        print(f"[{k}/{len(runs)}] {run.name}: training", flush=True)
        start = time.perf_counter()
        try:
            code = runner(command(run, output_dir, extra))
        except Exception as error:          # noqa: BLE001 - report it and go on with the next run
            print(f"{run.name}: could not start: {error}")
            code = -1
        minutes = (time.perf_counter() - start) / 60
        ok = code == 0 and (output_dir / run.name / "results.json").exists()
        summary["done" if ok else "failed"].append(run.name)
        print(f"[{k}/{len(runs)}] {run.name}: {'done' if ok else f'FAILED (exit code {code})'} in {minutes:.1f} min",
              flush=True)
    return summary


def print_summary(summary: dict[str, list[str]]) -> None:
    print("\nsummary: " + ", ".join(f"{len(names)} {status}" for status, names in summary.items()))
    for name in summary["failed"]:
        print(f"  failed: {name}")


def main(argv: list[str] | None = None, runner: Callable[[list[str]], int] = _subprocess_runner) -> int:
    parser = argparse.ArgumentParser(description="Run the H1 comparison or the BraTS ablations.")
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--only", nargs="+", default=[], metavar="TEXT", help="keep runs whose name contains TEXT")
    parser.add_argument("--data-root", nargs="+", action="extend", default=[], metavar="TASK=PATH")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE",
                        help="extra config overrides for every run (e.g. num_workers=4)")
    parser.add_argument("--dry-run", action="store_true", help="print the runs and their commands only")
    args = parser.parse_args(argv)

    runs = plan(args.study, args.seeds, args.only)
    output_dir = args.output_dir.resolve()
    extra = [*data_root_overrides(args.data_root), *args.set]
    if args.dry_run:
        for run in runs:
            state = "done" if (output_dir / run.name / "results.json").exists() else "to run"
            print(f"{run.name:<36} {state:<7} {' '.join(command(run, output_dir, extra)[2:])}")
        print(f"\n{len(runs)} runs for seeds {', '.join(map(str, args.seeds))}")
        return 0
    summary = run_all(runs, output_dir, extra, runner)
    print_summary(summary)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
