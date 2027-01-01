"""Run every experiment of the project, one training run at a time.

    python -m experiments.run_ablations --study ablation --dry-run          # list the runs, train nothing
    python -m experiments.run_ablations --study ablation --seeds 42 43 44 \
        --data-root brats2020=/kaggle/working/brats2020 --output-dir /kaggle/working/runs
    python -m experiments.run_ablations --study h1 --seeds 42 --only h1_adapter \
        --data-root chestxray14=... brats2020=... ham10000=...
    # everything, shared between 4 Kaggle accounts (this one does part 2), stopping before the 12 h limit:
    python -m experiments.run_ablations --study all --shard 2/4 --max-hours 11 --data-root ...

- h1: one 3-task run per method: h1_linear_probe, h1_adapter, h1_full_finetune (_s<seed>), and for
  VPT-Deep (5 shared + 5 own prompts) H2's multi-task run h2_multi_s<seed>, which is not trained twice.
- h2: the multi-task run h2_multi and one single-task run per task (h2_single_<task>).
- h3: full fine-tuning on BraTS2020 (h3_full_finetune_brats2020) and its VPT-Deep side, H2's BraTS run.
- balancing: mts_equal, mts_sqrt, mts_proportional (how the 3 tasks share the batches).
- ablation (BraTS2020 only, no shared prompts): VPT-Deep with 1/5/10/50 prompts, VPT-Shallow with 10,
  and train_fraction 0.01/0.1/1.0 for VPT-Deep (10 prompts), the linear probe and full fine-tuning.
  VPT-Deep / 10 prompts / 100% is one run used by both studies. Named abl_..._s<seed>.
- all: the five studies; a run used by several of them is trained once, and a seed is finished before the next.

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
from models.vit_backbone import BIOMEDCLIP, DINOV3
from training.engine import SAMPLING_EXPONENT

REPO = Path(__file__).resolve().parents[1]
STUDIES = ("h1", "h2", "h3", "balancing", "ablation", "sequences", "backbones", "all")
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
H2_CONFIGS = {"h2_multi": "configs/h2_multitask.yaml",
              **{f"h2_single_{task}": f"configs/h2_single_{task}.yaml" for task in TASKS}}
H3_CONFIGS = {"h3_full_finetune_brats2020": "configs/full_finetune_brats2020.yaml",
              "h2_single_brats2020": "configs/h2_single_brats2020.yaml"}
SEQUENCES_CONFIG = "configs/h2_single_brats2020.yaml"
BALANCING_CONFIG = "configs/vpt_deep_multitask.yaml"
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


def _runs(configs: dict[str, str]) -> list[Run]:
    return [Run(name, config) for name, config in configs.items()]


def h1_runs() -> list[Run]:
    return _runs(H1_CONFIGS)


def balancing_runs() -> list[Run]:
    return [Run(f"mts_{s}", BALANCING_CONFIG, (f"task_sampling={s}",)) for s in SAMPLING_EXPONENT]


def sequences_runs() -> list[Run]:
    """Trained on complete exams (H2's BraTS2020 run) against trained with half of the slices incomplete."""
    return [Run("h2_single_brats2020", SEQUENCES_CONFIG),
            Run("seq_dropout_brats2020", SEQUENCES_CONFIG, ("sequence_dropout=0.5",))]


def backbones_runs() -> list[Run]:
    """H2's multi-task VPT-Deep on three frozen ViT-B/16: ImageNet, DINOv3 (web images), BiomedCLIP (medical)."""
    return [Run(name, H2_CONFIGS["h2_multi"], (f"backbone={backbone}",) if backbone else ())
            for name, backbone in (("h2_multi", None), ("bb_dinov3", DINOV3), ("bb_biomedclip", BIOMEDCLIP))]


def study_runs(study: str) -> list[Run]:
    """The runs of one seed of a study, without the seed. "all" keeps one copy of the shared runs.
    "backbones" is run apart: adding it to "all" would change the parts already given to each machine."""
    if study == "all":
        return list({r.name: r for s in STUDIES if s not in ("backbones", "all")
                     for r in study_runs(s)}.values())
    return {"h1": h1_runs, "h2": lambda: _runs(H2_CONFIGS), "h3": lambda: _runs(H3_CONFIGS),
            "balancing": balancing_runs, "ablation": ablation_runs, "sequences": sequences_runs,
            "backbones": backbones_runs}[study]()


def plan(study: str, seeds: Sequence[int], only: Sequence[str] = (), shard: tuple[int, int] = (1, 1)) -> list[Run]:
    """Every run of `study` for every seed, named <name>_s<seed>; `only` keeps names containing one of them,
    `shard=(k, n)` keeps every n-th run starting at the k-th, so n machines share the work."""
    if study not in STUDIES:
        raise ValueError(f"unknown study {study!r}; valid: {', '.join(STUDIES)}")
    runs = [Run(f"{r.name}_s{seed}", r.config, (*r.overrides, f"seed={seed}"))
            for seed in seeds for r in study_runs(study)]
    k, n = shard
    return [r for r in runs if not only or any(text in r.name for text in only)][k - 1::n]


def parse_shard(text: str) -> tuple[int, int]:
    """"2/4" -> (2, 4): the second of four parts."""
    try:
        k, n = (int(part) for part in text.split("/"))
    except ValueError:
        k, n = 0, 0
    if not 1 <= k <= n:
        raise ValueError(f"shard must look like 2/4 (part 2 of 4), got {text!r}")
    return k, n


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
            runner: Callable[[list[str]], int] = _subprocess_runner, max_hours: float | None = None,
            clock: Callable[[], float] = time.perf_counter) -> dict[str, list[str]]:
    """Train each run unless its results.json exists; keep going after a failure. Returns the summary.

    With `max_hours`, no run is started that would end after the limit if it lasted as long as the longest
    run so far; the runs not started are listed under "left"."""
    session_start, longest = clock(), 0.0
    summary: dict[str, list[str]] = {"done": [], "skipped": [], "failed": []}
    for k, run in enumerate(runs, start=1):
        if (output_dir / run.name / "results.json").exists():
            print(f"[{k}/{len(runs)}] {run.name}: results.json exists, skipped")
            summary["skipped"].append(run.name)
            continue
        start = clock()
        if max_hours is not None and start - session_start + longest > max_hours * 3600:
            summary["left"] = [r.name for r in runs[k - 1:] if not (output_dir / r.name / "results.json").exists()]
            print(f"stopping before the {max_hours:g} h limit: {len(summary['left'])} runs left")
            break
        print(f"[{k}/{len(runs)}] {run.name}: training", flush=True)
        try:
            code = runner(command(run, output_dir, extra))
        except Exception as error:          # noqa: BLE001 - report it and go on with the next run
            print(f"{run.name}: could not start: {error}")
            code = -1
        seconds = clock() - start
        longest, minutes = max(longest, seconds), seconds / 60
        ok = code == 0 and (output_dir / run.name / "results.json").exists()
        summary["done" if ok else "failed"].append(run.name)
        print(f"[{k}/{len(runs)}] {run.name}: {'done' if ok else f'FAILED (exit code {code})'} in {minutes:.1f} min",
              flush=True)
    return summary


def print_summary(summary: dict[str, list[str]]) -> None:
    print("\nsummary: " + ", ".join(f"{len(names)} {status}" for status, names in summary.items()))
    for status in ("failed", "left"):
        for name in summary.get(status, []):
            print(f"  {status}: {name}")


def main(argv: list[str] | None = None, runner: Callable[[list[str]], int] = _subprocess_runner) -> int:
    parser = argparse.ArgumentParser(description="Run the experiments of one study, or all of them.")
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--only", nargs="+", default=[], metavar="TEXT", help="keep runs whose name contains TEXT")
    parser.add_argument("--shard", type=parse_shard, default=(1, 1), metavar="K/N",
                        help="do part K of N, to share the runs between machines or accounts")
    parser.add_argument("--max-hours", type=float, default=None, help="start no run that would end after this")
    parser.add_argument("--data-root", nargs="+", action="extend", default=[], metavar="TASK=PATH")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE",
                        help="extra config overrides for every run (e.g. num_workers=4)")
    parser.add_argument("--dry-run", action="store_true", help="print the runs and their commands only")
    args = parser.parse_args(argv)

    runs = plan(args.study, args.seeds, args.only, args.shard)
    output_dir = args.output_dir.resolve()
    extra = [*data_root_overrides(args.data_root), *args.set]
    if args.dry_run:
        for run in runs:
            state = "done" if (output_dir / run.name / "results.json").exists() else "to run"
            print(f"{run.name:<36} {state:<7} {' '.join(command(run, output_dir, extra)[2:])}")
        print(f"\n{len(runs)} runs for seeds {', '.join(map(str, args.seeds))}")
        return 0
    summary = run_all(runs, output_dir, extra, runner, args.max_hours)
    print_summary(summary)
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
