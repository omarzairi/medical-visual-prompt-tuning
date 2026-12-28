"""How far can the image quality drift before the model stops being reliable?

Another scanner or camera changes contrast, brightness, noise and sharpness. This study alters the test images
in these four ways, at three strengths, and measures for each task: AUC, share of images refused by the router,
and how often the true diagnosis is still in the list of possible diagnoses. Nothing is retrained or refitted.
The dangerous case is a falling AUC with few refusals: the model is wrong and does not say so.
These are simulated changes; they do not replace a test on images from another hospital.

    python -m experiments.scanner_shift --run runs/h2_multi_s42

Needs `reliability.npz` in the run folder (`python -m experiments.reliability`).
Writes scanner_shift.json, scanner_shift.md and scanner_shift.png there.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import matplotlib
import numpy as np
import timm
from PIL import Image, ImageEnhance, ImageFilter
from scipy.special import softmax

from app.predictor import Diagnoser
from data import build_dataset
from data.common import build_transforms, get_task
from evaluation.metrics import classification_metrics
from evaluation.reliability import possible_labels
from experiments.reliability import _sample, collect

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Value at strength 1, 2, 3. Noise: standard deviation in grey levels. Blur: radius in % of the image width.
SHIFTS = {"contrast": (0.75, 0.5, 0.3), "brightness": (0.75, 0.5, 0.3), "noise": (8, 16, 32), "blur": (0.4, 0.8, 1.6)}
TASK_NAMES = {"chestxray14": "Chest X-ray", "brats2020": "Brain MRI", "ham10000": "Skin lesion"}


def shift_image(image: Image.Image, kind: str, strength: int, seed: int = 0) -> Image.Image:
    values, image = SHIFTS[kind], image.convert("RGB")
    if strength == 0:
        return image
    value = values[strength - 1]
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance(value)
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(value)
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(max(value * image.width / 100, 0.3 * strength)))
    pixels = np.asarray(image, float)
    noise = np.random.default_rng(seed).normal(0, value, pixels.shape[:2])[..., None]      # same on the 3 channels
    return Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))


class Shifted:
    """Alters the raw image, then applies the usual transform. Each image always gets the same noise."""

    def __init__(self, transform, kind: str, strength: int):
        self.transform, self.kind, self.strength = transform, kind, strength

    def __call__(self, image: Image.Image):
        seed = zlib.crc32(image.tobytes())
        return self.transform(shift_image(image, self.kind, self.strength, seed))


def measure(diagnoser: Diagnoser, task: str, features: np.ndarray, logits: np.ndarray, labels: np.ndarray) -> dict:
    spec = get_task(task)
    metrics = classification_metrics(logits, labels, spec.multilabel)
    row = {"auc": metrics["mean_auc" if spec.multilabel else "auc"],
           "refused": float(np.mean([t is None for t in diagnoser.router.route(features)])),
           "wrong_exam": float(np.mean([t not in (None, task) for t in diagnoser.router.route(features)]))}
    if not spec.multilabel:
        probs = softmax(logits / diagnoser.temperature[task], axis=1)
        keep = possible_labels(probs, diagnoser.thresholds[task], at_least_one=True)
        row["coverage"] = float(keep[np.arange(len(labels)), labels.astype(int)].mean())
    return row


def to_markdown(report: dict) -> str:
    lines = ["| Exam | Change | Strength | AUC | Refused | True diagnosis in the list |", "|---|---|---|---|---|---|"]
    for r in report["rows"]:
        coverage = f"{r['coverage']:.0%}" if "coverage" in r else "–"
        lines.append(f"| {TASK_NAMES[r['task']]} | {r['shift']} | {r['strength']} | {r['auc']:.3f} | {r['refused']:.0%} "
                     f"| {coverage} |")
    return "\n".join(lines)


def save_figure(report: dict, path: Path) -> None:
    """One column per exam: AUC on top, refusals below, one line per kind of change."""
    tasks = list(dict.fromkeys(r["task"] for r in report["rows"]))
    colours = dict(zip(SHIFTS, ("#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7")))
    fig, axes = plt.subplots(2, len(tasks), figsize=(3.6 * len(tasks) + 1, 5), sharex=True, sharey="row",
                             squeeze=False)
    for j, task in enumerate(tasks):
        rows = [r for r in report["rows"] if r["task"] == task]
        for kind in SHIFTS:
            line = sorted((r for r in rows if r["shift"] in ("none", kind)), key=lambda r: r["strength"])
            for i, measure_name in enumerate(("auc", "refused")):
                axes[i, j].plot([r["strength"] for r in line], [r[measure_name] for r in line], "o-", lw=2, ms=6,
                                color=colours[kind], label=kind)
        axes[0, j].set_title(TASK_NAMES[task])
        axes[1, j].set(xlabel="strength of the change", ylim=(-0.03, 1.03), xticks=range(4))
    axes[0, 0].set_ylabel("AUC")
    axes[1, 0].set_ylabel("share of images refused")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Test a trained run on images of lower quality.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-root", nargs="+", default=[], metavar="TASK=PATH", help="default: the run's folders")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--tasks", nargs="+", default=None, help="default: all tasks of the run")
    parser.add_argument("--max-test", type=int, default=1000, help="test images per task")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(argv)

    diagnoser = Diagnoser(args.run)
    cfg, model = diagnoser.cfg, diagnoser.model
    roots = {**cfg.data_root, **dict(pair.split("=", 1) for pair in args.data_root)}
    data_cfg = timm.data.resolve_model_data_config(model.backbone)
    transform = build_transforms(cfg.image_size, data_cfg["mean"], data_cfg["std"], train=False)
    conditions = [("none", 0), *((kind, s) for kind in SHIFTS for s in (1, 2, 3))]

    rows = []
    for task in args.tasks or cfg.tasks:
        split_csv = args.splits_dir / f"{task}_split.csv"
        for kind, strength in conditions:
            change = transform if strength == 0 else Shifted(transform, kind, strength)
            dataset = _sample(build_dataset(task, roots[task], "test", change,
                                            split_csv if split_csv.exists() else None, cfg.seed), args.max_test)
            output = collect(model, dataset, diagnoser.device, get_task(task).task_id, num_workers=args.num_workers)
            rows.append({"task": task, "shift": kind, "strength": strength, "images": len(dataset),
                         **measure(diagnoser, task, *output)})
            print(rows[-1], flush=True)
    report = {"run": args.run.name, "rows": rows}
    (args.run / "scanner_shift.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.run / "scanner_shift.md").write_text(to_markdown(report) + "\n", encoding="utf-8")
    save_figure(report, args.run / "scanner_shift.png")
    return report


if __name__ == "__main__":
    main()
