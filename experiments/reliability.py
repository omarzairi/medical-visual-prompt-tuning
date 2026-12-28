"""Does the model know when it does not know? Fits the reliability layer of a trained 3-task run and tests it.

    python -m experiments.reliability --run runs/h2_multi_s42 \
        --data-root $(cat data/processed/data_roots.txt) --ood <folder of any other images>

Fitted on train / val, measured on test, nothing is retrained:
- routing: is each image sent to its own task, and how many are refused? Refusal is tested on images the
  model has no task for: `--ood`, and each of the 3 modalities in turn when the router is built without it.
- calibration: expected calibration error before and after temperature scaling (single-label tasks).
- possible diagnoses: how often the true label is in the list (overall and for the worst class), and the
  length of the list. The target is 1 - alpha for every class.
- answering only when sure: error rate on the 100%, 80% and 50% most confident images.

Writes to the run folder: `reliability.npz` (read by the demo), `reliability.json`, `reliability.md`,
`reliability.png`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from scipy.special import expit, softmax
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, Subset

from data import build_dataset
from data.common import build_transforms, get_task
from evaluation.reliability import (
    ImageRouter, calibration_error, fit_temperature, label_thresholds, possible_labels, risk_coverage,
)
from experiments.xai_brats import load_trained_model

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
TITLES = {"chestxray14": "ChestX-ray14", "brats2020": "BraTS2020", "ham10000": "HAM10000"}


class ImageFolder(Dataset):
    """Every image under a folder, without labels: what the model should refuse."""

    def __init__(self, root: Path, transform, limit: int, seed: int = 42):
        paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise FileNotFoundError(f"no image under {root}")
        picked = np.random.default_rng(seed).permutation(len(paths))[:limit]
        self.paths, self.transform = [paths[i] for i in picked], transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        return self.transform(Image.open(self.paths[i])), 0, 0


def _sample(dataset: Dataset, limit: int, seed: int = 42) -> Dataset:
    if len(dataset) <= limit:
        return dataset
    return Subset(dataset, sorted(np.random.default_rng(seed).choice(len(dataset), limit, replace=False).tolist()))


@torch.no_grad()
def collect(model, dataset: Dataset, device, task_id: int | None = None, batch_size: int = 64,
            num_workers: int = 0) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Backbone features (no prompts: the router works before the task is known), logits, labels."""
    features, logits, labels = [], [], []
    for x, y, _ in DataLoader(dataset, batch_size=batch_size, num_workers=num_workers):
        x = x.to(device)
        features.append(model.backbone(x).float().cpu())
        if task_id is not None:
            logits.append(model(x, task_id).float().cpu())
        labels.append(y)
    return (torch.cat(features).numpy(), torch.cat(logits).numpy() if logits else None, torch.cat(labels).numpy())


# ---------------------------------------------------------------- measures

def routing_report(router: ImageRouter, test: dict[str, np.ndarray], train: dict[str, np.ndarray],
                   val: dict[str, np.ndarray], ood: np.ndarray | None, keep: float) -> dict:
    report: dict = {"tasks": {}, "unknown": {}}
    for task, features in test.items():
        routed = router.route(features)
        report["tasks"][task] = {"correct": float(np.mean([r == task for r in routed])),
                                 "refused": float(np.mean([r is None for r in routed])), "n": len(routed)}

    def refusal(r: ImageRouter, unknown: np.ndarray, known: list[np.ndarray]) -> dict:
        known_scores = np.concatenate([r.scores(f).min(1) for f in known])
        unknown_scores = r.scores(unknown).min(1)
        target = np.r_[np.zeros(len(known_scores)), np.ones(len(unknown_scores))]
        return {"refused": float((unknown_scores > 1).mean()), "n": len(unknown),
                "auc": float(roc_auc_score(target, np.r_[known_scores, unknown_scores]))}

    if ood is not None:
        report["unknown"]["other images"] = refusal(router, ood, list(test.values()))
    for left_out in test:
        others = [t for t in test if t != left_out]
        if len(others) > 1:
            partial = ImageRouter.fit({t: train[t] for t in others}, {t: val[t] for t in others}, keep)
            report["unknown"][f"{left_out} (task removed)"] = refusal(partial, test[left_out],
                                                                     [test[t] for t in others])
    return report


def diagnosis_report(task: str, val: tuple[np.ndarray, np.ndarray], test: tuple[np.ndarray, np.ndarray],
                     alpha: float) -> tuple[dict, dict]:
    """(the numbers, what the demo needs). `val` and `test` are (logits, labels)."""
    spec = get_task(task)
    (val_logits, val_y), (logits, y) = val, test
    if spec.multilabel:
        temperature, val_probs, probs, val_targets, targets = 1.0, expit(val_logits), expit(logits), val_y, y
    else:
        temperature = fit_temperature(val_logits, val_y)
        val_probs, probs = (softmax(z / temperature, axis=1) for z in (val_logits, logits))
        val_targets, targets = (np.eye(spec.num_classes)[labels] for labels in (val_y, y))
    thresholds = label_thresholds(val_probs, val_targets, alpha)
    keep = possible_labels(probs, thresholds, at_least_one=not spec.multilabel)
    present = targets > 0
    per_label = [float(keep[present[:, k], k].mean()) if present[:, k].any() else None
                 for k in range(spec.num_classes)]
    report = {"n": len(y), "target": 1 - alpha, "coverage": float(keep[present].mean()),
              "coverage_per_label": per_label, "worst_label_coverage": min(c for c in per_label if c is not None),
              "mean_list_length": float(keep.sum(1).mean()), "n_labels": spec.num_classes,
              "never_ruled_out": int((thresholds == 0).sum())}
    if not spec.multilabel:
        correct = probs.argmax(1) == y
        coverage, risk = risk_coverage(probs.max(1), correct)
        report.update(temperature=temperature, ece_before=calibration_error(softmax(logits, axis=1), y),
                      ece_after=calibration_error(probs, y), single_answer=float((keep.sum(1) == 1).mean()),
                      error={f"{share:.0%}": float(risk[max(int(share * len(risk)) - 1, 0)])
                             for share in (1.0, 0.8, 0.5)},
                      curve={"coverage": coverage.tolist(), "risk": risk.tolist()})
    return report, {f"{task}_temperature": np.array(temperature), f"{task}_thresholds": thresholds}


# ---------------------------------------------------------------- outputs

def to_markdown(report: dict) -> str:
    lines = ["| Test images | Sent to the right task | Refused |", "|---|---|---|"]
    lines += [f"| {TITLES[t]} (n={r['n']}) | {r['correct']:.1%} | {r['refused']:.1%} |"
              for t, r in report["routing"]["tasks"].items()]
    lines += ["", "| Images the model has no task for | Refused | Detection AUC |", "|---|---|---|"]
    lines += [f"| {name} (n={r['n']}) | {r['refused']:.1%} | {r['auc']:.3f} |"
              for name, r in report["routing"]["unknown"].items()]
    lines += ["", "| Task | True label in the list (target) | Worst label | List length | Calibration error, "
              "before → after | Error at 100% / 80% / 50% answered |", "|---|---|---|---|---|---|"]
    for task, r in report["diagnosis"].items():
        single = "ece_before" in r
        lines.append(f"| {TITLES[task]} | {r['coverage']:.1%} ({r['target']:.0%}) | {r['worst_label_coverage']:.1%} | "
                     f"{r['mean_list_length']:.1f} of {r['n_labels']} | "
                     + (f"{r['ece_before']:.3f} → {r['ece_after']:.3f} | " if single else "— | ")
                     + (" / ".join(f"{e:.1%}" for e in r["error"].values()) if single else "—") + " |")
    return "\n".join(lines)


def save_figure(router: ImageRouter, test: dict[str, np.ndarray], ood: np.ndarray | None, report: dict,
                out: Path) -> Path:
    """Left: how typical each test image looks to the router. Right: error rate against share answered."""
    from matplotlib.figure import Figure

    from experiments.compare_methods import _style
    colors = {"chestxray14": "#257de0", "brats2020": "#00a07f", "ham10000": "#f2a600"}
    fig = Figure(figsize=(10, 3.8))
    left, right = fig.subplots(1, 2)
    groups = [(TITLES[t], router.scores(f).min(1), colors[t]) for t, f in test.items()]
    if ood is not None:
        groups.append(("Other images", router.scores(ood).min(1), "#ec4647"))
    rng = np.random.default_rng(0)
    for row, (name, scores, color) in enumerate(groups):
        left.scatter(scores, row + rng.uniform(-0.25, 0.25, len(scores)), s=8, alpha=0.5, color=color, linewidths=0)
    left.axvline(1, color="#191919", linewidth=1.2, linestyle="--")
    left.set_xscale("log")
    left.set_yticks(range(len(groups)), [name for name, _, _ in groups])
    left.invert_yaxis()
    left.set_xlabel("distance to the nearest task (dashed line: refused beyond it)", fontsize=8)
    left.set_title("Known or unknown image?", fontsize=10, loc="left")
    for task, r in report["diagnosis"].items():
        if "curve" in r:
            right.plot(100 * np.array(r["curve"]["coverage"]), 100 * np.array(r["curve"]["risk"]), linewidth=2,
                       color=colors[task], label=TITLES[task])
    right.set_xlabel("share of images answered, most confident first (%)", fontsize=8)
    right.set_ylabel("error rate (%)", fontsize=8)
    right.set_title("Answering only when sure", fontsize=10, loc="left")
    if right.lines:
        right.legend(frameon=False, fontsize=8)
    _style(left), _style(right)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Fit and test the reliability layer of a trained run.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-root", nargs="+", default=[], metavar="TASK=PATH", help="default: the run's folders")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--ood", type=Path, default=None, help="folder of images the model should refuse")
    parser.add_argument("--alpha", type=float, default=0.1, help="accepted miss rate of the diagnosis list")
    parser.add_argument("--keep", type=float, default=0.95, help="share of known images the router must accept")
    parser.add_argument("--max-train", type=int, default=2000, help="training images per task for the router")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_trained_model(args.run, device)
    roots = {**cfg.data_root, **dict(pair.split("=", 1) for pair in args.data_root)}
    data_cfg = timm.data.resolve_model_data_config(model.backbone)
    transform = build_transforms(cfg.image_size, data_cfg["mean"], data_cfg["std"], train=False)

    data: dict[str, dict[str, tuple]] = {"train": {}, "val": {}, "test": {}}
    for task in cfg.tasks:
        split_csv = args.splits_dir / f"{task}_split.csv"
        for split in data:
            dataset = build_dataset(task, roots[task], split, transform,
                                    split_csv if split_csv.exists() else None, cfg.seed)
            router_only = split == "train"
            data[split][task] = collect(model, _sample(dataset, args.max_train) if router_only else dataset, device,
                                        None if router_only else get_task(task).task_id, num_workers=args.num_workers)
            print(f"{task} {split}: {len(data[split][task][0])} images", flush=True)
    features = {split: {task: d[0] for task, d in tasks.items()} for split, tasks in data.items()}
    ood = None if args.ood is None else collect(model, ImageFolder(args.ood, transform, args.max_train), device,
                                                num_workers=args.num_workers)[0]

    router = ImageRouter.fit(features["train"], features["val"], args.keep)
    report = {"run": args.run.name, "routing": routing_report(router, features["test"], features["train"],
                                                              features["val"], ood, args.keep), "diagnosis": {}}
    state = router.state()
    for task in cfg.tasks:
        report["diagnosis"][task], extra = diagnosis_report(task, data["val"][task][1:], data["test"][task][1:],
                                                            args.alpha)
        state.update(extra)
    np.savez_compressed(args.run / "reliability.npz", **state)
    (args.run / "reliability.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.run / "reliability.md").write_text(to_markdown(report) + "\n", encoding="utf-8")
    save_figure(router, features["test"], ood, report, args.run / "reliability.png")
    print(to_markdown(report))
    return report


if __name__ == "__main__":
    main()
