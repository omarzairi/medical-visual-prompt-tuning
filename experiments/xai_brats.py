"""H3 on BraTS: are the prompt model's maps more on the tumour than full fine-tuning's?

For each trained run given (e.g. full fine-tuning and VPT-Deep on brats2020), on the same test slices
that contain tumour: attention rollout and Grad-CAM (for the true class), and the share of their hottest
pixels inside the tumour mask (`mask_overlap_score`). Writes one CSV row per (run, slice), prints the
mean and std per run, and saves a figure grid: image | mask | rollout and Grad-CAM of each run.

    python -m experiments.xai_brats --runs runs/full_finetune_brats2020 runs/vpt_deep_brats2020 \
                --data-root /kaggle/working/brats2020 --n-slices 200

`--data-root` is the preprocessed BraTS2020 folder that holds `index.csv` (the output of
`python -m data.brats_loader --out`, or Arij's Kaggle dataset), not the raw BraTS download.

Needs `BraTS2020SliceDataset.mask(i)`: the tumour mask of slice i, shape (H, W), aligned with the image
(nonzero = tumour). The overlap score resizes the heatmap to the mask, so a 240x240 mask is fine.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch

from data import build_dataset
from data.common import build_transforms, get_task
from evaluation.interpretability import attention_rollout, gradcam, mask_overlap_score
from models import build_model
from training.config import Config

TASK = get_task("brats2020")


def load_trained_model(run_dir: str | Path, device: torch.device | str = "cpu") -> tuple[torch.nn.Module, Config]:
    """Rebuild a run's model from its results.json and load its best.pt (only the trained tensors;
    the frozen backbone comes from the pretrained weights, as in training)."""
    run_dir = Path(run_dir)
    cfg = Config(**json.loads((run_dir / "results.json").read_text(encoding="utf-8"))["config"])
    model = build_model(cfg.method, cfg.backbone, cfg.pretrained, cfg.image_size, n_prompts=cfg.n_prompts,
                        n_shared_prompts=cfg.n_shared_prompts, adapter_bottleneck=cfg.adapter_bottleneck,
                        adapter_scale=cfg.adapter_scale)
    state = torch.load(run_dir / "best.pt", map_location="cpu")
    missing_trained = [n for n, p in model.named_parameters() if p.requires_grad and n not in state]
    if missing_trained:
        raise ValueError(f"{run_dir / 'best.pt'} lacks {len(missing_trained)} trained tensors, "
                         f"e.g. {missing_trained[0]}: wrong run or method?")
    model.load_state_dict(state, strict=False)
    return model.to(device).eval(), cfg


def tumour_slices(dataset, n_slices: int | None, seed: int = 42) -> list[int]:
    """Indices of slices whose mask is not empty: all of them, or a seeded sample of n_slices."""
    indices = [i for i in range(len(dataset)) if np.asarray(dataset.mask(i)).any()]
    if n_slices is not None and len(indices) > n_slices:
        indices = sorted(np.random.default_rng(seed).choice(indices, n_slices, replace=False).tolist())
    return indices


def score_slices(models: dict[str, torch.nn.Module], dataset, indices: list[int], top_frac: float = 0.2,
                 device: torch.device | str = "cpu") -> pd.DataFrame:
    """One row per (run, slice): label, overlap score of attention rollout and of Grad-CAM."""
    rows = []
    for i in indices:
        image, label, task_id = dataset[i]
        mask = torch.as_tensor(np.asarray(dataset.mask(i)))
        x = image.to(device)
        for name, model in models.items():
            rollout = attention_rollout(model, x, task_id).cpu()
            cam = gradcam(model, x, task_id, target=int(label))
            rows.append({"run": name, "slice": i, "label": int(label),
                         "rollout_overlap": mask_overlap_score(rollout, mask, top_frac),
                         "gradcam_overlap": mask_overlap_score(cam, mask, top_frac)})
    return pd.DataFrame(rows, columns=["run", "slice", "label", "rollout_overlap", "gradcam_overlap"])


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    return scores.groupby("run")[["rollout_overlap", "gradcam_overlap"]].agg(["mean", "std", "count"])


def save_figure(models: dict[str, torch.nn.Module], dataset, indices: list[int], out: Path,
                device: torch.device | str = "cpu") -> Path:
    """Grid for the report: one row per slice; image (FLAIR channel), mask, then rollout and Grad-CAM per run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = ["image", "mask"] + [f"{name}\n{kind}" for name in models for kind in ("rollout", "Grad-CAM")]
    fig, axes = plt.subplots(len(indices), len(columns), figsize=(2.2 * len(columns), 2.2 * len(indices)),
                             squeeze=False)
    for row, i in enumerate(indices):
        image, label, task_id = dataset[i]
        shown = image[0].numpy()
        panels = [(shown, "gray"), (np.asarray(dataset.mask(i)) > 0, "gray")]
        for model in models.values():
            panels.append((attention_rollout(model, image.to(device), task_id).cpu().numpy(), "jet"))
            panels.append((gradcam(model, image.to(device), task_id, target=int(label)).numpy(), "jet"))
        for col, (panel, cmap) in enumerate(panels):
            ax = axes[row, col]
            if cmap == "jet":
                ax.imshow(shown, cmap="gray")
                ax.imshow(panel, cmap=cmap, alpha=0.5)
            else:
                ax.imshow(panel, cmap=cmap)
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(columns[col], fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="H3 on BraTS: heatmap overlap with tumour masks.")
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="run folders trained on brats2020")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="preprocessed BraTS2020 folder (output of python -m data.brats_loader --out)")
    parser.add_argument("--split-csv", type=Path, default=Path("data/splits/brats2020_split.csv"))
    parser.add_argument("--n-slices", type=int, default=200)
    parser.add_argument("--n-figure", type=int, default=6, help="slices shown in the figure")
    parser.add_argument("--top-frac", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=Path("experiments/xai_brats"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, configs = {}, []
    for run in args.runs:
        models[run.name], cfg = load_trained_model(run, device)
        configs.append(cfg)
    data_cfg = timm.data.resolve_model_data_config(next(iter(models.values())).backbone)
    transform = build_transforms(configs[0].image_size, data_cfg["mean"], data_cfg["std"], train=False)
    split_csv = args.split_csv if args.split_csv.exists() else None
    dataset = build_dataset(TASK.name, args.data_root, "test", transform, split_csv, configs[0].seed)

    indices = tumour_slices(dataset, args.n_slices)
    scores = score_slices(models, dataset, indices, args.top_frac, device)
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out / "overlap_scores.csv", index=False)
    print(summarise(scores).round(3).to_string())
    figure = save_figure(models, dataset, indices[:args.n_figure], args.out / "heatmaps.png", device)
    print(f"\nscores: {args.out / 'overlap_scores.csv'}\nfigure: {figure}")