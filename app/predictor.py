"""One image in, one careful answer out: the logic of the demo, without the web page.

A run folder needs `results.json`, `best.pt` (written by training) and `reliability.npz` (written by
`python -m experiments.reliability`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from scipy.special import expit, softmax
from torchvision import transforms

from data.chestxray_loader import CHEST_CLASSES
from data.common import build_transforms, get_task
from evaluation.interpretability import attention_rollout, gradcam
from evaluation.similar_cases import CaseIndex
from evaluation.reliability import ImageRouter, possible_labels
from experiments.xai_brats import load_trained_model

LABELS = {
    "chestxray14": tuple(name.replace("_", " ") for name in CHEST_CLASSES),
    "brats2020": ("No tumour", "Necrotic core", "Edema", "Enhancing tumour"),
    "ham10000": ("Actinic keratosis", "Basal cell carcinoma", "Benign keratosis", "Dermatofibroma", "Melanoma",
                 "Nevus (mole)", "Vascular lesion"),
}


@dataclass
class Diagnosis:
    """`task` is None when the image was refused. `possible` holds the labels that cannot be ruled out."""

    task: str | None
    scores: dict[str, float]                                       # router score per task; <= 1 is accepted
    probabilities: dict[str, float] = field(default_factory=dict)
    possible: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)            # possible only for lack of validation cases
    confident: bool = False                                        # exactly one possible diagnosis
    image: Image.Image | None = None                               # what the model saw
    heatmap: np.ndarray | None = None                              # (H, W) in [0, 1]
    similar: list[tuple[Image.Image, str, float]] = field(default_factory=list)   # image, diagnosis, similarity


class Diagnoser:
    def __init__(self, run_dir: str | Path, device: str | None = None):
        run_dir = Path(run_dir)
        if not (run_dir / "reliability.npz").exists():
            raise FileNotFoundError(f"{run_dir / 'reliability.npz'} not found: run "
                                    f"`python -m experiments.reliability --run {run_dir.as_posix()} ...` first")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.cfg = load_trained_model(run_dir, self.device)
        with np.load(run_dir / "reliability.npz") as state:
            self.router = ImageRouter.from_state(state)
            self.temperature = {t: float(state[f"{t}_temperature"]) for t in self.router.tasks}
            self.thresholds = {t: state[f"{t}_thresholds"] for t in self.router.tasks}
        self.cases: dict[str, CaseIndex] = {}
        if (run_dir / "cases.npz").exists():                       # optional: `python -m experiments.similar_cases`
            with np.load(run_dir / "cases.npz") as state:
                self.cases = {t: CaseIndex.from_state(state, f"{t}_") for t in self.cfg.tasks
                              if f"{t}_features" in state}
        data_cfg = timm.data.resolve_model_data_config(self.model.backbone)
        self.transform = build_transforms(self.cfg.image_size, data_cfg["mean"], data_cfg["std"], train=False)
        self.crop = transforms.Compose([transforms.Resize(self.cfg.image_size),
                                        transforms.CenterCrop(self.cfg.image_size)])

    def _similar(self, task: str, feature: np.ndarray, k: int = 3) -> list[tuple[Image.Image, str, float]]:
        cases, names = self.cases[task], LABELS[task]
        found = []
        for row, similarity in zip(*cases.search(feature, k)):
            label = cases.labels[row]
            name = names[label] if np.ndim(label) == 0 else ", ".join(names[i] for i in np.flatnonzero(label))
            found.append((Image.fromarray(cases.thumbs[row]), name or "No finding", float(similarity)))
        return found

    def diagnose(self, image: Image.Image, task: str | None = None, heatmap: str | None = "gradcam") -> Diagnosis:
        """`task` skips the automatic choice (and the refusal). `heatmap`: "gradcam", "rollout" or None."""
        x = self.transform(image)[None].to(self.device)
        with torch.no_grad():
            feature = self.model.backbone(x).float().cpu().numpy()
        result = Diagnosis(task or self.router.route(feature)[0],
                           dict(zip(self.router.tasks, self.router.scores(feature)[0].tolist())),
                           image=self.crop(image.convert("RGB")))
        if result.task is None:
            return result

        spec = get_task(result.task)
        with torch.no_grad():
            logits = self.model(x, spec.task_id).float().cpu().numpy()
        probs = expit(logits) if spec.multilabel else softmax(logits / self.temperature[result.task], axis=1)
        thresholds, names = self.thresholds[result.task], LABELS[result.task]
        keep = possible_labels(probs, thresholds, at_least_one=not spec.multilabel)[0]
        order = np.argsort(-probs[0])
        result.probabilities = {names[k]: float(probs[0, k]) for k in order}
        result.possible = [names[k] for k in order if keep[k] and (thresholds[k] > 0 or k == order[0])]
        result.unverified = [names[k] for k in order if keep[k] and names[k] not in result.possible]
        result.confident = not spec.multilabel and int(keep.sum()) == 1
        if heatmap is None:
            return result
        if result.task in self.cases:
            result.similar = self._similar(result.task, feature)
        result.heatmap = (gradcam(self.model, x[0], spec.task_id, target=int(order[0])) if heatmap == "gradcam"
                          else attention_rollout(self.model, x[0], spec.task_id).cpu()).numpy()
        return result
