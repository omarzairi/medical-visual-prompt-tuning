"""Task registry and image transforms shared by every dataset.

Every dataset in this project yields ``(image, label, task_id)`` where ``image`` is a
``FloatTensor[3, H, W]`` normalised with the backbone's mean/std. Task ids are fixed and match
the order of the model heads.
"""

from __future__ import annotations

from dataclasses import dataclass

from torchvision import transforms


@dataclass(frozen=True)
class TaskSpec:
    name: str
    task_id: int
    num_classes: int
    multilabel: bool


TASKS: dict[str, TaskSpec] = {
    "chestxray14": TaskSpec("chestxray14", 0, 14, multilabel=True),
    "brats2020": TaskSpec("brats2020", 1, 4, multilabel=False),
    "ham10000": TaskSpec("ham10000", 2, 7, multilabel=False),
}
TASK_BY_ID: dict[int, TaskSpec] = {t.task_id: t for t in TASKS.values()}


def get_task(name: str) -> TaskSpec:
    try:
        return TASKS[name]
    except KeyError:
        raise KeyError(f"unknown task {name!r}; valid tasks: {', '.join(TASKS)}") from None


def _to_rgb(img):
    # Module-level (not a lambda) so DataLoader workers can pickle it on Windows.
    return img.convert("RGB")


def build_transforms(image_size: int, mean: tuple, std: tuple, train: bool) -> transforms.Compose:
    """PIL image -> normalised ``FloatTensor[3, image_size, image_size]``.

    Grayscale images (X-rays, MRI) are converted to 3 identical channels first.
    Training adds light augmentation that is safe for all three modalities.
    """
    to_rgb = transforms.Lambda(_to_rgb)
    if train:
        resize = [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
        ]
    else:
        resize = [transforms.Resize(image_size), transforms.CenterCrop(image_size)]
    return transforms.Compose([to_rgb, *resize, transforms.ToTensor(), transforms.Normalize(mean, std)])
