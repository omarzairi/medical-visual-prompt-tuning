"""Turn many frames (video file or camera) into one steady answer."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence

import cv2
import numpy as np
from PIL import Image

from app.predictor import Diagnosis


def read_frames(path: str, per_second: float = 2, max_frames: int = 60) -> Iterator[tuple[float, Image.Image]]:
    """(time in seconds, RGB frame), `per_second` times per second, for the first `max_frames` frames."""
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"cannot read the video {path}")
        rate = video.get(cv2.CAP_PROP_FPS)
        rate = rate if 1 <= rate <= 240 else 30                # camera recordings often store a wrong rate
        step, count = max(1, round(rate / per_second)), 0
        for i in range(max_frames * step):
            if not video.grab():
                break
            if i % step == 0:
                ok, frame = video.retrieve()
                if ok:
                    count += 1
                    yield i / rate, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not count:
            raise ValueError(f"no frame in the video {path}")
    finally:
        video.release()


def sharpness(image: Image.Image) -> float:
    """Variance of the Laplacian: high for sharp images."""
    return float(cv2.Laplacian(np.asarray(image.convert("L").resize((256, 256))), cv2.CV_64F).var())


def is_blurry(value: float, previous: Sequence[float], ratio: float = 0.3) -> bool:
    """Much less sharp than the frames seen so far. Skin is smooth, so no fixed limit would work."""
    return bool(previous) and value < ratio * float(np.median(previous))


def _most_suspicious(slices: list[Diagnosis], width: int = 3) -> list[Diagnosis]:
    """The `width` consecutive slices with the highest mean tumour probability.

    The frames of an MRI video show different parts of the brain: averaging them all would hide a small tumour.
    """
    tumour = [1 - r.probabilities["No tumour"] for r in slices]
    starts = range(max(1, len(slices) - width + 1))
    best = max(starts, key=lambda i: np.mean(tumour[i:i + width]))
    return slices[best:best + width]


def combine(results: Sequence[Diagnosis | None]) -> Diagnosis | None:
    """One answer for all frames. None = skipped frame (blurry).

    Refused if at least half of the frames are unknown. Otherwise: mean probabilities over the frames of the most
    frequent exam, and the diagnoses that are possible in at least half of them. For an MRI, only the 3 most
    suspicious slices in a row count. The 90% guarantee of the list was
    made for single images; it is not verified for videos.
    """
    read = [r for r in results if r is not None]
    if not read:
        return None
    known = [r for r in read if r.task is not None]
    if 2 * len(known) <= len(read):
        return Diagnosis(None, read[-1].scores, image=read[-1].image)
    task = Counter(r.task for r in known).most_common(1)[0][0]
    used = [r for r in known if r.task == task]
    if task == "brats2020":
        used = _most_suspicious(used)
    mean = {name: float(np.mean([r.probabilities[name] for r in used])) for name in used[0].probabilities}
    names = sorted(mean, key=mean.get, reverse=True)
    votes = Counter(name for r in used for name in (*r.possible, *r.unverified))
    possible = [n for n in names if 2 * votes[n] >= len(used)]
    multilabel = task == "chestxray14"
    possible = possible or ([] if multilabel else names[:1])
    return Diagnosis(task, used[-1].scores, {n: mean[n] for n in names}, possible,
                     confident=not multilabel and len(possible) == 1, image=used[-1].image)
