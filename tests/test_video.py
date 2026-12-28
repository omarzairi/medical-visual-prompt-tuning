import cv2
import numpy as np
import pytest
from PIL import Image, ImageFilter

from app.predictor import Diagnosis
from app.video import combine, is_blurry, read_frames, sharpness


def frame(probabilities, possible, task="ham10000"):
    return Diagnosis(task, {}, probabilities, possible)


def test_frames_are_read_at_the_requested_rate_and_never_too_many(tmp_path):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(40):                                                          # 4 seconds, red then blue (BGR)
        writer.write(np.full((48, 64, 3), (0, 0, 200) if i < 20 else (200, 0, 0), np.uint8))
    writer.release()
    frames = list(read_frames(path, per_second=2))
    assert [round(t, 1) for t, _ in frames] == [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]
    assert frames[0][1].size == (64, 48) and np.asarray(frames[0][1])[..., 0].mean() > 150        # RGB, not BGR
    assert len(list(read_frames(path, per_second=10, max_frames=5))) == 5
    with pytest.raises(ValueError):
        list(read_frames(str(tmp_path / "missing.mp4")))


def test_blurry_frames_are_found_relative_to_the_others():
    sharp = Image.fromarray(np.random.default_rng(0).integers(0, 255, (128, 128, 3), np.uint8))
    blurred = sharp.filter(ImageFilter.GaussianBlur(4))
    assert sharpness(blurred) < sharpness(sharp)
    seen = [sharpness(sharp)] * 3
    assert is_blurry(sharpness(blurred), seen) and not is_blurry(sharpness(sharp), seen)
    assert not is_blurry(sharpness(blurred), [])                                 # nothing to compare with yet


def test_combined_answer_is_the_mean_and_ignores_refused_frames():
    a = frame({"Melanoma": 0.8, "Nevus (mole)": 0.2}, ["Melanoma"])
    b = frame({"Nevus (mole)": 0.6, "Melanoma": 0.4}, ["Nevus (mole)", "Melanoma"])
    result = combine([a, None, Diagnosis(None, {}), b, a])
    assert result.task == "ham10000" and list(result.probabilities) == ["Melanoma", "Nevus (mole)"]
    assert result.probabilities["Melanoma"] == pytest.approx(2 / 3)
    assert result.possible == ["Melanoma"] and result.confident                  # the mole is possible in 1 of 3 only
    assert combine([a, b]).possible == ["Melanoma", "Nevus (mole)"] and not combine([a, b]).confident


def test_mostly_unknown_video_is_refused():
    a = frame({"Melanoma": 1.0}, ["Melanoma"])
    unknown = Diagnosis(None, {})
    assert combine([a, unknown, unknown]).task is None and combine([None, None]) is None and combine([]) is None


def test_tumour_on_a_few_slices_is_not_averaged_away():
    healthy = frame({"No tumour": 0.9, "Edema": 0.1}, ["No tumour"], "brats2020")
    sick = frame({"Edema": 0.8, "No tumour": 0.2}, ["Edema"], "brats2020")
    result = combine([healthy] * 10 + [sick] * 3 + [healthy] * 10)
    assert result.possible == ["Edema"] and result.probabilities["Edema"] == pytest.approx(0.8)
    assert combine([healthy] * 5 + [sick] + [healthy] * 5).possible == ["No tumour"]     # one odd slice is not enough
    assert combine([healthy, healthy]).possible == ["No tumour"]
