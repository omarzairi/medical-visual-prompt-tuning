"""experiments/reliability.py and the demo, end to end on a tiny untrained 3-task run (CPU, no network)."""

import json
import warnings

import numpy as np
import pytest
from PIL import Image

from app.predictor import LABELS, Diagnoser
from data.brats_loader import preprocess
from data.common import TASKS
from experiments import reliability
from test_brats import write_raw
from training import train


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """(run folder, data roots, natural images): a real 3-task training run, then its reliability layer."""
    import conftest
    tmp = tmp_path_factory.mktemp("reliability")
    roots = {"ham10000": conftest.fake_ham_root.__wrapped__(tmp / "h"),
             "chestxray14": conftest.fake_chest_root.__wrapped__(tmp / "c"),
             "brats2020": preprocess(write_raw(tmp / "b"), tmp / "b_ready")}
    other = tmp / "other"
    other.mkdir()
    for i in range(12):
        Image.new("RGB", (40, 40), (20 * i, 255 - 20 * i, 120)).save(other / f"{i}.jpg")
    pairs = [f"data_root.{task}={root.as_posix()}" for task, root in roots.items()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        train.main(["--config", "configs/h2_multitask.yaml", "--set", "backbone=vit_tiny_patch16_224",
                    "pretrained=false", "image_size=32", "batch_size=8", "num_workers=0", "epochs=1",
                    "max_steps_per_epoch=1", "splits_dir=null", "run_name=demo", f"output_dir={tmp.as_posix()}", *pairs])
        # The tiny backbone is random and not saved in best.pt: this checks the plumbing, not the scores.
        report = _fit(tmp / "demo", other)
    return tmp / "demo", roots, other, report


def _fit(run_dir, other):
    return reliability.main(["--run", str(run_dir), "--ood", str(other), "--splits-dir", str(run_dir / "none"),
                             "--num-workers", "0", "--keep", "0.8"])


def test_report_has_every_measure(run):
    run_dir, _, _, report = run
    assert set(report["routing"]["tasks"]) == set(TASKS) == set(report["diagnosis"])
    assert set(report["routing"]["unknown"]) == {"other images", *(f"{t} (task removed)" for t in TASKS)}
    assert "ece_before" in report["diagnosis"]["ham10000"] and "ece_before" not in report["diagnosis"]["chestxray14"]
    assert json.loads((run_dir / "reliability.json").read_text())["run"] == "demo"
    assert "Refused" in (run_dir / "reliability.md").read_text(encoding="utf-8")
    assert (run_dir / "reliability.png").stat().st_size > 0


def test_labels_match_the_heads():
    assert {t: len(names) for t, names in LABELS.items()} == {t: s.num_classes for t, s in TASKS.items()}


def test_diagnosis_with_a_chosen_task(run):
    run_dir, roots, _, _ = run
    diagnoser = Diagnoser(run_dir, "cpu")
    image = Image.open(next(roots["ham10000"].rglob("*.jpg")))
    for kind in ("gradcam", "rollout"):
        result = diagnoser.diagnose(image, task="ham10000", heatmap=kind)
        assert result.heatmap.shape == (32, 32) and 0 <= result.heatmap.min() <= result.heatmap.max() <= 1
    assert sum(result.probabilities.values()) == pytest.approx(1, abs=1e-5)
    assert next(iter(result.probabilities)) in result.possible           # the top class is always listed
    assert set(result.possible).isdisjoint(result.unverified)
    assert result.confident == (len(result.possible) + len(result.unverified) == 1)
    xray = diagnoser.diagnose(image, task="chestxray14")
    assert len(xray.probabilities) == 14 and not xray.confident          # several findings can be true at once


def test_unknown_image_gets_no_diagnosis(run, monkeypatch):
    diagnoser = Diagnoser(run[0], "cpu")
    diagnoser.router.limits = diagnoser.router.limits * 1e-6             # nothing looks familiar any more
    result = diagnoser.diagnose(Image.new("RGB", (50, 50)))
    assert result.task is None and not result.probabilities and result.heatmap is None
    assert set(result.scores) == set(TASKS)


def test_missing_reliability_file_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="experiments.reliability"):
        Diagnoser(tmp_path)


def test_page_answers_and_refuses(run):
    pytest.importorskip("gradio")
    from app.demo import build_page, respond
    diagnoser = Diagnoser(run[0], "cpu")
    image = Image.open(next(run[1]["ham10000"].rglob("*.jpg")))
    answer, picture = respond(diagnoser, image, "Skin lesion")
    assert "Skin lesion" in answer and answer.count('class="row') == 5 and picture.size == (32, 32)
    diagnoser.router.limits = diagnoser.router.limits * 1e-6
    answer, picture = respond(diagnoser, image, "Detect")
    assert "Refused" in answer and 'class="row' not in answer and picture is None
    assert respond(diagnoser, None, "Detect")[1] is None
    assert build_page(diagnoser) is not None


def test_flag_only_marks_exceptions():
    pytest.importorskip("gradio")
    from app.demo import explain
    from app.predictor import Diagnosis
    probabilities = {"Melanoma": 0.7, "Nevus (mole)": 0.3}
    sure = Diagnosis("ham10000", {}, probabilities, ["Melanoma"], confident=True)
    unsure = Diagnosis("ham10000", {}, probabilities, ["Melanoma", "Nevus (mole)"])
    assert 'class="flag"' not in explain(sure) and "row out" in explain(sure)
    assert "Needs a doctor" in explain(unsure) and "2 diagnoses" in explain(unsure)


def test_live_scan_fills_the_timeline_slice_by_slice(run):
    pytest.importorskip("gradio")
    from app.demo import VIEWS, build_page, play, show_slice
    from app.scan import list_scans, load_scan
    root = run[1]["brats2020"]
    patient, diagnoser = list_scans(root)[0], Diagnoser(run[0], "cpu")
    steps = list(play(diagnoser, root, patient, ["FLAIR"], VIEWS[0]))
    n = len(load_scan(root, patient, step=2).slices)
    assert len(steps) == n and [len(s[-1][2]) for s in steps[:2]] == [1, 2][:n]
    assert [s[2].interactive for s in steps] == [False] * (n - 1) + [True]     # Start unlocks at the end
    for view in VIEWS:
        picture, answer, line = show_slice(steps[-1][-1], 0, view)
        assert picture.size == (480, 480) and "Brain MRI" in answer and line.count('width="0.8"') == n
    assert show_slice(None, 0, VIEWS[0])[0] is None
    assert build_page(diagnoser, scans=root) is not None


def test_scanner_shift_measures_every_change(run):
    from experiments import scanner_shift
    report = scanner_shift.main(["--run", str(run[0]), "--splits-dir", str(run[0] / "none"), "--num-workers", "0"])
    assert len(report["rows"]) == 3 * (1 + 4 * 3)
    assert all(0 <= r["refused"] + r["wrong_exam"] <= 1 for r in report["rows"])
    assert all(("coverage" in r) == (r["task"] != "chestxray14") for r in report["rows"])
    assert (run[0] / "scanner_shift.png").stat().st_size > 0
    assert "Brain MRI | noise | 3" in (run[0] / "scanner_shift.md").read_text(encoding="utf-8")
