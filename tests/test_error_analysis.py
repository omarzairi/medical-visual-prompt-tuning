import numpy as np
import pandas as pd

from evaluation.error_analysis import (
    CLASS_NAMES,
    analyse_run,
    confusion,
    failure_cases,
    per_class_report,
)
from experiments import error_analysis as cli

# 3 classes: sample 0 right, sample 1 wrong (true 0 -> pred 1), sample 2 right, sample 3 right
LOGITS = np.array([[2.0, 0, 0], [0, 2.0, 0], [0, 2.0, 0], [0, 0, 2.0]])
LABELS = np.array([0, 0, 1, 2])
NAMES = ("a", "b", "c")


def test_class_names_match_the_heads():
    assert {k: len(v) for k, v in CLASS_NAMES.items()} == {"chestxray14": 14, "brats2020": 4, "ham10000": 7}


def test_confusion_rows_are_true_classes_and_columns_predictions():
    np.testing.assert_array_equal(confusion(LOGITS, LABELS, multilabel=False),
                                  [[1, 1, 0], [0, 1, 0], [0, 0, 1]])


def test_confusion_counts_classes_absent_from_the_labels():
    assert confusion(LOGITS[:2], LABELS[:2], multilabel=False).shape == (3, 3)


def test_multilabel_confusion_is_one_2x2_table_per_label():
    logits = np.array([[3.0, -3.0], [3.0, 3.0], [-3.0, -3.0]])
    labels = np.array([[1, 0], [0, 1], [0, 1]])
    # each table is [[tn, fp], [fn, tp]]
    np.testing.assert_array_equal(confusion(logits, labels, multilabel=True),
                                  [[[1, 1], [0, 1]], [[1, 0], [1, 1]]])


def test_per_class_report():
    report = per_class_report(LOGITS, LABELS, NAMES, multilabel=False)
    assert list(report["class"]) == ["a", "b", "c"]
    assert list(report["support"]) == [2, 1, 1]
    assert report.loc[0, "recall"] == 0.5 and report.loc[1, "precision"] == 0.5 and report.loc[2, "f1"] == 1.0


def test_failure_cases_list_only_mistakes_most_confident_first():
    logits = np.array([[5.0, 0, 0], [0, 1.0, 0], [0, 0, 3.0]])
    labels = np.array([1, 0, 2])
    cases = failure_cases(logits, labels, NAMES, multilabel=False)
    assert list(cases["index"]) == [0, 1]
    assert list(cases["true"]) == ["b", "a"] and list(cases["pred"]) == ["a", "b"]
    assert cases["confidence"].is_monotonic_decreasing


def test_failure_cases_are_capped_at_k():
    logits = np.tile([5.0, 0, 0], (10, 1))
    assert len(failure_cases(logits, np.ones(10, dtype=int), NAMES, multilabel=False, k=3)) == 3


def test_multilabel_failure_cases_rank_label_errors():
    logits = np.array([[4.0, -1.0], [0.5, -4.0]])
    labels = np.array([[0, 0], [0, 1]])
    cases = failure_cases(logits, labels, ("x", "y"), multilabel=True)
    # sample 0 label x: false positive at p=0.98; sample 1 label y: false negative at p=0.02;
    # sample 1 label x: false positive at p=0.62; sample 0 label y is right (p=0.27 < 0.5)
    assert list(zip(cases["index"], cases["label"])) == [(0, "x"), (1, "y"), (1, "x")]


def _fake_run(tmp_path):
    rng = np.random.default_rng(0)
    np.savez_compressed(tmp_path / "test_predictions.npz",
                        ham10000_logits=rng.normal(size=(30, 7)), ham10000_labels=rng.integers(0, 7, 30),
                        chestxray14_logits=rng.normal(size=(30, 14)),
                        chestxray14_labels=rng.integers(0, 2, (30, 14)))
    return tmp_path


def test_analyse_run_writes_one_report_per_task(tmp_path):
    summary = analyse_run(_fake_run(tmp_path))
    assert set(summary) == {"ham10000", "chestxray14"}
    out = tmp_path / "error_analysis"
    for task in summary:
        assert (out / f"{task}_confusion.png").stat().st_size > 0
        assert len(pd.read_csv(out / f"{task}_per_class.csv")) == len(CLASS_NAMES[task])
        assert (out / f"{task}_failures.csv").exists()


def test_cli_runs_on_a_run_folder(tmp_path, capsys):
    cli.main([str(_fake_run(tmp_path)), "--top", "5"])
    assert len(pd.read_csv(tmp_path / "error_analysis" / "ham10000_failures.csv")) <= 5
    assert "ham10000" in capsys.readouterr().out
