import numpy as np
import pytest

from evaluation.similar_cases import CaseIndex, retrieval_report


def index(**changes):
    rng = np.random.default_rng(0)
    centres = np.array([[10, 0, 0, 0], [0, 10, 0, 0]], float)
    labels = np.repeat([0, 1], 30)
    values = dict(features=centres[labels] + rng.normal(size=(60, 4)), labels=labels,
                  groups=np.array([f"p{i // 3}" for i in range(60)]), thumbs=np.zeros((60, 4, 4, 3), np.uint8))
    return CaseIndex(**{**values, **changes})


def test_neighbours_have_the_same_diagnosis_and_come_from_different_patients():
    cases = index()
    rows, similarity = cases.search(np.array([9.0, 0.5, 0, 0]), k=3)
    assert (cases.labels[rows] == 0).all() and len({cases.groups[r] for r in rows}) == 3
    assert (np.diff(similarity) <= 0).all() and -1 <= similarity.min() <= similarity.max() <= 1


def test_scale_of_a_feature_does_not_decide_the_neighbours():
    noisy = index().features.copy()
    noisy[:, 3] *= 1000                                                     # a loud feature without information
    rows, _ = index(features=noisy).search(np.array([9.0, 0.5, 0, 0]), k=3)
    assert (index().labels[rows] == 0).all()


def test_fewer_patients_than_requested():
    cases = index(groups=np.array(["a"] * 30 + ["b"] * 30))
    assert len(cases.search(np.zeros(4), k=5)[0]) == 2


def test_index_survives_saving(tmp_path):
    cases = index()
    np.savez_compressed(tmp_path / "c.npz", **cases.state("ham10000_"))
    with np.load(tmp_path / "c.npz") as state:
        again = CaseIndex.from_state(state, "ham10000_")
    query = np.array([0.0, 8, 1, 0])
    assert np.array_equal(cases.search(query, 3)[0], again.search(query, 3)[0])


def test_report_compares_with_chance():
    cases = index()
    queries, labels = np.array([[10, 0, 0, 0], [0, 10, 0, 0], [0, 9, 0, 0]], float), np.array([0, 1, 1])
    report = retrieval_report(cases, queries, labels, k=3)
    assert report["same_diagnosis"] == 1 and report["chance"] == pytest.approx(0.5)
    wrong = retrieval_report(cases, queries, 1 - labels, k=3)
    assert wrong["same_diagnosis"] == 0


def test_multilabel_cases_match_when_they_share_a_finding_or_are_both_clear():
    labels = np.zeros((60, 3), int)
    labels[:30, 0] = 1                                                      # first half: finding 0; the rest: none
    queries, truth = np.array([[10, 0, 0, 0], [0, 10, 0, 0]], float), np.array([[1, 1, 0], [0, 0, 0]])
    assert retrieval_report(index(labels=labels), queries, truth, 3)["same_diagnosis"] == 1
