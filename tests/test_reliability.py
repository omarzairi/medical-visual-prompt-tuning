"""evaluation/reliability.py: routing and rejection, calibration, conformal sets, selective prediction."""

import numpy as np
import pytest
from scipy.special import softmax

from evaluation.reliability import (
    ImageRouter, calibration_error, fit_temperature, label_thresholds, possible_labels, risk_coverage,
)


def _cloud(rng, centre, n=200, dim=16, spread=1.0):
    return rng.normal(size=(n, dim)) * spread + centre


@pytest.fixture
def clouds():
    rng = np.random.default_rng(0)
    centres = {"a": 0.0, "b": 8.0, "c": -8.0}
    return ({t: _cloud(rng, c) for t, c in centres.items()}, {t: _cloud(rng, c) for t, c in centres.items()},
            {t: _cloud(rng, c) for t, c in centres.items()})


def test_router_finds_the_task_and_keeps_most_known_images(clouds):
    train, val, test = clouds
    router = ImageRouter.fit(train, val, keep=0.95)
    for task, features in test.items():
        routed = router.route(features)
        assert set(routed) <= {task, None}
        assert np.mean([r == task for r in routed]) > 0.85


def test_router_rejects_what_it_never_saw(clouds):
    train, val, _ = clouds
    router = ImageRouter.fit(train, val)
    assert router.route(_cloud(np.random.default_rng(1), 40.0)) == [None] * 200


def test_router_survives_a_save_and_load(clouds, tmp_path):
    train, val, test = clouds
    router = ImageRouter.fit(train, val)
    np.savez(tmp_path / "r.npz", **router.state())
    with np.load(tmp_path / "r.npz") as state:
        again = ImageRouter.from_state(state)
    np.testing.assert_allclose(again.scores(test["a"]), router.scores(test["a"]), rtol=1e-4)
    assert again.tasks == router.tasks


def _overconfident(n=4000, factor=3.0):
    """Labels drawn from softmax(z), but the model outputs factor * z: the right temperature is `factor`."""
    rng = np.random.default_rng(0)
    z = rng.normal(size=(n, 4))
    labels = np.array([rng.choice(4, p=p) for p in softmax(z, axis=1)])
    return z * factor, labels


def test_temperature_repairs_overconfidence():
    logits, labels = _overconfident()
    temperature = fit_temperature(logits, labels)
    assert temperature == pytest.approx(3.0, rel=0.15)
    before, after = (calibration_error(softmax(logits / t, axis=1), labels) for t in (1.0, temperature))
    assert after < 0.03 < before


def test_every_class_keeps_its_coverage_even_a_rare_one():
    """The point of per-class thresholds: a rare class is covered as often as the frequent one."""
    rng = np.random.default_rng(0)

    def sample(n):
        labels = rng.choice(3, size=n, p=[0.85, 0.10, 0.05])
        return softmax(rng.normal(size=(n, 3)) + 1.5 * np.eye(3)[labels] + [2.0, 0, 0], axis=1), labels

    (val_probs, val_labels), (probs, labels) = sample(4000), sample(20000)
    keep = possible_labels(probs, label_thresholds(val_probs, np.eye(3)[val_labels], alpha=0.1))
    for k in range(3):
        assert keep[labels == k, k].mean() == pytest.approx(0.9, abs=0.05)


def test_label_with_too_few_examples_is_never_ruled_out():
    probs = np.full((50, 2), 0.5)
    targets = np.zeros((50, 2))
    targets[:20, 0], targets[:3, 1] = 1, 1           # 3 positives cannot support a 90% claim
    thresholds = label_thresholds(probs, targets, alpha=0.1)
    assert thresholds[1] == 0 and possible_labels(np.array([[0.9, 0.0]]), thresholds)[0, 1]


def test_single_label_sets_are_never_empty():
    probs = np.array([[0.4, 0.35, 0.25]])
    assert possible_labels(probs, np.array([0.9, 0.9, 0.9]), at_least_one=True).tolist() == [[True, False, False]]
    assert not possible_labels(probs, np.array([0.9, 0.9, 0.9])).any()


def test_risk_coverage_drops_when_confidence_is_informative():
    correct = np.array([1, 1, 1, 0, 0])
    coverage, risk = risk_coverage(np.array([0.9, 0.8, 0.7, 0.6, 0.5]), correct)
    np.testing.assert_allclose(coverage, [0.2, 0.4, 0.6, 0.8, 1.0])
    np.testing.assert_allclose(risk, [0, 0, 0, 0.25, 0.4])
