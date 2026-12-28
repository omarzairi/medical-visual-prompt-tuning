import numpy as np
import pytest
from PIL import Image

from experiments.scanner_shift import SHIFTS, shift_image


@pytest.fixture
def image():
    return Image.fromarray(np.random.default_rng(0).integers(60, 190, (32, 32, 3), np.uint8))


@pytest.mark.parametrize("kind", SHIFTS)
def test_stronger_shift_moves_the_image_further_and_is_repeatable(image, kind):
    original = np.asarray(image, float)
    change = [np.abs(np.asarray(shift_image(image, kind, s, seed=1), float) - original).mean() for s in (0, 1, 2, 3)]
    assert change[0] == 0 and change[0] < change[1] < change[2] < change[3]
    assert np.array_equal(shift_image(image, kind, 2, seed=1), shift_image(image, kind, 2, seed=1))
    assert shift_image(image, kind, 3).size == image.size


def test_unknown_shift_is_an_error(image):
    with pytest.raises(KeyError):
        shift_image(image, "rotation", 1)
