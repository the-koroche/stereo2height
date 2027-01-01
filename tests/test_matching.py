import numpy as np
import pytest

from stereo2height.processing.matching import (
    estimate_disparity,
    estimate_disparity_field,
)


def test_output_shape_and_dtype() -> None:
    image = np.tile(np.arange(160, dtype=np.uint8), (24, 1))
    result = estimate_disparity(image, period=32, disparity_range=4)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize(
    ("period", "disparity_range"),
    [(0, 2), (20, -1), (100, 40)],
)
def test_invalid_parameters_raise(period: int, disparity_range: int) -> None:
    image = np.zeros((20, 100), dtype=np.uint8)
    with pytest.raises(ValueError):
        estimate_disparity(image, period, disparity_range)


def test_even_window_size_is_rejected() -> None:
    image = np.zeros((20, 100), dtype=np.uint8)
    with pytest.raises(ValueError):
        estimate_disparity(image, 20, 2, window_size=4)


def test_rgb_input_is_supported() -> None:
    image = np.zeros((20, 100, 3), dtype=np.uint8)
    result = estimate_disparity(image, 20, 2)
    assert result.shape == image.shape[:2]


def test_disparity_field_has_float_dtype() -> None:
    image = np.tile(np.arange(160, dtype=np.uint8), (24, 1))
    result = estimate_disparity_field(image, period=32, disparity_range=4, workers=2)
    assert result.shape == image.shape
    assert result.dtype == np.float32
