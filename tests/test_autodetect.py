import numpy as np
import pytest

from stereo2height.processing.autodetect import detect_parameters, estimate_period


def make_repeating_image(period: int, width: int = 512, height: int = 96) -> np.ndarray:
    rng = np.random.default_rng(42)
    pattern = rng.integers(0, 256, (height, period), dtype=np.uint8)
    repeats = (width + period - 1) // period
    return np.tile(pattern, (1, repeats))[:, :width]


@pytest.mark.parametrize("period", [16, 24, 32, 48, 64, 96])
def test_estimate_period_finds_repeating_pattern(period: int) -> None:
    image = make_repeating_image(period)
    detected, confidence = estimate_period(image, max_period=128)
    assert detected == period
    assert confidence > 0.5


def test_estimate_period_accepts_rgb_input() -> None:
    gray = make_repeating_image(32)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    assert estimate_period(rgb, max_period=128)[0] == 32


def test_estimate_period_rejects_invalid_bounds() -> None:
    image = make_repeating_image(32)
    with pytest.raises(ValueError):
        estimate_period(image, min_period=0)
    with pytest.raises(ValueError):
        estimate_period(image, min_period=64, max_period=32)


def test_detect_parameters_returns_valid_search_range() -> None:
    image = make_repeating_image(32)
    result = detect_parameters(image, max_period=128)
    assert result.period == 32
    assert 1 <= result.disparity_range <= result.period // 2
    assert 0.0 <= result.confidence <= 1.0


def test_detect_parameters_rejects_non_repeating_noise() -> None:
    image = np.random.default_rng(1).integers(0, 256, (96, 512), dtype=np.uint8)
    with pytest.raises(ValueError, match="repeating pattern"):
        detect_parameters(image, max_period=128)


def test_estimate_period_rejects_too_narrow_image() -> None:
    image = np.zeros((16, 16), dtype=np.uint8)
    with pytest.raises(ValueError):
        estimate_period(image, min_period=8, max_period=400)



def test_fast_detection_returns_valid_parameters() -> None:
    image = make_repeating_image(32)
    result = detect_parameters(image, max_period=128, fast=True)
    assert result.period == 32
    assert 1 <= result.disparity_range <= result.period // 2
