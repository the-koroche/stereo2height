"""Tests for the source-independent reconstruction engine."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from stereo2height.processing.engine import ReconstructionConfig, ReconstructionEngine


def test_config_is_immutable() -> None:
    config = ReconstructionConfig(period=32, disparity_range=4)

    with pytest.raises(FrozenInstanceError):
        config.period = 48  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"period": 0, "disparity_range": 2}, "period must be positive"),
        ({"period": 32, "disparity_range": -1}, "disparity_range cannot be negative"),
        ({"period": 32, "disparity_range": 2, "window_size": 0},
         "window_size must be a positive odd number"),
        ({"period": 32, "disparity_range": 2, "window_size": 4},
         "window_size must be a positive odd number"),
    ],
)
def test_config_rejects_invalid_values(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ReconstructionConfig(**kwargs)


def test_same_image_and_config_produce_identical_results() -> None:
    image = np.random.default_rng(42).integers(0, 256, (64, 256), dtype=np.uint8)
    config = ReconstructionConfig(period=32, disparity_range=4)
    engine = ReconstructionEngine()

    first = list(engine.iter_depth(image, config))
    second = list(engine.iter_depth(image.copy(), config))

    assert len(first) == len(second) == 4
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left.depth, right.depth)
        assert left.scale == right.scale


def test_engine_does_not_reuse_previous_request_state() -> None:
    rng = np.random.default_rng(7)
    image_a = rng.integers(0, 256, (64, 256), dtype=np.uint8)
    image_b = rng.integers(0, 256, (64, 256), dtype=np.uint8)
    config = ReconstructionConfig(period=32, disparity_range=4)
    engine = ReconstructionEngine()

    result_a = list(engine.iter_depth(image_a, config))
    list(engine.iter_depth(image_b, config))
    repeated_a = list(engine.iter_depth(image_a, config))

    for first, repeated in zip(result_a, repeated_a, strict=True):
        np.testing.assert_array_equal(first.depth, repeated.depth)



def test_engine_supports_bounded_resolution() -> None:
    image = np.random.default_rng(12).integers(0, 256, (64, 256), dtype=np.uint8)
    config = ReconstructionConfig(period=32, disparity_range=4, max_scale=0.5)
    updates = list(ReconstructionEngine().iter_depth(image, config))
    assert [item.scale for item in updates] == [0.125, 0.25, 0.5]
    assert updates[-1].depth.shape == (32, 128)


def test_config_rejects_unsupported_max_scale() -> None:
    with pytest.raises(ValueError, match="max_scale"):
        ReconstructionConfig(period=32, disparity_range=4, max_scale=0.75)
