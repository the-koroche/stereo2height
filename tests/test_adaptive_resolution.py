"""Tests for adaptive video processing resolution."""


import pytest

from stereo2height.processing.video import AdaptiveResolutionController


def test_controller_reduces_resolution_when_processing_misses_budget() -> None:
    controller = AdaptiveResolutionController()

    assert controller.observe(elapsed=0.1, frame_budget=0.02) == 0.5
    assert controller.observe(elapsed=0.1, frame_budget=0.02) == 0.25
    assert controller.observe(elapsed=0.1, frame_budget=0.02) == 0.125
    assert controller.observe(elapsed=0.1, frame_budget=0.02) == 0.125


def test_controller_recovers_resolution_gradually() -> None:
    controller = AdaptiveResolutionController(initial_scale=0.25, recovery_samples=3)

    assert controller.observe(elapsed=0.001, frame_budget=0.02) == 0.25
    assert controller.observe(elapsed=0.001, frame_budget=0.02) == 0.25
    assert controller.observe(elapsed=0.001, frame_budget=0.02) == 0.5
    assert controller.observe(elapsed=0.001, frame_budget=0.02) == 0.5
    assert controller.observe(elapsed=0.001, frame_budget=0.02) == 0.5
    assert controller.observe(elapsed=0.001, frame_budget=0.02) == 1.0


def test_controller_reset_restores_full_resolution() -> None:
    controller = AdaptiveResolutionController(initial_scale=0.125)
    controller.reset()
    assert controller.max_scale == 1.0


@pytest.mark.parametrize(
    ("elapsed", "budget"),
    [(-0.1, 0.02), (0.1, 0.0), (0.1, -0.02)],
)
def test_controller_rejects_invalid_timing(elapsed: float, budget: float) -> None:
    with pytest.raises(ValueError):
        AdaptiveResolutionController().observe(elapsed, budget)
