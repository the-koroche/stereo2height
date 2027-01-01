import numpy as np

from stereo2height.processing.pipeline import iter_progressive_depth


def test_pipeline_yields_increasing_resolutions() -> None:
    image = np.random.default_rng(4).integers(0, 256, (64, 256), dtype=np.uint8)
    updates = list(iter_progressive_depth(image, period=32, disparity_range=4))
    assert [round(item.scale * 100) for item in updates] == [12, 25, 50, 100]
    assert [item.depth.shape for item in updates] == [
        (8, 32), (16, 64), (32, 128), (64, 256)
    ]
    assert all(item.depth.dtype == np.uint8 for item in updates)


def test_pipeline_can_be_cancelled_before_start() -> None:
    from threading import Event

    cancelled = Event()
    cancelled.set()
    image = np.zeros((64, 256), dtype=np.uint8)
    assert list(iter_progressive_depth(image, period=32, disparity_range=4, cancelled=cancelled)) == []



def test_pipeline_stops_at_requested_resolution() -> None:
    image = np.random.default_rng(14).integers(0, 256, (64, 256), dtype=np.uint8)
    updates = list(iter_progressive_depth(image, period=32, disparity_range=4, max_scale=0.25))
    assert [item.scale for item in updates] == [0.125, 0.25]
    assert updates[-1].depth.shape == (16, 64)



def test_pipeline_preserves_positional_cancel_argument() -> None:
    from threading import Event

    cancelled = Event()
    cancelled.set()
    image = np.zeros((64, 256), dtype=np.uint8)
    assert list(iter_progressive_depth(image, 32, 4, 5, cancelled)) == []



def test_pipeline_clamps_period_that_rounds_to_level_width() -> None:
    image = np.random.default_rng(23).integers(0, 256, (64, 467), dtype=np.uint8)
    updates = list(
        iter_progressive_depth(
            image,
            period=466,
            disparity_range=0,
            max_scale=0.125,
        )
    )
    assert len(updates) == 1
    assert updates[0].depth.shape == (8, 58)


def test_pipeline_handles_large_period_and_disparity_at_coarse_levels() -> None:
    image = np.random.default_rng(24).integers(0, 256, (64, 468), dtype=np.uint8)
    updates = list(
        iter_progressive_depth(
            image,
            period=416,
            disparity_range=51,
            max_scale=0.25,
        )
    )
    assert [item.depth.shape for item in updates] == [(8, 58), (16, 117)]
