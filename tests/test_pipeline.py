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
