"""Tests for latest-frame video decoding mailbox behavior."""

import numpy as np

from stereo2height.processing.video import VideoReader


def test_mailbox_keeps_only_the_newest_frame() -> None:
    reader = VideoReader("unused.mp4")
    first = np.zeros((2, 3, 3), dtype=np.uint8)
    newest = np.full((2, 3, 3), 7, dtype=np.uint8)

    reader._publish(10, first)
    reader._publish(11, newest)

    index, frame = reader.take_latest_frame()
    assert index == 11
    np.testing.assert_array_equal(frame, newest)
    assert reader.take_latest_frame() is None


def test_seek_pauses_playback_and_clamps_position() -> None:
    reader = VideoReader("unused.mp4")
    reader._frame_count = 20

    reader.seek(50)

    assert not reader.is_playing()
    assert reader._seek_to == 19
