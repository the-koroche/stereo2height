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


def test_seek_preserves_playback_state_and_clamps_position() -> None:
    reader = VideoReader("unused.mp4")
    reader._frame_count = 20

    reader.seek(50)

    assert reader.is_playing()
    assert reader._seek_to == 19

    reader.set_playing(False)
    reader.seek(-5)

    assert not reader.is_playing()
    assert reader._seek_to == 0



def test_only_positive_playback_speeds_are_supported() -> None:
    import pytest

    reader = VideoReader("unused.mp4")
    reader.set_speed(1.5)
    assert reader._speed == 1.5

    with pytest.raises(ValueError):
        reader.set_speed(0.0)
    with pytest.raises(ValueError):
        reader.set_speed(-1.0)


def test_full_resolution_gate_waits_for_matching_frame() -> None:
    reader = VideoReader("unused.mp4")
    reader.set_wait_for_full_resolution(True)
    with reader._condition:
        reader._playing = True
        reader._awaiting_frame = 12

    reader.frame_processed(11)
    assert reader._awaiting_frame == 12

    reader.frame_processed(12)
    assert reader._awaiting_frame is None



def test_resume_waits_for_current_paused_frame_to_finish() -> None:
    reader = VideoReader("unused.mp4")
    reader._current_frame = 7
    reader._playing = False
    reader._seek_to = None
    reader.set_wait_for_full_resolution(True)

    reader.set_playing(True)
    assert reader._awaiting_frame == 7

    reader.set_playing(False)
    assert reader._awaiting_frame is None

    reader.set_playing(True)
    assert reader._awaiting_frame == 7

    reader.frame_processed(7)
    assert reader._awaiting_frame is None



def test_reconstruction_settings_invalidate_current_frame_readiness() -> None:
    reader = VideoReader("unused.mp4")
    reader._current_frame = 4
    reader._frame_ready = True
    reader.set_wait_for_full_resolution(True)
    reader.frame_processed(4)

    reader.invalidate_frame(4)
    assert not reader._frame_ready

    reader.set_playing(True)
    assert reader._awaiting_frame == 4
