"""Threaded video decoding and adaptive playback resolution."""

from __future__ import annotations

from threading import Condition, Lock
from time import monotonic

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


class VideoReader(QThread):
    """Decode a video on its own thread and publish only the newest frame.

    Reverse playback uses frame-accurate seeking. This is intentionally bounded
    in memory; codecs with long GOPs may decode reverse playback more slowly.
    """

    opened = Signal(int, float, int, int)
    failed = Signal(str)
    ended = Signal()

    def __init__(self, filename: str) -> None:
        super().__init__()
        self.filename = filename
        self._condition = Condition()
        self._mailbox_lock = Lock()
        self._latest: tuple[int, np.ndarray] | None = None
        self._playing = True
        self._stopping = False
        self._seek_to: int | None = 0
        self._speed = 1.0
        self._wait_full_resolution = False
        self._awaiting_frame: int | None = None
        self._frame_ready = False
        self._frame_count = 0
        self._fps = 0.0
        self._current_frame = 0

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def fps(self) -> float:
        return self._fps

    def is_playing(self) -> bool:
        with self._condition:
            return self._playing

    def set_playing(self, playing: bool) -> None:
        with self._condition:
            self._playing = playing
            if not playing:
                self._awaiting_frame = None
            elif (
                self._wait_full_resolution
                and self._seek_to is None
                and not self._frame_ready
            ):
                self._awaiting_frame = self._current_frame
            self._condition.notify_all()

    def set_speed(self, speed: float) -> None:
        if speed == 0:
            raise ValueError("Playback speed cannot be zero")
        with self._condition:
            self._speed = float(speed)
            self._condition.notify_all()

    def set_wait_for_full_resolution(self, enabled: bool) -> None:
        with self._condition:
            self._wait_full_resolution = bool(enabled)
            if not enabled:
                self._awaiting_frame = None
            elif (
                self._playing
                and self._seek_to is None
                and not self._frame_ready
            ):
                self._awaiting_frame = self._current_frame
            self._condition.notify_all()

    def frame_processed(self, frame_index: int) -> None:
        """Release playback only after the currently displayed frame is complete."""
        with self._condition:
            if frame_index == self._current_frame:
                self._frame_ready = True
            if self._awaiting_frame == frame_index:
                self._awaiting_frame = None
            self._condition.notify_all()

    def invalidate_frame(self, frame_index: int) -> None:
        """Mark a displayed frame as needing reconstruction after settings change."""
        with self._condition:
            if frame_index == self._current_frame:
                self._frame_ready = False
                if self._wait_full_resolution and self._playing:
                    self._awaiting_frame = frame_index
            self._condition.notify_all()

    def seek(self, frame_index: int) -> None:
        with self._condition:
            self._playing = False
            self._awaiting_frame = None
            self._frame_ready = False
            self._seek_to = max(0, min(int(frame_index), max(0, self._frame_count - 1)))
            self._condition.notify_all()

    def step(self, delta: int) -> None:
        with self._condition:
            self._playing = False
            self._awaiting_frame = None
            self._frame_ready = False
            self._seek_to = max(
                0, min(self._current_frame + int(delta), max(0, self._frame_count - 1))
            )
            self._condition.notify_all()

    def take_latest_frame(self) -> tuple[int, np.ndarray] | None:
        with self._mailbox_lock:
            item = self._latest
            self._latest = None
        return item

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()

    def run(self) -> None:
        capture = cv2.VideoCapture(self.filename)
        if not capture.isOpened():
            capture.release()
            self.failed.emit(f"Could not open video: {self.filename}")
            return

        self._frame_count = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        self._fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(self._fps) or self._fps <= 0:
            self._fps = 25.0
        self.opened.emit(self._frame_count, self._fps, width, height)

        deadline = monotonic()
        try:
            while True:
                with self._condition:
                    while not self._stopping and (
                        (not self._playing and self._seek_to is None)
                        or (
                            self._playing
                            and self._wait_full_resolution
                            and self._awaiting_frame is not None
                        )
                    ):
                        self._condition.wait()
                    if self._stopping:
                        break
                    seek_to = self._seek_to
                    self._seek_to = None
                    playing = self._playing
                    speed = self._speed

                if seek_to is not None:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
                    ok, frame = capture.read()
                    if not ok:
                        continue
                    with self._condition:
                        self._current_frame = seek_to
                        self._frame_ready = False
                        if self._playing and self._wait_full_resolution:
                            self._awaiting_frame = seek_to
                    deadline = monotonic()
                    self._publish(seek_to, frame)
                    continue

                if not playing:
                    continue

                if speed > 0:
                    ok, frame = capture.read()
                    if not ok:
                        with self._condition:
                            self._playing = False
                        self.ended.emit()
                        continue
                    frame_index = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                else:
                    frame_index = self._current_frame - 1
                    if frame_index < 0:
                        with self._condition:
                            self._playing = False
                        self.ended.emit()
                        continue
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, frame = capture.read()
                    if not ok:
                        with self._condition:
                            self._playing = False
                        self.ended.emit()
                        continue

                with self._condition:
                    self._current_frame = frame_index
                    self._frame_ready = False
                    if self._wait_full_resolution:
                        self._awaiting_frame = frame_index
                self._publish(frame_index, frame)

                deadline += 1.0 / (self._fps * abs(speed))
                delay = deadline - monotonic()
                if delay > 0:
                    with self._condition:
                        if not self._stopping:
                            self._condition.wait(timeout=delay)
                else:
                    deadline = monotonic()
        finally:
            capture.release()

    def _publish(self, index: int, frame: np.ndarray) -> None:
        with self._mailbox_lock:
            self._latest = (index, frame)


class AdaptiveResolutionController:
    """Adjust playback reconstruction scale using measured processing latency."""

    LEVELS = (0.125, 0.25, 0.5, 1.0)

    def __init__(self, initial_scale: float = 1.0, recovery_samples: int = 5) -> None:
        if initial_scale not in self.LEVELS:
            raise ValueError("Unsupported initial resolution scale")
        if recovery_samples < 1:
            raise ValueError("recovery_samples must be positive")
        self.max_scale = initial_scale
        self.recovery_samples = recovery_samples
        self._fast_samples = 0

    def reset(self) -> None:
        self.max_scale = 1.0
        self._fast_samples = 0

    def observe(self, elapsed: float, frame_budget: float) -> float:
        """Return the new cap after observing one completed reconstruction."""
        if elapsed < 0 or frame_budget <= 0:
            raise ValueError("elapsed must be non-negative and frame_budget positive")

        index = self.LEVELS.index(self.max_scale)
        if elapsed > frame_budget * 1.25:
            self.max_scale = self.LEVELS[max(0, index - 1)]
            self._fast_samples = 0
        elif elapsed < frame_budget * 0.65:
            self._fast_samples += 1
            if self._fast_samples >= self.recovery_samples:
                self.max_scale = self.LEVELS[min(len(self.LEVELS) - 1, index + 1)]
                self._fast_samples = 0
        else:
            self._fast_samples = 0
        return self.max_scale
