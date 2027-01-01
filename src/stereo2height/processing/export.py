"""Offline, frame-complete video depth-map export."""

from __future__ import annotations

from pathlib import Path
from threading import Event

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from stereo2height.processing.engine import ReconstructionConfig, ReconstructionEngine


class VideoExportWorker(QThread):
    """Reconstruct every decoded source frame and write a depth-only video."""

    progress = Signal(int, int)
    failed = Signal(str)
    completed = Signal(str, bool)

    def __init__(
        self,
        source: str | Path,
        destination: str | Path,
        config: ReconstructionConfig,
        invert: bool = False,
    ) -> None:
        super().__init__()
        self.source = str(source)
        self.destination = Path(destination)
        self.config = config
        self.invert = invert
        self._cancel = Event()
        self.engine = ReconstructionEngine()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            capture.release()
            self.failed.emit(f"Could not open source video: {self.source}")
            self.completed.emit(str(self.destination), False)
            return

        frame_count = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = self.config.max_scale
        # MP4 encoders commonly require even frame dimensions.
        output_size = (
            max(2, round(source_width * scale) // 2 * 2),
            max(2, round(source_height * scale) // 2 * 2),
        )
        temporary_destination = self.destination.with_name(
            f".{self.destination.stem}.partial{self.destination.suffix}"
        )
        temporary_destination.unlink(missing_ok=True)
        writer = cv2.VideoWriter(
            str(temporary_destination),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            output_size,
            isColor=True,
        )
        if not writer.isOpened():
            capture.release()
            writer.release()
            temporary_destination.unlink(missing_ok=True)
            self.failed.emit(f"Could not create output video: {self.destination}")
            self.completed.emit(str(self.destination), False)
            return

        processed = 0
        succeeded = False
        try:
            while not self._cancel.is_set():
                ok, bgr = capture.read()
                if not ok:
                    succeeded = True
                    break
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                height, width = gray.shape
                period = min(self.config.period, max(1, width // 2 - 1))
                disparity_range = min(
                    self.config.disparity_range,
                    max(0, period - 1),
                    max(0, width - period - 1),
                )
                frame_config = ReconstructionConfig(
                    period=period,
                    disparity_range=disparity_range,
                    window_size=self.config.window_size,
                    max_scale=scale,
                )
                final_depth = None
                for update in self.engine.iter_depth(gray, frame_config, self._cancel):
                    final_depth = update.depth
                if self._cancel.is_set():
                    break
                if final_depth is None:
                    raise RuntimeError("Reconstruction produced no result")
                if self.invert:
                    final_depth = 255 - final_depth
                if (final_depth.shape[1], final_depth.shape[0]) != output_size:
                    final_depth = cv2.resize(
                        final_depth, output_size, interpolation=cv2.INTER_AREA
                    )
                writer.write(cv2.cvtColor(final_depth, cv2.COLOR_GRAY2BGR))
                processed += 1
                self.progress.emit(processed, frame_count)
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")
        finally:
            capture.release()
            writer.release()

        succeeded = succeeded and not self._cancel.is_set()
        if succeeded:
            try:
                temporary_destination.replace(self.destination)
            except OSError as error:
                succeeded = False
                temporary_destination.unlink(missing_ok=True)
                self.failed.emit(f"Could not finalize output video: {error}")
        else:
            temporary_destination.unlink(missing_ok=True)
        self.completed.emit(str(self.destination), succeeded)
