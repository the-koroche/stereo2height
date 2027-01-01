"""Background Qt worker for progressive reconstruction."""

from __future__ import annotations

from threading import Event

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QThread, Signal

from stereo2height.processing.pipeline import iter_progressive_depth


class ProcessingWorker(QThread):
    """Run reconstruction away from the GUI thread and emit progressive frames."""

    update_ready = Signal(object)
    failed = Signal(str)
    completed = Signal()

    def __init__(
        self,
        image: NDArray[np.uint8],
        period: int,
        disparity_range: int,
        window_size: int = 5,
    ) -> None:
        super().__init__()
        self.image = image.copy()
        self.period = period
        self.disparity_range = disparity_range
        self.window_size = window_size
        self.cancel_event = Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            for update in iter_progressive_depth(
                self.image,
                self.period,
                self.disparity_range,
                self.window_size,
                self.cancel_event,
            ):
                if self.cancel_event.is_set():
                    return
                self.update_ready.emit(update)
        except (ValueError, cv2.error) as error:
            self.failed.emit(str(error))
        finally:
            self.completed.emit()
